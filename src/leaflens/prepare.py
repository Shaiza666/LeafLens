"""Download field datasets once and cache small, resized copies on disk.

Training on CPU decodes every image once per epoch, and PlantDoc and PlantSeg
photos are often several megapixels. These helpers write resized JPEGs (and
binary PNG masks for PlantSeg) plus an ``index.json`` under
``$LEAFLENS_DATA`` (default ``data/cache``), which git ignores.
"""

from __future__ import annotations

import io
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from leaflens.paths import project_root

PLANTDOC_ID = "geraldmc/plantdoc-full"
PLANTDOC_REVISION = "v0.1.0"
PLANTDOC_FILES = ("data/train-00000-of-00002.parquet", "data/train-00001-of-00002.parquet")
PLANTDOC_LICENSE = "CC-BY-4.0"
PLANTDOC_CITATION = "Singh et al., PlantDoc: A Dataset for Visual Plant Disease Detection, CoDS-COMAD 2020."

PLANTSEG_ID = "LFTTim/plantseg_disease_segmentation"
PLANTSEG_FILES = tuple(f"data/train-0000{i}-of-00004.parquet" for i in range(4))
PLANTSEG_LICENSE = "CC-BY-NC-ND-4.0"
PLANTSEG_CITATION = (
    "Wei, Chen, Yu, Chapman, Melloy, and Huang, PlantSeg: A Large-Scale In-the-wild "
    "Dataset for Plant Disease Segmentation, arXiv:2409.04038, 2024."
)


def data_root() -> Path:
    env = os.environ.get("LEAFLENS_DATA")
    return Path(env) if env else project_root() / "data" / "cache"


def _parquet_paths(repo_id: str, files: tuple[str, ...], revision: str | None) -> list[Path]:
    from huggingface_hub import hf_hub_download

    return [
        Path(hf_hub_download(repo_id, name, repo_type="dataset", revision=revision))
        for name in files
    ]


def _iter_rows(paths: list[Path]):
    import pyarrow.parquet as pq

    for path in paths:
        handle = pq.ParquetFile(path)
        for group in range(handle.metadata.num_row_groups):
            yield from handle.read_row_group(group).to_pylist()


def prepare_plantdoc(short_side: int = 288, out_dir: Path | None = None) -> Path:
    """PlantDoc images in upstream row order.

    Train-split images are shrunk so the shorter side is at most ``short_side``.
    Test-split images are written losslessly at full resolution (PNG), so test
    scores see exactly the pixels that ``leaflens field-eval`` sees.
    """
    out = out_dir or data_root() / f"plantdoc_{short_side}"
    out.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    for index, row in enumerate(_iter_rows(_parquet_paths(PLANTDOC_ID, PLANTDOC_FILES, PLANTDOC_REVISION))):
        image = Image.open(io.BytesIO(row["image"]["bytes"])).convert("RGB")
        if str(row["split"]) == "test":
            image.save(out / f"{index:05d}.png")
            rows.append(
                {"id": index, "class_label": str(row["class_label"]), "split": "test",
                 "filename": str(row.get("filename", "")), "file": f"{index:05d}.png"}
            )
            continue
        scale = short_side / min(image.size)
        if scale < 1:
            image = image.resize(
                (max(1, round(image.width * scale)), max(1, round(image.height * scale))),
                Image.BICUBIC,
            )
        image.save(out / f"{index:05d}.jpg", quality=93)
        rows.append(
            {
                "id": index,
                "class_label": str(row["class_label"]),
                "split": str(row["split"]),
                "filename": str(row.get("filename", "")),
                "file": f"{index:05d}.jpg",
            }
        )
    (out / "index.json").write_text(json.dumps(rows), encoding="utf-8")
    return out


def prepare_plantseg(size: int = 256, out_dir: Path | None = None) -> Path:
    """PlantSeg images resized to ``size``×``size`` with binary lesion masks.

    The upstream masks hold one id per disease. Any non-zero pixel becomes
    lesion (255) and zero stays background, so the task is binary lesion
    segmentation across all 115 diseases. The original split is kept.
    """
    out = out_dir or data_root() / f"plantseg_{size}"
    out.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    for index, row in enumerate(_iter_rows(_parquet_paths(PLANTSEG_ID, PLANTSEG_FILES, None))):
        try:
            image = Image.open(io.BytesIO(row["image"]["bytes"])).convert("RGB")
            mask_img = Image.open(io.BytesIO(row["mask"]["bytes"]))
        except Exception as exc:  # noqa: BLE001 — a few web images may be corrupt
            print(f"skipping row {index}: {exc}", flush=True)
            continue
        if mask_img.size != image.size:
            mask_img = mask_img.resize(image.size, Image.NEAREST)
        mask = np.asarray(mask_img) > 0
        if mask.ndim == 3:
            mask = mask.any(axis=2)
        image.resize((size, size), Image.BILINEAR).save(out / f"{index:05d}.jpg", quality=92)
        Image.fromarray(mask.astype(np.uint8) * 255).resize((size, size), Image.NEAREST).save(
            out / f"{index:05d}.png"
        )
        rows.append(
            {
                "id": index,
                "plant": str(row["plant"]),
                "disease": str(row["disease"]),
                "split": str(row["split"]),
                "lesion_fraction": float(mask.mean()),
            }
        )
    (out / "index.json").write_text(json.dumps(rows), encoding="utf-8")
    return out


def prepare_healthy_negatives(size: int = 256, seed: int = 42, out_dir: Path | None = None) -> Path:
    """Healthy leaves with empty lesion masks, from training splits only.

    PlantSeg has no healthy photos, so a network trained on it alone marks
    healthy tissue as lesion. This writes PlantVillage healthy leaves from the
    manifest's train subset and PlantDoc healthy leaves from the PlantDoc
    training slice (never their validation or test images).
    """
    from leaflens.config import load_config
    from leaflens.data import build_or_load_manifest, load_plantvillage
    from leaflens.fielddata import load_plantdoc_index, split_plantdoc

    out = out_dir or data_root() / f"healthy_negatives_{size}"
    out.mkdir(parents=True, exist_ok=True)
    empty = Image.fromarray(np.zeros((size, size), dtype=np.uint8))
    rows: list[dict[str, Any]] = []
    config = load_config(project_root() / "configs" / "field" / "base.yaml")
    dataset = load_plantvillage()
    manifest = build_or_load_manifest(config, dataset)
    sources = [
        ("plantvillage", dataset[int(item["row"])]["image"])
        for item in manifest["train"]
        if item["class_label"].endswith("healthy")
    ]
    doc = split_plantdoc(load_plantdoc_index(), seed=seed)
    for row in doc["train"]:
        if row["target_name"] and row["target_name"].endswith("healthy"):
            sources.append(("plantdoc", Image.open(row["path"])))
    for index, (source, image) in enumerate(sources):
        stem = f"{index:05d}"
        image.convert("RGB").resize((size, size), Image.BILINEAR).save(out / f"{stem}.jpg", quality=92)
        empty.save(out / f"{stem}.png")
        rows.append({"id": index, "source": source, "split": "train", "lesion_fraction": 0.0})
    (out / "index.json").write_text(json.dumps(rows), encoding="utf-8")
    return out
