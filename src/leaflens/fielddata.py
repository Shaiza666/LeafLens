"""PlantDoc field photos as a PyTorch dataset in the PlantVillage label space.

PlantDoc ships a train split (2,342 images) and a test split (236 images).
The test split is only ever used for final scoring. A seeded, stratified
slice of the train split (``val_fraction``) is held back for early stopping,
temperature fitting, and threshold selection. Every PlantDoc label is mapped
onto one of the 38 PlantVillage classes by ``PLANTDOC_TO_PLANTVILLAGE``.
"""

from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms as T

from leaflens.classes import CLASS_TO_INDEX
from leaflens.field_eval import PLANTDOC_TO_PLANTVILLAGE
from leaflens.prepare import data_root


def plantdoc_dir(short_side: int = 288) -> Path:
    return data_root() / f"plantdoc_{short_side}"


def load_plantdoc_index(folder: Path | None = None) -> list[dict[str, Any]]:
    folder = folder or plantdoc_dir()
    path = folder / "index.json"
    if not path.is_file():
        raise FileNotFoundError(f"{path} is missing. Run `leaflens prepare-data --dataset plantdoc` first.")
    rows = json.loads(path.read_text(encoding="utf-8"))
    for row in rows:
        row["path"] = str(folder / row.get("file", f"{int(row['id']):05d}.jpg"))
        target = PLANTDOC_TO_PLANTVILLAGE.get(row["class_label"])
        row["target_name"] = target
        row["target"] = CLASS_TO_INDEX[target] if target in CLASS_TO_INDEX else None
    return rows


def split_plantdoc(
    rows: list[dict[str, Any]], *, seed: int = 42, val_fraction: float = 0.15
) -> dict[str, list[dict[str, Any]]]:
    """Return train / val / test lists. Test is the upstream test split, untouched."""
    by_label: dict[str, list[dict[str, Any]]] = defaultdict(list)
    test: list[dict[str, Any]] = []
    for row in rows:
        if row["target"] is None:
            continue
        if row["split"] == "test":
            test.append(row)
        else:
            by_label[row["class_label"]].append(row)
    rng = random.Random(seed)
    train: list[dict[str, Any]] = []
    val: list[dict[str, Any]] = []
    for label in sorted(by_label):
        items = sorted(by_label[label], key=lambda item: int(item["id"]))
        rng.shuffle(items)
        n_val = max(1, round(len(items) * val_fraction)) if len(items) > 2 else 0
        val.extend(items[:n_val])
        train.extend(items[n_val:])
    return {"train": train, "val": val, "test": test}


class FileDataset(Dataset):
    """Images on disk with integer targets (``-1`` for out-of-distribution sets)."""

    def __init__(self, items: list[dict[str, Any]], transform: T.Compose) -> None:
        self.items = items
        self.transform = transform

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        item = self.items[index]
        with Image.open(item["path"]) as image:
            tensor = self.transform(image.convert("RGB"))
        target = item.get("target")
        return tensor, -1 if target is None else int(target)
