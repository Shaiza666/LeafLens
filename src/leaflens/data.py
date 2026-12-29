"""PlantVillage loading and PyTorch datasets.

Images stay in the Hugging Face cache. The manifest stores row indices into
``geraldmc/plantvillage-full`` at a pinned revision, plus the class and leaf
id so a shuffled upstream file fails loudly instead of training on the wrong
label.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

from leaflens.classes import CLASSES
from leaflens.paths import project_root
from leaflens.splits import Record, leakage_aware_split, load_manifest, save_manifest

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

DATASET_ID = "geraldmc/plantvillage-full"
DATASET_REVISION = "v0.1.0"
DATASET_LICENSE = "CC0-1.0"
DATASET_CITATION = "Mohanty, Hughes, and Salathé, Frontiers in Plant Science, 2016."


def build_transforms(image_size: int, train: bool) -> T.Compose:
    if train:
        return T.Compose(
            [
                T.RandomResizedCrop(image_size, scale=(0.7, 1.0)),
                T.RandomHorizontalFlip(),
                T.RandomVerticalFlip(),
                T.RandomRotation(15),
                T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.03),
                T.ToTensor(),
                T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            ]
        )
    resize = int(round(image_size * 1.14))
    return T.Compose(
        [
            T.Resize(resize),
            T.CenterCrop(image_size),
            T.ToTensor(),
            T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


def load_plantvillage(revision: str = DATASET_REVISION, cache_dir: str | None = None) -> Any:
    """Download (if needed) and return the single HF split that holds every image."""
    from datasets import load_dataset

    hf_home = os.environ.setdefault("HF_HOME", "/tmp/hf-home")
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    kwargs: dict[str, Any] = {
        "revision": revision,
        "split": "train",
    }
    if cache_dir:
        kwargs["cache_dir"] = cache_dir
    elif hf_home:
        kwargs["cache_dir"] = str(Path(hf_home) / "datasets")
    return load_dataset(DATASET_ID, **kwargs)


def records_from_dataset(dataset: Any) -> list[Record]:
    labels = dataset["class_label"]
    leaf_ids = dataset["leaf_id"]
    splits = dataset["split"]
    records: list[Record] = []
    for index, (label, leaf_id, official) in enumerate(zip(labels, leaf_ids, splits, strict=True)):
        records.append(
            Record(
                row=index,
                class_label=str(label),
                leaf_id=str(leaf_id),
                official_split=str(official),
            )
        )
    return records


def build_or_load_manifest(config: dict[str, Any], dataset: Any | None = None) -> dict[str, Any]:
    data_cfg = config["data"]
    path = project_root() / data_cfg["manifest"]
    if path.is_file():
        manifest = load_manifest(path)
        _check_manifest_compat(manifest, data_cfg)
        return manifest
    if dataset is None:
        dataset = load_plantvillage(revision=data_cfg.get("revision", DATASET_REVISION))
    records = records_from_dataset(dataset)
    manifest = leakage_aware_split(
        records,
        seed=int(config["seed"]),
        train_per_class=int(data_cfg["train_per_class"]),
        val_per_class=int(data_cfg["val_per_class"]),
        test_per_class=int(data_cfg["test_per_class"]),
        max_images_per_leaf=int(data_cfg["max_images_per_leaf"]),
        class_order=list(CLASSES),
    )
    manifest["dataset"] = data_cfg.get("dataset", DATASET_ID)
    manifest["revision"] = data_cfg.get("revision", DATASET_REVISION)
    manifest["license"] = DATASET_LICENSE
    manifest["num_source_rows"] = len(records)
    manifest["note"] = (
        "Subset of PlantVillage. Test rows come only from the mirror's leaf-grouped "
        "held-out split. Train and val rows come only from its train split, and no "
        "leaf_id is shared across train, val, and test. Caps mean this is not the "
        "full 54,304-image corpus."
    )
    save_manifest(manifest, path)
    return manifest


def _check_manifest_compat(manifest: dict[str, Any], data_cfg: dict[str, Any]) -> None:
    expected = {
        "train_per_class": int(data_cfg["train_per_class"]),
        "val_per_class": int(data_cfg["val_per_class"]),
        "test_per_class": int(data_cfg["test_per_class"]),
        "max_images_per_leaf": int(data_cfg["max_images_per_leaf"]),
    }
    for key, value in expected.items():
        if int(manifest.get(key, value)) != value:
            raise RuntimeError(
                f"Existing manifest has {key}={manifest.get(key)} but the config asks for "
                f"{value}. Delete {data_cfg['manifest']} to rebuild the split."
            )


class ManifestDataset(Dataset):
    def __init__(
        self,
        hf_dataset: Any,
        items: list[dict[str, Any]],
        transform: T.Compose,
        class_to_index: dict[str, int],
    ) -> None:
        self.hf_dataset = hf_dataset
        self.items = items
        self.transform = transform
        self.class_to_index = class_to_index

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        item = self.items[index]
        row = self.hf_dataset[int(item["row"])]
        label_name = str(row["class_label"])
        if label_name != item["class_label"] or str(row["leaf_id"]) != item["leaf_id"]:
            raise RuntimeError(
                "Row "
                f"{item['row']} no longer matches the manifest "
                f"({item['class_label']} / {item['leaf_id']}). "
                "The dataset revision may have moved."
            )
        image = row["image"]
        if not isinstance(image, Image.Image):
            image = Image.fromarray(image)
        tensor = self.transform(image.convert("RGB"))
        target = self.class_to_index[label_name]
        return tensor, target


def make_loader(
    hf_dataset: Any,
    items: list[dict[str, Any]],
    *,
    image_size: int,
    batch_size: int,
    train: bool,
    num_workers: int,
    class_to_index: dict[str, int],
) -> DataLoader:
    dataset = ManifestDataset(
        hf_dataset,
        items,
        build_transforms(image_size, train=train),
        class_to_index,
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=train,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
