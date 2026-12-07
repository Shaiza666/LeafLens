"""YAML configs layered on top of conservative defaults."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml

DEFAULTS: dict[str, Any] = {
    "seed": 42,
    "data": {
        "dataset": "geraldmc/plantvillage-full",
        "revision": "v0.1.0",
        "image_size": 160,
        "train_per_class": 16,
        "val_per_class": 6,
        "test_per_class": 8,
        "max_images_per_leaf": 2,
        "num_workers": 0,
        "manifest": "results/split_manifest.json",
    },
    "model": {
        "backbone": "mobilenetv3_small_100",
        "pretrained": True,
        "num_classes": 38,
        "dropout": 0.2,
    },
    "train": {
        "epochs": 4,
        "batch_size": 16,
        "lr": 1.0e-3,
        "weight_decay": 1.0e-4,
        "patience": 2,
        "amp": "auto",
        "freeze_backbone": True,
        "freeze_bn": True,
    },
    "output_dir": "results/mobilenetv3_small",
    "checkpoint": "models/mobilenetv3_small.pt",
}


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_config(path: str | Path) -> dict[str, Any]:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"Config {path} must be a mapping.")
    base = raw.pop("base", None)
    if base:
        parent = load_config(Path(path).parent / base)
        return deep_merge(parent, raw)
    return deep_merge(DEFAULTS, raw)


def dump_config(config: dict[str, Any], path: str | Path) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
