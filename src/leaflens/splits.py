"""Leaf-grouped train/val/test splits.

Test images are drawn only from the dataset's held-out split. Train and
validation images are drawn only from the dataset's train split. Every
``leaf_id`` is assigned to at most one of the three subsets, and at most
``max_images_per_leaf`` frames of that leaf are kept. Caps are per class so
the subset stays stratified. The RNG is seeded, and the chosen rows are
written to a manifest so later runs reuse the same images.
"""

from __future__ import annotations

import json
import random
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class Record:
    row: int
    class_label: str
    leaf_id: str
    official_split: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def leakage_aware_split(
    records: list[Record],
    *,
    seed: int,
    train_per_class: int,
    val_per_class: int,
    test_per_class: int,
    max_images_per_leaf: int = 2,
    class_order: list[str] | None = None,
) -> dict[str, Any]:
    if min(train_per_class, val_per_class, test_per_class) < 0:
        raise ValueError("Per-class caps must be non-negative.")
    if max_images_per_leaf < 1:
        raise ValueError("max_images_per_leaf must be at least 1.")

    grouped: dict[str, dict[str, dict[str, list[Record]]]] = defaultdict(
        lambda: {"train": defaultdict(list), "test": defaultdict(list)}
    )
    for record in records:
        bucket = record.official_split
        if bucket not in {"train", "test"}:
            continue
        grouped[record.class_label][bucket][record.leaf_id].append(record)

    labels = list(class_order) if class_order is not None else sorted(grouped)
    rng = random.Random(seed)
    train: list[Record] = []
    val: list[Record] = []
    test: list[Record] = []
    per_class: dict[str, dict[str, int]] = {}

    for label in labels:
        buckets = grouped.get(label)
        if buckets is None:
            per_class[label] = {"train": 0, "val": 0, "test": 0}
            continue
        test_leaves = list(buckets["test"].items())
        train_leaves = list(buckets["train"].items())
        rng.shuffle(test_leaves)
        rng.shuffle(train_leaves)

        test_recs = _take(test_leaves, test_per_class, max_images_per_leaf, rng)
        used = {rec.leaf_id for rec in test_recs}
        train_leaves = [(leaf_id, items) for leaf_id, items in train_leaves if leaf_id not in used]

        val_leaf_target = 0
        if len(train_leaves) > 1 and val_per_class > 0:
            share = val_per_class / max(train_per_class + val_per_class, 1)
            val_leaf_target = max(1, int(round(len(train_leaves) * share)))
            val_leaf_target = min(val_leaf_target, len(train_leaves) - 1)
        val_recs = _take(train_leaves[:val_leaf_target], val_per_class, max_images_per_leaf, rng)
        train_recs = _take(train_leaves[val_leaf_target:], train_per_class, max_images_per_leaf, rng)

        train.extend(train_recs)
        val.extend(val_recs)
        test.extend(test_recs)
        per_class[label] = {
            "train": len(train_recs),
            "val": len(val_recs),
            "test": len(test_recs),
        }

    _assert_no_leakage(train, val, test)
    return {
        "train": [rec.to_dict() for rec in train],
        "val": [rec.to_dict() for rec in val],
        "test": [rec.to_dict() for rec in test],
        "per_class": per_class,
        "seed": seed,
        "train_per_class": train_per_class,
        "val_per_class": val_per_class,
        "test_per_class": test_per_class,
        "max_images_per_leaf": max_images_per_leaf,
    }


def _take(
    leaves: list[tuple[str, list[Record]]],
    cap: int,
    max_images_per_leaf: int,
    rng: random.Random,
) -> list[Record]:
    chosen: list[Record] = []
    if cap == 0:
        return chosen
    for _leaf_id, items in leaves:
        if len(chosen) >= cap:
            break
        pool = list(items)
        rng.shuffle(pool)
        room = cap - len(chosen)
        chosen.extend(pool[: min(max_images_per_leaf, room)])
    return chosen


def _assert_no_leakage(train: list[Record], val: list[Record], test: list[Record]) -> None:
    sets = {
        "train": train,
        "val": val,
        "test": test,
    }
    leaves = {name: {rec.leaf_id for rec in rows} for name, rows in sets.items()}
    rows = {name: {rec.row for rec in rows} for name, rows in sets.items()}
    names = ("train", "val", "test")
    for i, left in enumerate(names):
        for right in names[i + 1 :]:
            shared_leaves = leaves[left] & leaves[right]
            shared_rows = rows[left] & rows[right]
            if shared_leaves or shared_rows:
                raise RuntimeError(f"Leakage between {left} and {right}.")
    for rec in test:
        if rec.official_split != "test":
            raise RuntimeError("A test image came from the official train split.")
    for rec in [*train, *val]:
        if rec.official_split != "train":
            raise RuntimeError("A train/val image came from the official test split.")


def save_manifest(manifest: dict[str, Any], path: str | Path) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def load_manifest(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))
