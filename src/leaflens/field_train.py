"""Field-photo experiments: PlantVillage, PlantDoc, or both, frozen or fine-tuned.

Every run is scored on the same two held-out sets:

* the 608-image leaf-grouped PlantVillage test subset, and
* the 236-image PlantDoc test split (field photos), with labels mapped onto
  the PlantVillage classes.

Raw logits for validation and test sets are saved in ``logits.npz`` so
calibration and rejection thresholds can be fitted later without retraining.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import ConcatDataset, DataLoader, Dataset

from leaflens.classes import CLASS_TO_INDEX, CLASSES
from leaflens.config import dump_config, load_config
from leaflens.data import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    ManifestDataset,
    build_or_load_manifest,
    build_transforms,
    load_plantvillage,
)
from leaflens.engine import _device_from_config, fit, save_checkpoint
from leaflens.fielddata import FileDataset, load_plantdoc_index, split_plantdoc
from leaflens.model import build_model, count_parameters, freeze_for_transfer
from leaflens.paths import project_root
from leaflens.seed import set_seed


def field_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    """Accuracy and macro-F1 over the classes present in ``y_true``.

    This matches ``results/plantdoc_eval.json``: PlantDoc covers 27 of the 38
    PlantVillage classes, so absent classes are not averaged in.
    """
    labels = sorted(set(int(value) for value in y_true))
    return {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "n_classes_present": len(labels),
    }


@torch.no_grad()
def collect_logits(model: torch.nn.Module, dataset: Dataset, batch_size: int = 32) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    logits: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    for images, labels in loader:
        logits.append(model(images).float().numpy())
        targets.append(labels.numpy())
    return np.concatenate(logits), np.concatenate(targets)


def eval_sets(config: dict[str, Any], pv_dataset: Any | None = None) -> dict[str, Dataset]:
    """Validation and test sets shared by every experiment, in a fixed order."""
    image_size = int(config["data"]["image_size"])
    eval_tf = build_transforms(image_size, train=False)
    pv_dataset = pv_dataset if pv_dataset is not None else load_plantvillage()
    manifest = build_or_load_manifest(config, pv_dataset)
    doc = split_plantdoc(load_plantdoc_index(), seed=int(config["seed"]),
                         val_fraction=float(config["data"].get("plantdoc_val_fraction", 0.15)))
    return {
        "pv_val": ManifestDataset(pv_dataset, manifest["val"], eval_tf, CLASS_TO_INDEX),
        "pv_test": ManifestDataset(pv_dataset, manifest["test"], eval_tf, CLASS_TO_INDEX),
        "pd_val": FileDataset(doc["val"], eval_tf),
        "pd_test": FileDataset(doc["test"], eval_tf),
    }


def score_model(model: torch.nn.Module, sets: dict[str, Dataset], out_dir: Path) -> dict[str, Any]:
    arrays: dict[str, np.ndarray] = {}
    scores: dict[str, Any] = {}
    for name, dataset in sets.items():
        logits, targets = collect_logits(model, dataset)
        arrays[f"{name}_logits"] = logits
        arrays[f"{name}_targets"] = targets
        preds = logits.argmax(axis=1)
        if name.startswith("pv"):
            scores[name] = {
                "n": int(len(targets)),
                "accuracy": float(accuracy_score(targets, preds)),
                "macro_f1": float(f1_score(targets, preds, labels=list(range(len(CLASSES))),
                                           average="macro", zero_division=0)),
            }
        else:
            scores[name] = field_metrics(targets, preds)
    np.savez_compressed(out_dir / "logits.npz", **arrays)
    return scores


def run_field_experiment(config_path: str) -> dict[str, Any]:
    config = load_config(config_path)
    seed = int(config["seed"])
    set_seed(seed)
    torch.set_num_threads(int(config["train"].get("threads", 6)))
    device = _device_from_config()
    root = project_root()
    out_dir = root / config["output_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    dump_config(config, out_dir / "config.resolved.yaml")

    data_cfg = config["data"]
    sources = list(data_cfg.get("sources", ["plantvillage"]))
    image_size = int(data_cfg["image_size"])
    train_tf = build_transforms(image_size, train=True)
    eval_tf = build_transforms(image_size, train=False)
    pv_dataset = load_plantvillage(revision=data_cfg.get("revision", "v0.1.0"))
    manifest = build_or_load_manifest(config, pv_dataset)
    doc = split_plantdoc(load_plantdoc_index(), seed=seed,
                         val_fraction=float(data_cfg.get("plantdoc_val_fraction", 0.15)))

    train_parts: list[Dataset] = []
    val_parts: list[Dataset] = []
    if "plantvillage" in sources:
        train_parts.append(ManifestDataset(pv_dataset, manifest["train"], train_tf, CLASS_TO_INDEX))
        val_parts.append(ManifestDataset(pv_dataset, manifest["val"], eval_tf, CLASS_TO_INDEX))
    if "plantdoc" in sources:
        train_parts.append(FileDataset(doc["train"], train_tf))
        val_parts.append(FileDataset(doc["val"], eval_tf))
    train_set = ConcatDataset(train_parts)
    val_set = ConcatDataset(val_parts)
    batch_size = int(config["train"]["batch_size"])
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=int(data_cfg["num_workers"]))
    val_loader = DataLoader(val_set, batch_size=32, shuffle=False, num_workers=0)

    model = build_model(
        config["model"]["backbone"],
        int(config["model"]["num_classes"]),
        pretrained=bool(config["model"]["pretrained"]),
        dropout=float(config["model"]["dropout"]),
    )
    init = config["model"].get("init_checkpoint")
    if init:
        blob = torch.load(root / init, map_location="cpu", weights_only=False)
        model.load_state_dict(blob["state_dict"])
    train_last = int(config["train"].get("train_last_blocks", 0))
    freeze_for_transfer(
        model,
        freeze_backbone=bool(config["train"]["freeze_backbone"]),
        freeze_bn=bool(config["train"]["freeze_bn"]),
        train_last_blocks=train_last,
    )
    total, trainable = count_parameters(model)
    print(
        f"sources={sources} backbone={config['model']['backbone']} params={total} trainable={trainable} "
        f"n_train={len(train_set)} n_val={len(val_set)} threads={torch.get_num_threads()}",
        flush=True,
    )
    backbone_lr = config["train"].get("backbone_lr")
    history = fit(
        model,
        train_loader,
        val_loader,
        epochs=int(config["train"]["epochs"]),
        lr=float(config["train"]["lr"]),
        weight_decay=float(config["train"]["weight_decay"]),
        patience=int(config["train"]["patience"]),
        device=device,
        use_amp=False,
        out_dir=out_dir,
        class_names=CLASSES,
        backbone_lr=None if backbone_lr is None else float(backbone_lr),
    )
    started = time.perf_counter()
    sets = {
        "pv_val": ManifestDataset(pv_dataset, manifest["val"], eval_tf, CLASS_TO_INDEX),
        "pv_test": ManifestDataset(pv_dataset, manifest["test"], eval_tf, CLASS_TO_INDEX),
        "pd_val": FileDataset(doc["val"], eval_tf),
        "pd_test": FileDataset(doc["test"], eval_tf),
    }
    scores = score_model(model, sets, out_dir)
    metrics = {
        "name": config.get("name", out_dir.name),
        "backbone": config["model"]["backbone"],
        "sources": sources,
        "freeze_backbone": bool(config["train"]["freeze_backbone"]),
        "train_last_blocks": train_last,
        "lr": float(config["train"]["lr"]),
        "backbone_lr": None if backbone_lr is None else float(backbone_lr),
        "init_checkpoint": init,
        "parameter_count": total,
        "trainable_parameter_count": trainable,
        "n_train": len(train_set),
        "n_val": len(val_set),
        "n_plantdoc_train": len(doc["train"]) if "plantdoc" in sources else 0,
        "epochs_max": int(config["train"]["epochs"]),
        "epochs_ran": history["epochs_ran"],
        "best_val_macro_f1": history["best_val_macro_f1"],
        "train_seconds": history["seconds"],
        "eval_seconds": time.perf_counter() - started,
        "image_size": image_size,
        "seed": seed,
        "device": device.type,
        "scores": scores,
        "checkpoint": config["checkpoint"],
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    meta = {
        "backbone": config["model"]["backbone"],
        "num_classes": len(CLASSES),
        "classes": CLASSES,
        "image_size": image_size,
        "mean": list(IMAGENET_MEAN),
        "std": list(IMAGENET_STD),
        "freeze_backbone": bool(config["train"]["freeze_backbone"]),
        "train_last_blocks": train_last,
        "sources": sources,
        "scores": scores,
    }
    save_checkpoint(Path(config["checkpoint"]) if Path(config["checkpoint"]).is_absolute()
                    else root / config["checkpoint"], model, meta)
    print(json.dumps({"name": metrics["name"], "scores": scores}), flush=True)
    return metrics


def score_existing_checkpoint(checkpoint: str, config_path: str, out_dir: str) -> dict[str, Any]:
    """Score a saved checkpoint on the shared sets and save its logits."""
    from leaflens.infer import load_checkpoint

    config = load_config(config_path)
    torch.set_num_threads(int(config["train"].get("threads", 6)))
    model, meta = load_checkpoint(project_root() / checkpoint)
    destination = project_root() / out_dir
    destination.mkdir(parents=True, exist_ok=True)
    scores = score_model(model, eval_sets(config), destination)
    payload = {"name": destination.name, "checkpoint": checkpoint, "backbone": meta["backbone"],
               "freeze_backbone": meta.get("freeze_backbone", True), "sources": ["plantvillage"],
               "scores": scores}
    (destination / "metrics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload
