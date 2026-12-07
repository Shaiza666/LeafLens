"""Training and evaluation loops.

The fit function only needs dataloaders, so the test suite can run it on a
tiny random model. ``run_training`` is the CLI entry that reads PlantVillage.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from leaflens.classes import CLASS_TO_INDEX, CLASSES, pretty_label
from leaflens.config import dump_config, load_config
from leaflens.data import (
    DATASET_CITATION,
    DATASET_ID,
    DATASET_LICENSE,
    IMAGENET_MEAN,
    IMAGENET_STD,
    build_or_load_manifest,
    load_plantvillage,
    make_loader,
)
from leaflens.model import (
    backbone_and_head_params,
    build_model,
    count_parameters,
    freeze_for_transfer,
)
from leaflens.paths import project_root
from leaflens.seed import set_seed


def _device_from_config() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _use_amp(config: dict[str, Any], device: torch.device) -> bool:
    flag = config["train"].get("amp", "auto")
    if flag == "auto":
        return device.type == "cuda"
    return bool(flag) and device.type == "cuda"


def fit(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    *,
    epochs: int,
    lr: float,
    weight_decay: float,
    patience: int,
    device: torch.device,
    use_amp: bool,
    out_dir: Path,
    class_names: list[str] | None = None,
    backbone_lr: float | None = None,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    model.to(device)
    parameters = [param for param in model.parameters() if param.requires_grad]
    if not parameters:
        raise RuntimeError("No trainable parameters. Check freeze_backbone.")
    if backbone_lr is None:
        groups: list[dict[str, Any]] = [{"params": parameters, "lr": lr}]
    else:
        trunk, head = backbone_and_head_params(model)
        groups = [{"params": head, "lr": lr}]
        if trunk:
            groups.append({"params": trunk, "lr": backbone_lr})
    optimizer = torch.optim.AdamW(groups, lr=lr, weight_decay=weight_decay)
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp) if use_amp else None
    names = class_names or CLASSES
    history: list[dict[str, float]] = []
    best_f1 = -1.0
    best_state = None
    stale = 0
    started = time.perf_counter()

    for epoch in range(1, epochs + 1):
        train_loss = _train_one_epoch(model, train_loader, optimizer, scaler, device, use_amp)
        val_metrics = evaluate_loader(model, val_loader, device, names)
        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_metrics["loss"],
            "val_accuracy": val_metrics["accuracy"],
            "val_macro_f1": val_metrics["macro_f1"],
        }
        history.append(row)
        print(
            f"epoch {epoch}: train_loss={train_loss:.4f} "
            f"val_loss={row['val_loss']:.4f} val_acc={row['val_accuracy']:.4f} "
            f"val_macro_f1={row['val_macro_f1']:.4f}",
            flush=True,
        )
        if row["val_macro_f1"] > best_f1:
            best_f1 = row["val_macro_f1"]
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                print(f"early stopping at epoch {epoch}", flush=True)
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    elapsed = time.perf_counter() - started
    payload = {
        "history": history,
        "best_val_macro_f1": best_f1,
        "epochs_ran": len(history),
        "seconds": elapsed,
    }
    (out_dir / "history.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    save_training_curves(history, out_dir / "training_curves.png")
    return payload


def _train_one_epoch(model, loader, optimizer, scaler, device, use_amp) -> float:
    model.train()
    _keep_frozen_bn(model)
    total = 0.0
    seen = 0
    for images, targets in tqdm(loader, leave=False):
        images = images.to(device)
        targets = targets.to(device)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, enabled=use_amp):
            logits = model(images)
            loss = F.cross_entropy(logits, targets)
        if scaler is None:
            loss.backward()
            optimizer.step()
        else:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        total += float(loss.item()) * images.size(0)
        seen += images.size(0)
    return total / max(seen, 1)


def _keep_frozen_bn(model: nn.Module) -> None:
    for module in model.modules():
        if isinstance(module, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
            if not any(param.requires_grad for param in module.parameters()):
                module.eval()


@torch.no_grad()
def evaluate_loader(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    class_names: list[str],
) -> dict[str, Any]:
    model.eval()
    losses = 0.0
    seen = 0
    truths: list[int] = []
    preds: list[int] = []
    for images, targets in loader:
        images = images.to(device)
        targets = targets.to(device)
        logits = model(images)
        loss = F.cross_entropy(logits, targets)
        losses += float(loss.item()) * images.size(0)
        seen += images.size(0)
        truths.extend(targets.cpu().tolist())
        preds.extend(logits.argmax(dim=1).cpu().tolist())
    y_true = np.asarray(truths)
    y_pred = np.asarray(preds)
    labels = list(range(len(class_names)))
    accuracy = float(accuracy_score(y_true, y_pred)) if seen else 0.0
    macro = float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)) if seen else 0.0
    report = classification_report(
        y_true,
        y_pred,
        labels=labels,
        target_names=class_names,
        zero_division=0,
        output_dict=True,
    )
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    return {
        "loss": losses / max(seen, 1),
        "accuracy": accuracy,
        "macro_f1": macro,
        "support": int(seen),
        "report": report,
        "confusion_matrix": cm.tolist(),
        "y_true": truths,
        "y_pred": preds,
    }


def save_training_curves(history: list[dict[str, float]], path: Path) -> None:
    if not history:
        return
    epochs = [row["epoch"] for row in history]
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.6))
    axes[0].plot(epochs, [row["train_loss"] for row in history], marker="o", color="#166534", label="train")
    axes[0].plot(epochs, [row["val_loss"] for row in history], marker="o", color="#b45309", label="val")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()
    axes[1].plot(epochs, [row["val_accuracy"] for row in history], marker="o", color="#166534", label="accuracy")
    axes[1].plot(epochs, [row["val_macro_f1"] for row in history], marker="o", color="#1d4ed8", label="macro-F1")
    axes[1].set_ylim(0, 1)
    axes[1].set_title("Validation")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()
    for axis in axes:
        axis.grid(True, alpha=0.3)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=140)
    plt.close(fig)


def save_confusion_matrix(matrix: list[list[int]], class_names: list[str], path: Path) -> None:
    array = np.asarray(matrix)
    fig, ax = plt.subplots(figsize=(12, 10))
    image = ax.imshow(array, interpolation="nearest", cmap="Greens")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    short = [pretty_label(name) for name in class_names]
    ticks = np.arange(len(short))
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels(short, rotation=90, fontsize=6)
    ax.set_yticklabels(short, fontsize=6)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion matrix (test subset)")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=140)
    plt.close(fig)


def save_checkpoint(path: Path, model: nn.Module, meta: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "meta": meta}, path)


def run_training(config_path: str) -> dict[str, Any]:
    config = load_config(config_path)
    set_seed(int(config["seed"]))
    device = _device_from_config()
    torch.set_num_threads(max(1, min(4, torch.get_num_threads())))
    root = project_root()
    out_dir = root / config["output_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    dump_config(config, out_dir / "config.resolved.yaml")

    revision = config["data"].get("revision", "v0.1.0")
    dataset = load_plantvillage(revision=revision)
    manifest = build_or_load_manifest(config, dataset)
    image_size = int(config["data"]["image_size"])
    batch_size = int(config["train"]["batch_size"])
    workers = int(config["data"]["num_workers"])
    loaders = {
        split: make_loader(
            dataset,
            manifest[split],
            image_size=image_size,
            batch_size=batch_size,
            train=split == "train",
            num_workers=workers,
            class_to_index=CLASS_TO_INDEX,
        )
        for split in ("train", "val", "test")
    }
    model = build_model(
        config["model"]["backbone"],
        int(config["model"]["num_classes"]),
        pretrained=bool(config["model"]["pretrained"]),
        dropout=float(config["model"]["dropout"]),
    )
    freeze_for_transfer(
        model,
        freeze_backbone=bool(config["train"]["freeze_backbone"]),
        freeze_bn=bool(config["train"]["freeze_bn"]),
    )
    total, trainable = count_parameters(model)
    use_amp = _use_amp(config, device)
    print(
        f"device={device.type} amp={use_amp} backbone={config['model']['backbone']} "
        f"params={total} trainable={trainable} "
        f"n_train={len(manifest['train'])} n_val={len(manifest['val'])} n_test={len(manifest['test'])}",
        flush=True,
    )
    history = fit(
        model,
        loaders["train"],
        loaders["val"],
        epochs=int(config["train"]["epochs"]),
        lr=float(config["train"]["lr"]),
        weight_decay=float(config["train"]["weight_decay"]),
        patience=int(config["train"]["patience"]),
        device=device,
        use_amp=use_amp,
        out_dir=out_dir,
        class_names=CLASSES,
    )
    test_metrics = evaluate_loader(model, loaders["test"], device, CLASSES)
    save_confusion_matrix(test_metrics["confusion_matrix"], CLASSES, out_dir / "confusion_matrix.png")
    report_txt = classification_report(
        test_metrics["y_true"],
        test_metrics["y_pred"],
        labels=list(range(len(CLASSES))),
        target_names=CLASSES,
        zero_division=0,
    )
    (out_dir / "classification_report.txt").write_text(report_txt, encoding="utf-8")
    (out_dir / "classification_report.json").write_text(
        json.dumps(test_metrics["report"], indent=2),
        encoding="utf-8",
    )
    metrics = {
        "backbone": config["model"]["backbone"],
        "accuracy": test_metrics["accuracy"],
        "macro_f1": test_metrics["macro_f1"],
        "test_loss": test_metrics["loss"],
        "n_train": len(manifest["train"]),
        "n_val": len(manifest["val"]),
        "n_test": test_metrics["support"],
        "best_val_macro_f1": history["best_val_macro_f1"],
        "epochs_ran": history["epochs_ran"],
        "train_seconds": history["seconds"],
        "parameter_count": total,
        "trainable_parameter_count": trainable,
        "image_size": image_size,
        "device": device.type,
        "amp": use_amp,
        "freeze_backbone": bool(config["train"]["freeze_backbone"]),
        "pretrained": bool(config["model"]["pretrained"]),
        "seed": int(config["seed"]),
        "dataset": DATASET_ID,
        "revision": revision,
        "license": DATASET_LICENSE,
        "citation": DATASET_CITATION,
        "source_rows": manifest.get("num_source_rows"),
        "subset_note": manifest.get("note"),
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
        "accuracy": test_metrics["accuracy"],
        "macro_f1": test_metrics["macro_f1"],
        "freeze_backbone": bool(config["train"]["freeze_backbone"]),
        "dataset": DATASET_ID,
        "revision": revision,
    }
    save_checkpoint(root / config["checkpoint"], model, meta)
    write_comparison(root / "results")
    print(
        f"test accuracy={metrics['accuracy']:.4f} macro_f1={metrics['macro_f1']:.4f}",
        flush=True,
    )
    return metrics


def write_comparison(results_root: Path) -> dict[str, Any]:
    rows = []
    for path in sorted(results_root.glob("*/metrics.json")):
        rows.append(json.loads(path.read_text(encoding="utf-8")))
    rows.sort(key=lambda row: row.get("macro_f1", 0.0), reverse=True)
    best = rows[0] if rows else None
    payload = {
        "selection_metric": "macro_f1",
        "models": rows,
        "best_backbone": None if best is None else best["backbone"],
        "best_checkpoint": None if best is None else best.get("checkpoint"),
        "lab_background_bias": (
            "PlantVillage leaves were photographed on plain backgrounds in controlled "
            "light. Scores on this set are higher than scores on field photos."
        ),
    }
    destination = results_root / "comparison.json"
    destination.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def run_evaluation(checkpoint: str, config_path: str, split: str = "test") -> dict[str, Any]:
    config = load_config(config_path)
    device = _device_from_config()
    dataset = load_plantvillage(revision=config["data"].get("revision", "v0.1.0"))
    manifest = build_or_load_manifest(config, dataset)
    if split not in manifest:
        raise ValueError(f"Unknown split {split}")
    from leaflens.infer import load_checkpoint

    model, meta = load_checkpoint(checkpoint, device=device)
    loader = make_loader(
        dataset,
        manifest[split],
        image_size=int(meta["image_size"]),
        batch_size=int(config["train"]["batch_size"]),
        train=False,
        num_workers=int(config["data"]["num_workers"]),
        class_to_index=CLASS_TO_INDEX,
    )
    metrics = evaluate_loader(model, loader, device, meta["classes"])
    return {
        "split": split,
        "accuracy": metrics["accuracy"],
        "macro_f1": metrics["macro_f1"],
        "support": metrics["support"],
    }
