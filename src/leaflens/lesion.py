"""Lesion segmentation: a small U-Net on an ImageNet MobileNetV3 encoder.

Trained on PlantSeg (in-the-wild photos with pixel-level disease masks).
All 115 PlantSeg disease ids are merged into one "lesion" class, so the
network answers one question per pixel: diseased tissue or not.

Severity is reported as lesion pixels divided by leaf pixels. The lesion
mask comes from this network. The leaf mask is the colour leaf mask from
``leaflens.severity`` joined with the predicted lesion pixels, because
PlantSeg has no leaf outlines to train a leaf segmenter on.
"""

from __future__ import annotations

import json
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset

from leaflens.data import IMAGENET_MEAN, IMAGENET_STD
from leaflens.paths import project_root
from leaflens.prepare import data_root

DEFAULT_ENCODER = "mobilenetv3_large_100"
INPUT_SIZE = 256


class _Up(nn.Module):
    def __init__(self, in_ch: int, skip_ch: int, out_ch: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch + skip_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor, skip: torch.Tensor | None) -> torch.Tensor:
        size = skip.shape[-2:] if skip is not None else (x.shape[-2] * 2, x.shape[-1] * 2)
        x = F.interpolate(x, size=size, mode="bilinear", align_corners=False)
        if skip is not None:
            x = torch.cat([x, skip], dim=1)
        return self.block(x)


class LesionUNet(nn.Module):
    def __init__(self, encoder: str = DEFAULT_ENCODER, pretrained: bool = False,
                 decoder_channels: tuple[int, ...] = (128, 64, 48, 32, 16)) -> None:
        super().__init__()
        import timm

        self.encoder_name = encoder
        self.encoder = timm.create_model(encoder, pretrained=pretrained, features_only=True)
        chs = list(self.encoder.feature_info.channels())  # strides 2, 4, 8, 16, 32
        skips = chs[:-1][::-1] + [0]
        ups = []
        in_ch = chs[-1]
        for skip_ch, out_ch in zip(skips, decoder_channels, strict=True):
            ups.append(_Up(in_ch, skip_ch, out_ch))
            in_ch = out_ch
        self.decoder = nn.ModuleList(ups)
        self.head = nn.Conv2d(in_ch, 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.encoder(x)
        y = feats[-1]
        skips = feats[:-1][::-1] + [None]
        for up, skip in zip(self.decoder, skips, strict=True):
            y = up(y, skip)
        return self.head(y)


def _normalize(array: np.ndarray) -> torch.Tensor:
    tensor = torch.from_numpy(np.array(array, copy=True)).permute(2, 0, 1).float() / 255.0
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    return (tensor - mean) / std


class PlantSegDataset(Dataset):
    def __init__(self, rows: list[dict[str, Any]], folder: Path, train: bool, seed: int = 42) -> None:
        self.rows = rows
        self.folder = folder
        self.train = train
        self.rng = random.Random(seed)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        row = self.rows[index]
        stem = f"{int(row['id']):05d}"
        folder = Path(row["folder"]) if "folder" in row else self.folder
        image = np.asarray(Image.open(folder / f"{stem}.jpg").convert("RGB"))
        mask = np.asarray(Image.open(folder / f"{stem}.png")) > 127
        if self.train:
            if self.rng.random() < 0.5:
                image, mask = image[:, ::-1], mask[:, ::-1]
            if self.rng.random() < 0.5:
                image, mask = image[::-1], mask[::-1]
            k = self.rng.randrange(4)
            image, mask = np.rot90(image, k), np.rot90(mask, k)
            gain = self.rng.uniform(0.8, 1.2)
            image = np.clip(image.astype(np.float32) * gain, 0, 255).astype(np.uint8)
        image = np.ascontiguousarray(image)
        mask = np.ascontiguousarray(mask)
        return _normalize(image), torch.from_numpy(mask.astype(np.float32))[None]


def load_plantseg_index(size: int = INPUT_SIZE) -> tuple[list[dict[str, Any]], Path]:
    folder = data_root() / f"plantseg_{size}"
    path = folder / "index.json"
    if not path.is_file():
        raise FileNotFoundError(f"{path} is missing. Run `leaflens prepare-data --dataset plantseg` first.")
    return json.loads(path.read_text(encoding="utf-8")), folder


def dice_bce_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    bce = F.binary_cross_entropy_with_logits(logits, target)
    prob = torch.sigmoid(logits)
    inter = (prob * target).sum(dim=(1, 2, 3))
    denom = prob.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3))
    dice = 1 - (2 * inter + 1) / (denom + 1)
    return bce + dice.mean()


class SegCounter:
    """Pixel counts for dataset-level (micro) and per-image (mean) Dice and IoU."""

    def __init__(self) -> None:
        self.tp = self.fp = self.fn = 0
        self.dice: list[float] = []
        self.iou: list[float] = []

    def update(self, pred: np.ndarray, truth: np.ndarray) -> None:
        for p, t in zip(pred, truth, strict=True):
            tp = int(np.logical_and(p, t).sum())
            fp = int(np.logical_and(p, ~t).sum())
            fn = int(np.logical_and(~p, t).sum())
            self.tp += tp
            self.fp += fp
            self.fn += fn
            if tp + fp + fn == 0:
                self.dice.append(1.0)
                self.iou.append(1.0)
            else:
                self.dice.append(2 * tp / (2 * tp + fp + fn))
                self.iou.append(tp / (tp + fp + fn))

    def summary(self) -> dict[str, Any]:
        tp, fp, fn = self.tp, self.fp, self.fn
        return {
            "n_images": len(self.dice),
            "dice_micro": 2 * tp / max(2 * tp + fp + fn, 1),
            "iou_micro": tp / max(tp + fp + fn, 1),
            "dice_mean_per_image": float(np.mean(self.dice)) if self.dice else None,
            "iou_mean_per_image": float(np.mean(self.iou)) if self.iou else None,
            "precision_micro": tp / max(tp + fp, 1),
            "recall_micro": tp / max(tp + fn, 1),
        }


@torch.no_grad()
def evaluate_segmenter(model: nn.Module, loader: DataLoader, threshold: float = 0.5) -> dict[str, Any]:
    model.eval()
    counter = SegCounter()
    for images, masks in loader:
        prob = torch.sigmoid(model(images))
        counter.update((prob >= threshold).squeeze(1).numpy(), masks.squeeze(1).numpy() > 0.5)
    return counter.summary()


def hsv_baseline_on_plantseg(rows: list[dict[str, Any]], folder: Path) -> dict[str, Any]:
    """Score the old colour rule's 'affected' pixels against PlantSeg lesion masks."""
    from leaflens.severity import hsv_masks

    counter = SegCounter()
    for row in rows:
        stem = f"{int(row['id']):05d}"
        image = Image.open(folder / f"{stem}.jpg").convert("RGB")
        truth = np.asarray(Image.open(folder / f"{stem}.png")) > 127
        _leaf, affected = hsv_masks(image, max_side=None)
        counter.update(affected[None], truth[None])
    return counter.summary()


def train_segmenter(
    *,
    encoder: str = DEFAULT_ENCODER,
    epochs: int = 8,
    batch_size: int = 12,
    lr: float = 1e-3,
    encoder_lr: float = 3e-4,
    train_limit: int | None = None,
    seed: int = 42,
    threads: int = 4,
    out_dir: str = "results/lesion",
    checkpoint: str = "models/lesion_unet.pt",
    init_checkpoint: str | None = None,
    healthy_negatives: bool = False,
    train_seed: int | None = None,
) -> dict[str, Any]:
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(threads)
    rows, folder = load_plantseg_index()
    train_rows = [row for row in rows if row["split"] == "train"]
    val_rows = [row for row in rows if row["split"] == "validation"]
    test_rows = [row for row in rows if row["split"] == "test"]
    if train_limit and train_limit < len(train_rows):
        train_rows = random.Random(seed if train_seed is None else train_seed).sample(train_rows, train_limit)
    n_plantseg_train = len(train_rows)
    n_negatives = 0
    if healthy_negatives:
        neg_folder = data_root() / f"healthy_negatives_{INPUT_SIZE}"
        index_path = neg_folder / "index.json"
        if not index_path.is_file():
            raise FileNotFoundError(f"{index_path} is missing. Run `leaflens prepare-data --dataset negatives`.")
        negatives = json.loads(index_path.read_text(encoding="utf-8"))
        for row in negatives:
            row["folder"] = str(neg_folder)
        n_negatives = len(negatives)
        train_rows = train_rows + negatives
    destination = project_root() / out_dir
    destination.mkdir(parents=True, exist_ok=True)
    train_loader = DataLoader(PlantSegDataset(train_rows, folder, train=True, seed=seed),
                              batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(PlantSegDataset(val_rows, folder, train=False), batch_size=16)
    test_loader = DataLoader(PlantSegDataset(test_rows, folder, train=False), batch_size=16)

    model = LesionUNet(encoder, pretrained=init_checkpoint is None)
    if init_checkpoint:
        init_model, _ = load_segmenter(project_root() / init_checkpoint)
        model.load_state_dict(init_model.state_dict())
    optimizer = torch.optim.AdamW(
        [
            {"params": model.encoder.parameters(), "lr": encoder_lr},
            {"params": list(model.decoder.parameters()) + list(model.head.parameters()), "lr": lr},
        ],
        weight_decay=1e-4,
    )
    steps = epochs * len(train_loader)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=[encoder_lr, lr], total_steps=steps, pct_start=0.1
    )
    history = []
    best = -1.0
    best_state = None
    started = time.perf_counter()
    print(f"encoder={encoder} n_train={len(train_rows)} n_val={len(val_rows)} n_test={len(test_rows)} "
          f"params={sum(p.numel() for p in model.parameters())}", flush=True)
    for epoch in range(1, epochs + 1):
        model.train()
        total = 0.0
        seen = 0
        for images, masks in train_loader:
            optimizer.zero_grad(set_to_none=True)
            loss = dice_bce_loss(model(images), masks)
            loss.backward()
            optimizer.step()
            scheduler.step()
            total += float(loss.item()) * images.size(0)
            seen += images.size(0)
        val = evaluate_segmenter(model, val_loader)
        row = {"epoch": epoch, "train_loss": total / max(seen, 1), **{f"val_{k}": v for k, v in val.items()},
               "elapsed_s": time.perf_counter() - started}
        history.append(row)
        print(json.dumps(row), flush=True)
        if val["dice_micro"] > best:
            best = val["dice_micro"]
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    train_seconds = time.perf_counter() - started
    if best_state is not None:
        model.load_state_dict(best_state)
    test = evaluate_segmenter(model, test_loader)
    print("test", json.dumps(test), flush=True)
    meta = {"encoder": encoder, "input_size": INPUT_SIZE, "threshold": 0.5,
            "mean": list(IMAGENET_MEAN), "std": list(IMAGENET_STD),
            "trained_on": "PlantSeg train split (binary lesion vs background)"}
    path = project_root() / checkpoint
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "meta": meta}, path)
    metrics = {
        "encoder": encoder,
        "input_size": INPUT_SIZE,
        "n_train": len(train_rows),
        "n_plantseg_train": n_plantseg_train,
        "n_healthy_negatives": n_negatives,
        "init_checkpoint": init_checkpoint,
        "n_train_available": sum(1 for r in rows if r["split"] == "train"),
        "n_val": len(val_rows),
        "n_test": len(test_rows),
        "epochs": epochs,
        "batch_size": batch_size,
        "train_seconds": train_seconds,
        "best_val_dice_micro": best,
        "test": test,
        "threshold": 0.5,
        "seed": seed,
        "checkpoint": checkpoint,
        "history": history,
        "note": ("Masks and images resized to 256x256 before training and scoring. All PlantSeg "
                 "disease ids are merged into one lesion class."),
    }
    (destination / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def load_segmenter(path: str | Path) -> tuple[nn.Module, dict[str, Any]]:
    blob = torch.load(path, map_location="cpu", weights_only=False)
    meta = blob["meta"]
    model = LesionUNet(meta["encoder"], pretrained=False)
    # Shipped weights are stored as float16 to halve the file; inference runs in float32.
    model.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in blob["state_dict"].items()})
    model.eval()
    return model, meta


@torch.no_grad()
def predict_lesion_mask(model: nn.Module, image: Image.Image, size: int = INPUT_SIZE,
                        threshold: float = 0.5) -> np.ndarray:
    """Boolean lesion mask at ``size``×``size``."""
    array = np.asarray(image.convert("RGB").resize((size, size), Image.BILINEAR))
    prob = torch.sigmoid(model(_normalize(array)[None]))[0, 0].numpy()
    return prob >= threshold
