"""Optional field-photo check on PlantDoc.

PlantDoc labels are not the PlantVillage folder names. Only classes with a
clear one-to-one mapping are scored. The number is a domain-shift check on a
small test split, not a leaderboard result.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score

from leaflens.classes import CLASS_TO_INDEX
from leaflens.data import build_transforms
from leaflens.infer import load_checkpoint
from leaflens.paths import project_root

# PlantDoc class_label -> PlantVillage class_label. Unmapped names are skipped.
PLANTDOC_TO_PLANTVILLAGE: dict[str, str] = {
    "Apple Scab Leaf": "Apple___Apple_scab",
    "Apple leaf": "Apple___healthy",
    "Apple rust leaf": "Apple___Cedar_apple_rust",
    "Bell_pepper leaf": "Pepper,_bell___healthy",
    "Bell_pepper leaf spot": "Pepper,_bell___Bacterial_spot",
    "Blueberry leaf": "Blueberry___healthy",
    "Cherry leaf": "Cherry_(including_sour)___healthy",
    "Corn Gray leaf spot": "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot",
    "Corn leaf blight": "Corn_(maize)___Northern_Leaf_Blight",
    "Corn rust leaf": "Corn_(maize)___Common_rust_",
    "Peach leaf": "Peach___healthy",
    "Potato leaf early blight": "Potato___Early_blight",
    "Potato leaf late blight": "Potato___Late_blight",
    "Raspberry leaf": "Raspberry___healthy",
    "Soyabean leaf": "Soybean___healthy",
    "Squash Powdery mildew leaf": "Squash___Powdery_mildew",
    "Strawberry leaf": "Strawberry___healthy",
    "Tomato Early blight leaf": "Tomato___Early_blight",
    "Tomato Septoria leaf spot": "Tomato___Septoria_leaf_spot",
    "Tomato leaf": "Tomato___healthy",
    "Tomato leaf bacterial spot": "Tomato___Bacterial_spot",
    "Tomato leaf late blight": "Tomato___Late_blight",
    "Tomato leaf mosaic virus": "Tomato___Tomato_mosaic_virus",
    "Tomato leaf yellow virus": "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    "Tomato mold leaf": "Tomato___Leaf_Mold",
    "Tomato two spotted spider mites leaf": "Tomato___Spider_mites Two-spotted_spider_mite",
    "grape leaf": "Grape___healthy",
    "grape leaf black rot": "Grape___Black_rot",
}


def load_plantdoc(revision: str = "v0.1.0") -> Any:
    from datasets import load_dataset

    return load_dataset("geraldmc/plantdoc-full", revision=revision, split="train")


def evaluate_plantdoc(checkpoint: str | Path, revision: str = "v0.1.0") -> dict[str, Any]:
    dataset = load_plantdoc(revision=revision)
    model, meta = load_checkpoint(checkpoint)
    model.eval()
    transform = build_transforms(int(meta["image_size"]), train=False)
    truths: list[int] = []
    preds: list[int] = []
    skipped_unmapped = 0
    skipped_split = 0
    unknown_labels: set[str] = set()
    for row in dataset:
        if str(row["split"]) != "test":
            skipped_split += 1
            continue
        label = str(row["class_label"])
        target_name = PLANTDOC_TO_PLANTVILLAGE.get(label)
        if target_name is None or target_name not in CLASS_TO_INDEX:
            skipped_unmapped += 1
            unknown_labels.add(label)
            continue
        image = row["image"].convert("RGB")
        tensor = transform(image).unsqueeze(0)
        with torch.no_grad():
            pred = int(model(tensor).argmax(dim=1).item())
        truths.append(CLASS_TO_INDEX[target_name])
        preds.append(pred)
    y_true = np.asarray(truths)
    y_pred = np.asarray(preds)
    support = int(len(truths))
    if support == 0:
        accuracy = None
        macro = None
    else:
        labels = sorted(set(truths))
        accuracy = float(accuracy_score(y_true, y_pred))
        macro = float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0))
    payload: dict[str, Any] = {
        "status": "ok",
        "dataset": "geraldmc/plantdoc-full",
        "revision": revision,
        "license": "CC-BY-4.0",
        "citation": "Singh et al., PlantDoc, 2020.",
        "split": "test",
        "n_scored": support,
        "n_skipped_non_test": skipped_split,
        "n_skipped_unmapped": skipped_unmapped,
        "unmapped_labels": sorted(unknown_labels),
        "accuracy": accuracy,
        "macro_f1": macro,
        "checkpoint": str(checkpoint),
        "note": (
            "Field photos with cluttered backgrounds. Labels were mapped by hand onto "
            "PlantVillage classes where the correspondence is direct. Cherry and some "
            "pepper classes are only approximate. Per-class PlantDoc test counts are "
            "tiny, so this figure is a domain-shift check, not a stable benchmark."
        ),
    }
    destination = project_root() / "results" / "plantdoc_eval.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload
