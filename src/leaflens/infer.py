"""Load a checkpoint and score one leaf photo."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import torch
from PIL import Image

from leaflens.classes import pretty_label
from leaflens.data import build_transforms
from leaflens.gradcam import GradCAM, overlay_heatmap
from leaflens.kb import advice_sections, get_entry
from leaflens.model import build_model
from leaflens.paths import project_root
from leaflens.severity import estimate_severity, lesion_overlay, looks_like_leaf

# Used only when a checkpoint carries no fitted threshold (older weights).
CONFIDENCE_THRESHOLD = 0.40
LEAF_AREA_THRESHOLD = 8.0
LESION_CHECKPOINT = "models/lesion_unet.pt"
_LESION_CACHE: dict[str, Any] = {}


def load_lesion_model(path: str | Path | None = None) -> Any | None:
    """Lesion U-Net if its weights exist, else ``None`` (severity falls back to HSV)."""
    target = Path(path) if path else project_root() / LESION_CHECKPOINT
    key = str(target)
    if key not in _LESION_CACHE:
        if not target.is_file():
            _LESION_CACHE[key] = None
        else:
            from leaflens.lesion import load_segmenter

            _LESION_CACHE[key] = load_segmenter(target)[0]
    return _LESION_CACHE[key]


def candidate_checkpoints() -> list[Path]:
    root = project_root()
    ordered: list[Path] = []
    comparison = root / "results" / "comparison.json"
    if comparison.is_file():
        import json

        payload = json.loads(comparison.read_text(encoding="utf-8"))
        best = payload.get("best_checkpoint")
        if best:
            ordered.append(root / best)
    ordered = [root / "models" / "leaflens_field.pt", *ordered]
    ordered.extend(
        [
            root / "models" / "leaflens.pt",
            root / "models" / "mobilenetv3_small.pt",
            root / "models" / "efficientnet_b0.pt",
        ]
    )
    seen: set[Path] = set()
    unique: list[Path] = []
    for path in ordered:
        resolved = path.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        unique.append(path)
    return unique


def resolve_checkpoint(explicit: str | None = None) -> Path | None:
    if explicit:
        path = Path(explicit)
        return path if path.is_file() else None
    for path in candidate_checkpoints():
        if path.is_file():
            return path
    return None


def load_checkpoint(path: str | Path, device: torch.device | None = None) -> tuple[torch.nn.Module, dict[str, Any]]:
    device = device or torch.device("cpu")
    try:
        blob = torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        blob = torch.load(path, map_location=device)
    meta = blob["meta"]
    model = build_model(meta["backbone"], int(meta["num_classes"]), pretrained=False)
    model.load_state_dict(blob["state_dict"])
    model.to(device)
    model.eval()
    return model, meta


def _prepare(image: Image.Image, image_size: int) -> torch.Tensor:
    transform = build_transforms(image_size, train=False)
    return transform(image.convert("RGB")).unsqueeze(0)


def rejection_reasons(
    confidence: float, severity: dict[str, Any], threshold: float = CONFIDENCE_THRESHOLD
) -> list[str]:
    reasons = []
    if not looks_like_leaf(severity, LEAF_AREA_THRESHOLD):
        reasons.append("not_enough_leaf")
    if confidence < threshold:
        reasons.append("low_confidence")
    return reasons


def predict_pil(
    model: torch.nn.Module,
    meta: dict[str, Any],
    image: Image.Image,
    *,
    device: torch.device | None = None,
    top_k: int = 3,
    lesion_model: Any | None = None,
) -> dict[str, Any]:
    device = device or torch.device("cpu")
    image = image.convert("RGB")
    severity = estimate_severity(image, lesion_model=lesion_model)
    lesion_mask = severity.pop("lesion_mask", None)
    temperature = float(meta.get("temperature", 1.0))
    threshold = float(meta.get("reject_threshold", CONFIDENCE_THRESHOLD))
    tensor = _prepare(image, int(meta["image_size"])).to(device)
    cam_engine = GradCAM(model)
    try:
        heatmap, _class_index = cam_engine.heatmap(tensor, class_index=None)
    finally:
        cam_engine.close()
    with torch.no_grad():
        logits = model(tensor)
        probabilities = torch.softmax(logits / temperature, dim=1)[0]
    k = min(top_k, probabilities.shape[0])
    values, indices = torch.topk(probabilities, k)
    classes: list[str] = list(meta["classes"])
    predictions = []
    for score, index in zip(values.tolist(), indices.tolist(), strict=True):
        label = classes[int(index)]
        entry = get_entry(label) or {}
        predictions.append(
            {
                "class_label": label,
                "display_name": pretty_label(label),
                "confidence": float(score),
                "crop_en": entry.get("crop_en", ""),
                "disease_en": entry.get("disease_en", ""),
                "crop_ur": entry.get("crop_ur", ""),
                "disease_ur": entry.get("disease_ur", ""),
                "healthy": bool(entry.get("healthy", False)),
            }
        )
    top = predictions[0]
    reasons = rejection_reasons(top["confidence"], severity, threshold)
    overlay = overlay_heatmap(image, heatmap)
    lesion_image = lesion_overlay(image, lesion_mask) if lesion_mask is not None else None
    message = _message(reasons, top)
    return {
        "rejected": bool(reasons),
        "rejection_reasons": reasons,
        "message": message,
        "predictions": predictions,
        "severity": severity,
        "advice_en": advice_sections(top["class_label"], "en"),
        "advice_ur": advice_sections(top["class_label"], "ur"),
        "overlay": overlay,
        "lesion_overlay": lesion_image,
        "temperature": temperature,
        "reject_threshold": threshold,
        "checkpoint_backbone": meta.get("backbone"),
        "image_size": int(meta["image_size"]),
    }


def _message(reasons: list[str], top: dict[str, Any]) -> str:
    if "not_enough_leaf" in reasons and "low_confidence" in reasons:
        return (
            "This photo does not look like a close-up of a leaf, and the model is unsure. "
            "The suggestions below are not a diagnosis."
        )
    if "not_enough_leaf" in reasons:
        return (
            "Too little of the frame looks like a leaf. Use a closer photo of a single leaf "
            "on a plain background. The suggestions below are not a diagnosis."
        )
    if "low_confidence" in reasons:
        return (
            f"The top class is only {top['confidence']:.0%} confident, below the calibrated cut-off. "
            "The photo may show a crop or problem the model was not trained on. Treat this as a "
            "hint and confirm it with a local agriculture extension officer."
        )
    if top.get("healthy"):
        return "The model reads this leaf as healthy. Keep scouting; a photo can miss early symptoms."
    return "Top class from the model. Confirm it before you spray anything."


def overlay_png_bytes(result: dict[str, Any]) -> bytes:
    buffer = io.BytesIO()
    result["overlay"].save(buffer, format="PNG")
    return buffer.getvalue()


def missing_weights_message() -> str:
    return (
        "Model weights were not found. Train with `leaflens train --config "
        "configs/mobilenetv3_small.yaml` or place a checkpoint at models/leaflens.pt. "
        "Diagnosis is turned off until a checkpoint is available."
    )

