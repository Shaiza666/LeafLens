"""How much of the leaf is diseased.

Two methods share one output format:

* ``lesion-segmentation``: a U-Net trained on PlantSeg marks lesion pixels.
  Severity is lesion pixels divided by leaf pixels, where the leaf mask is
  the colour leaf mask below joined with the predicted lesion pixels.
* ``hsv-color-heuristic``: the original fallback, used only when the lesion
  weights are missing. Pixels on the leaf outside a fixed green hue band
  are counted as affected. It is not a measured lesion area.

Grey laboratory backgrounds are excluded from the leaf mask by a saturation
cut in both methods.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from PIL import Image

METHOD = "hsv-color-heuristic"
NOTE = (
    "Percentage of leaf-like pixels whose hue is outside a fixed healthy-green "
    "band. Shadows, veins, pale cultivars, and some rust or mildew colours move "
    "this number. It is not a measured lesion area."
)
SEG_METHOD = "lesion-segmentation"
SEG_NOTE = (
    "Lesion pixels from a U-Net trained on PlantSeg field photos, divided by leaf "
    "pixels (colour leaf mask plus predicted lesions). On the PlantSeg test split "
    "the network's lesion masks overlap the hand-drawn masks with the Dice score "
    "listed in results/lesion/metrics.json. Treat the percentage as an estimate."
)


def _resized_rgb(image: Image.Image, max_side: int | None = 480) -> Image.Image:
    rgb = image.convert("RGB")
    if max_side:
        scale = max_side / max(rgb.size)
        if scale < 1:
            rgb = rgb.resize((max(1, int(rgb.width * scale)), max(1, int(rgb.height * scale))))
    return rgb


def hsv_masks(image: Image.Image, max_side: int | None = 480) -> tuple[np.ndarray, np.ndarray]:
    """Boolean (leaf, affected) masks from the colour rule."""
    hsv = np.asarray(_resized_rgb(image, max_side).convert("HSV"))
    hue = hsv[:, :, 0].astype(np.int16)
    sat = hsv[:, :, 1].astype(np.int16)
    val = hsv[:, :, 2].astype(np.int16)
    # PIL hue is 0-255. Green sits roughly in the middle of that wheel.
    leaf = (sat > 40) & (val > 35)
    healthy = leaf & (hue >= 35) & (hue <= 105) & (sat >= 45)
    return leaf, leaf & ~healthy


def estimate_severity(image: Image.Image, lesion_model: Any | None = None) -> dict[str, Any]:
    if lesion_model is not None:
        return _segmentation_severity(image, lesion_model)
    leaf, affected = hsv_masks(image)
    leaf_count = int(leaf.sum())
    severity = 0.0 if leaf_count == 0 else int(affected.sum()) / leaf_count
    pct = float(severity * 100.0)
    return {
        "severity_pct": round(pct, 2),
        "band": severity_band(pct),
        "leaf_area_pct": round(float(leaf_count / max(leaf.size, 1) * 100.0), 2),
        "lesion_area_pct": None,
        "method": METHOD,
        "note": NOTE,
    }


def _segmentation_severity(image: Image.Image, lesion_model: Any) -> dict[str, Any]:
    from leaflens.lesion import INPUT_SIZE, predict_lesion_mask

    lesion = predict_lesion_mask(lesion_model, image, size=INPUT_SIZE)
    small = image.convert("RGB").resize((INPUT_SIZE, INPUT_SIZE), Image.BILINEAR)
    colour_leaf, _ = hsv_masks(small, max_side=None)
    leaf = colour_leaf | lesion
    leaf_count = int(leaf.sum())
    lesion_count = int(lesion.sum())
    severity = 0.0 if leaf_count == 0 else lesion_count / leaf_count
    pct = float(severity * 100.0)
    return {
        "severity_pct": round(pct, 2),
        "band": severity_band(pct),
        "leaf_area_pct": round(float(leaf_count / leaf.size * 100.0), 2),
        "lesion_area_pct": round(float(lesion_count / leaf.size * 100.0), 2),
        "method": SEG_METHOD,
        "note": SEG_NOTE,
        "lesion_mask": lesion,
    }


def severity_band(percent: float) -> str:
    if percent < 5:
        return "little visible change"
    if percent < 20:
        return "limited"
    if percent < 45:
        return "moderate"
    return "widespread"


def looks_like_leaf(stats: dict[str, Any], minimum_leaf_pct: float = 8.0) -> bool:
    return float(stats["leaf_area_pct"]) >= minimum_leaf_pct


def lesion_overlay(image: Image.Image, mask: np.ndarray, alpha: float = 0.45) -> Image.Image:
    """Tint predicted lesion pixels orange on a copy of the photo."""
    rgb = image.convert("RGB")
    full = Image.fromarray(mask.astype(np.uint8) * 255).resize(rgb.size, Image.NEAREST)
    base = np.asarray(rgb).astype(np.float32)
    sel = np.asarray(full) > 127
    tint = np.array([249, 115, 22], dtype=np.float32)
    base[sel] = base[sel] * (1 - alpha) + tint * alpha
    return Image.fromarray(base.astype(np.uint8))
