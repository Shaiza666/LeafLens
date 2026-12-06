"""Colour heuristic for how much of the leaf looks unlike healthy green.

This is not a trained segmentation model. Grey laboratory backgrounds are
ignored by a saturation cut. Pixels on the remaining leaf that fall outside
a fixed green hue band are counted as affected. Veins, gloss, shadow, and
naturally yellow cultivars can be counted too, so the percentage is a rough
visual estimate.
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


def _as_hsv(image: Image.Image, max_side: int = 480) -> np.ndarray:
    rgb = image.convert("RGB")
    scale = max_side / max(rgb.size)
    if scale < 1:
        rgb = rgb.resize((max(1, int(rgb.width * scale)), max(1, int(rgb.height * scale))))
    return np.asarray(rgb.convert("HSV"))


def estimate_severity(image: Image.Image) -> dict[str, Any]:
    hsv = _as_hsv(image)
    hue = hsv[:, :, 0].astype(np.int16)
    sat = hsv[:, :, 1].astype(np.int16)
    val = hsv[:, :, 2].astype(np.int16)
    # PIL hue is 0-255. Green sits roughly in the middle of that wheel.
    leaf = (sat > 40) & (val > 35)
    healthy = leaf & (hue >= 35) & (hue <= 105) & (sat >= 45)
    affected = leaf & ~healthy
    leaf_count = int(leaf.sum())
    affected_count = int(affected.sum())
    total = int(leaf.size)
    leaf_area = leaf_count / max(total, 1)
    if leaf_count == 0:
        severity = 0.0
    else:
        severity = affected_count / leaf_count
    pct = float(severity * 100.0)
    return {
        "severity_pct": round(pct, 2),
        "band": severity_band(pct),
        "leaf_area_pct": round(float(leaf_area * 100.0), 2),
        "method": METHOD,
        "note": NOTE,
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
