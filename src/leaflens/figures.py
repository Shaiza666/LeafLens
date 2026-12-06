"""Save Grad-CAM examples and a few leaves for the app gallery.

Uses the pinned manifest so the pictures in the README are images the test
split actually contains.
"""

from __future__ import annotations

from pathlib import Path

from PIL import Image

from leaflens.classes import pretty_label
from leaflens.data import load_plantvillage
from leaflens.infer import load_checkpoint, predict_pil
from leaflens.paths import project_root
from leaflens.splits import load_manifest


def save_gallery(checkpoint: str | Path, manifest_path: str | Path, limit: int = 8) -> list[Path]:
    root = project_root()
    manifest = load_manifest(manifest_path)
    dataset = load_plantvillage(revision=manifest.get("revision", "v0.1.0"))
    model, meta = load_checkpoint(checkpoint)
    examples = root / "examples"
    images = root / "docs" / "images"
    examples.mkdir(parents=True, exist_ok=True)
    images.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    seen: set[str] = set()
    count = 0
    for item in manifest["test"]:
        label = item["class_label"]
        if label in seen:
            continue
        seen.add(label)
        row = dataset[int(item["row"])]
        image = row["image"].convert("RGB")
        slug = pretty_label(label).lower().replace(" · ", "_").replace(" ", "_")
        slug = "".join(char if char.isalnum() or char == "_" else "" for char in slug)
        leaf_path = examples / f"{count:02d}_{slug}.jpg"
        image.save(leaf_path, quality=85)
        result = predict_pil(model, meta, image)
        overlay_path = images / f"gradcam_{count:02d}_{slug}.jpg"
        result["overlay"].save(overlay_path, quality=85)
        saved.append(overlay_path)
        count += 1
        if count >= limit:
            break
    return saved


def save_single(image: Image.Image, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    image.save(destination)
