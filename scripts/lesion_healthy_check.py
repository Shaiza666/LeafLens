"""Severity on healthy PlantVillage test leaves, where the true lesion area is ~0.

PlantSeg contains only diseased photos, so this checks how much healthy tissue
the lesion network marks. Writes results/lesion/plantvillage_healthy_check.json.

    python scripts/lesion_healthy_check.py --checkpoint models/lesion_unet.pt
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from leaflens.config import load_config
from leaflens.data import build_or_load_manifest, load_plantvillage
from leaflens.lesion import load_segmenter
from leaflens.severity import estimate_severity

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="models/lesion_unet.pt")
    parser.add_argument("--split", default="test")
    parser.add_argument("--output", default="results/lesion/plantvillage_healthy_check.json")
    args = parser.parse_args()
    torch.set_num_threads(4)
    config = load_config(ROOT / "configs" / "field" / "base.yaml")
    dataset = load_plantvillage()
    manifest = build_or_load_manifest(config, dataset)
    items = [i for i in manifest[args.split] if i["class_label"].endswith("healthy")]
    model, _ = load_segmenter(ROOT / args.checkpoint)
    seg, hsv = [], []
    for item in items:
        image = dataset[int(item["row"])]["image"].convert("RGB")
        seg.append(estimate_severity(image, lesion_model=model)["severity_pct"])
        hsv.append(estimate_severity(image)["severity_pct"])
    seg_a, hsv_a = np.asarray(seg), np.asarray(hsv)

    def summary(values: np.ndarray) -> dict:
        return {"mean_pct": float(values.mean()), "median_pct": float(np.median(values)),
                "share_below_5pct": float((values < 5).mean()), "share_above_20pct": float((values > 20).mean())}

    payload = {"split": f"PlantVillage {args.split} subset, healthy classes only", "n_images": len(items),
               "checkpoint": args.checkpoint, "lesion_segmentation": summary(seg_a), "hsv_rule": summary(hsv_a)}
    out = ROOT / args.output
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
