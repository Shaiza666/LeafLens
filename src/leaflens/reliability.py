"""Calibration and rejection thresholds, measured on held-out data.

1. A temperature T is fitted on the validation logits (PlantVillage val plus
   the PlantDoc validation slice) and applied unchanged to the test logits.
2. Expected calibration error (15 bins) is reported before and after.
3. The rejection threshold on the temperature-scaled top probability is the
   value that keeps 95% of validation images. It is then scored on:
   the two in-distribution test sets, Imagenette validation photos (no
   plants, far out-of-distribution), and PlantSeg test photos of crops that
   LeafLens does not cover (near out-of-distribution).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from leaflens.calibration import (
    auroc,
    expected_calibration_error,
    fit_temperature,
    nll,
    ood_report,
    selective_report,
    softmax,
    threshold_for_coverage,
)
from leaflens.paths import project_root
from leaflens.prepare import data_root

# PlantSeg host plants with no PlantVillage class. Grapevine, zucchini, and
# citrus are left out because grape, squash, and orange are covered.
UNCOVERED_PLANTS = {
    "Banana", "Basil", "Bean", "Broccoli", "Cabbage", "Carrot", "Cauliflower", "Celery",
    "Coffee", "Cucumber", "Eggplant", "Garlic", "Ginger", "Lettuce", "Maple", "Plum",
    "Rice", "Tobacco", "Wheat",
}
COVERAGE = 0.95


def ood_items() -> dict[str, list[dict[str, Any]]]:
    root = data_root()
    imagenette = sorted((root / "imagenette2-160" / "val").glob("*/*.JPEG"))
    seg_index = json.loads((root / "plantseg_256" / "index.json").read_text(encoding="utf-8"))
    near = [
        {"path": str(root / "plantseg_256" / f"{int(r['id']):05d}.jpg"), "target": None, "plant": r["plant"]}
        for r in seg_index
        if r["split"] == "test" and r["plant"] in UNCOVERED_PLANTS
    ]
    return {
        "imagenette_val": [{"path": str(p), "target": None} for p in imagenette],
        "plantseg_uncovered_crops": near,
    }


def ood_logits(checkpoint: str | Path, out_path: Path) -> dict[str, np.ndarray]:
    import torch

    from leaflens.data import build_transforms
    from leaflens.field_train import collect_logits
    from leaflens.fielddata import FileDataset
    from leaflens.infer import load_checkpoint

    torch.set_num_threads(6)
    model, meta = load_checkpoint(checkpoint)
    transform = build_transforms(int(meta["image_size"]), train=False)
    arrays = {}
    for name, items in ood_items().items():
        logits, _ = collect_logits(model, FileDataset(items, transform))
        arrays[name] = logits
    np.savez_compressed(out_path, **arrays)
    return arrays


def fixed_rule(experiment_dir: Path, ood: dict[str, np.ndarray] | None, threshold: float = 0.40) -> dict[str, Any]:
    """The pre-calibration app rule: raw softmax (T = 1) and a hand-set 0.40 cut."""
    blob = np.load(experiment_dir / "logits.npz")
    out: dict[str, Any] = {"rule": "raw softmax top probability < 0.40", "threshold": threshold,
                           "in_distribution": {}, "out_of_distribution": {}}
    for name in ("pv_test", "pd_test"):
        out["in_distribution"][name] = selective_report(
            softmax(blob[f"{name}_logits"]), blob[f"{name}_targets"], threshold
        )
    for name, logits in (ood or {}).items():
        out["out_of_distribution"][name] = ood_report(softmax(logits), threshold)
    return out


def reliability_for(experiment_dir: Path, ood: dict[str, np.ndarray] | None) -> dict[str, Any]:
    blob = np.load(experiment_dir / "logits.npz")
    val_logits = np.concatenate([blob["pv_val_logits"], blob["pd_val_logits"]])
    val_targets = np.concatenate([blob["pv_val_targets"], blob["pd_val_targets"]])
    temperature = fit_temperature(val_logits, val_targets)
    tests = {
        "pv_test": (blob["pv_test_logits"], blob["pv_test_targets"]),
        "pd_test": (blob["pd_test_logits"], blob["pd_test_targets"]),
    }
    tests["both_tests"] = (
        np.concatenate([tests["pv_test"][0], tests["pd_test"][0]]),
        np.concatenate([tests["pv_test"][1], tests["pd_test"][1]]),
    )
    calibration: dict[str, Any] = {}
    for name, (logits, targets) in tests.items():
        before = expected_calibration_error(softmax(logits, 1.0), targets)
        after = expected_calibration_error(softmax(logits, temperature), targets)
        calibration[name] = {
            "n": int(len(targets)),
            "ece_before": before["ece"],
            "ece_after": after["ece"],
            "nll_before": nll(logits, targets, 1.0),
            "nll_after": nll(logits, targets, temperature),
            "bins_after": after["bins"],
            "bins_before": before["bins"],
        }
    val_conf = softmax(val_logits, temperature).max(axis=1)
    threshold = threshold_for_coverage(val_conf, COVERAGE)
    rejection: dict[str, Any] = {
        "rule": f"reject when temperature-scaled top probability < threshold (keeps {COVERAGE:.0%} of validation)",
        "threshold": threshold,
        "in_distribution": {
            name: selective_report(softmax(logits, temperature), targets, threshold)
            for name, (logits, targets) in tests.items()
        },
    }
    if ood is not None:
        id_conf = softmax(tests["both_tests"][0], temperature).max(axis=1)
        rejection["out_of_distribution"] = {}
        for name, logits in ood.items():
            probs = softmax(logits, temperature)
            report = ood_report(probs, threshold)
            report["auroc_vs_both_tests"] = auroc(id_conf, probs.max(axis=1))
            rejection["out_of_distribution"][name] = report
    return {"temperature": temperature, "calibration": calibration, "rejection": rejection}


def reliability_diagram(bins_before: list[dict], bins_after: list[dict], title: str, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), sharey=True)
    for axis, bins, label in ((axes[0], bins_before, "Before (T = 1)"), (axes[1], bins_after, "After temperature scaling")):
        centers = [(b["low"] + b["high"]) / 2 for b in bins if b["count"]]
        accs = [b["accuracy"] for b in bins if b["count"]]
        axis.bar(centers, accs, width=1 / len(bins), edgecolor="#14532d", color="#86efac", label="accuracy")
        axis.plot([0, 1], [0, 1], "--", color="#b45309", label="perfect calibration")
        axis.set_xlim(0, 1)
        axis.set_ylim(0, 1)
        axis.set_xlabel("Confidence")
        axis.set_title(label)
        axis.legend(loc="upper left")
    axes[0].set_ylabel("Accuracy")
    fig.suptitle(title)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def run_reliability(deploy: str, baseline: str = "baseline_frozen_b0") -> dict[str, Any]:
    root = project_root() / "results" / "field"
    payload: dict[str, Any] = {"coverage_target": COVERAGE, "experiments": {}}
    for directory in sorted(p for p in root.iterdir() if (p / "logits.npz").is_file()):
        ood = None
        if directory.name in (deploy, baseline):
            metrics = json.loads((directory / "metrics.json").read_text(encoding="utf-8"))
            ckpt = metrics["checkpoint"]
            ood_path = directory / "ood_logits.npz"
            ood = dict(np.load(ood_path)) if ood_path.is_file() else ood_logits(project_root() / ckpt, ood_path)
        result = reliability_for(directory, ood)
        if directory.name == baseline:
            result["old_app_rule"] = fixed_rule(directory, ood)
        payload["experiments"][directory.name] = result
        if directory.name in (deploy, baseline):
            cal = result["calibration"]["both_tests"]
            reliability_diagram(cal["bins_before"], cal["bins_after"],
                                f"{directory.name}: PlantVillage + PlantDoc test",
                                directory / "reliability.png")
    payload["deploy"] = deploy
    payload["ood_sets"] = {
        "imagenette_val": "Imagenette 160 px validation split (Jeremy Howard), 10 ImageNet classes, no plants.",
        "plantseg_uncovered_crops": "PlantSeg test photos of crops with no PlantVillage class: "
        + ", ".join(sorted(UNCOVERED_PLANTS)) + ". Images are the 256x256 resized copies.",
    }
    slim = json.loads(json.dumps(payload))
    for exp in slim["experiments"].values():
        for cal in exp["calibration"].values():
            cal.pop("bins_before", None)
            cal.pop("bins_after", None)
    (project_root() / "results" / "reliability.json").write_text(json.dumps(slim, indent=2), encoding="utf-8")
    return slim
