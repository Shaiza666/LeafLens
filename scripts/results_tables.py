"""Print the Markdown tables used in docs/RESULTS.md from the JSON files in results/."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIELD = ROOT / "results" / "field"
ORDER = [
    "baseline_frozen_mnv3",
    "baseline_frozen_b0",
    "pv_finetune_mnv3",
    "pv_finetune_b0",
    "plantdoc_finetune_b0",
    "mixed_frozen_b0",
    "mixed_finetune_mnv3",
    "mixed_finetune_b0",
]


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def classification_table() -> str:
    lines = [
        "| Run | Backbone | Train data | Trunk | Trainable params | PV test acc | PV test macro-F1 | PlantDoc test acc | PlantDoc test macro-F1 | Epochs | Train time |",
        "| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name in ORDER:
        path = FIELD / name / "metrics.json"
        if not path.is_file():
            continue
        m = _load(path)
        s = m["scores"]
        backbone = "EfficientNet-B0" if "efficientnet" in m["backbone"] else "MobileNetV3-Small"
        data = " + ".join({"plantvillage": "PlantVillage", "plantdoc": "PlantDoc"}[x] for x in m["sources"])
        if name.startswith("baseline"):
            trunk, trainable, epochs, secs = "frozen", "head only", "12", "see README"
        else:
            trunk = "frozen" if m["train_last_blocks"] == 0 else f"last {m['train_last_blocks']} stages trained"
            trainable = f"{m['trainable_parameter_count']:,}"
            epochs = str(m["epochs_ran"])
            secs = f"{m['train_seconds']:.0f} s"
        lines.append(
            f"| `{name}` | {backbone} | {data} | {trunk} | {trainable} | "
            f"{s['pv_test']['accuracy']:.4f} | {s['pv_test']['macro_f1']:.4f} | "
            f"{s['pd_test']['accuracy']:.4f} | {s['pd_test']['macro_f1']:.4f} | {epochs} | {secs} |"
        )
    return "\n".join(lines)


def calibration_table() -> str:
    rel = _load(ROOT / "results" / "reliability.json")
    lines = [
        "| Run | T | ECE PV test before → after | ECE PlantDoc test before → after | ECE both before → after | NLL both before → after |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name in ORDER:
        exp = rel["experiments"].get(name)
        if not exp:
            continue
        c = exp["calibration"]
        lines.append(
            f"| `{name}` | {exp['temperature']:.3f} | "
            f"{c['pv_test']['ece_before']:.4f} → {c['pv_test']['ece_after']:.4f} | "
            f"{c['pd_test']['ece_before']:.4f} → {c['pd_test']['ece_after']:.4f} | "
            f"{c['both_tests']['ece_before']:.4f} → {c['both_tests']['ece_after']:.4f} | "
            f"{c['both_tests']['nll_before']:.4f} → {c['both_tests']['nll_after']:.4f} |"
        )
    return "\n".join(lines)


def rejection_table() -> str:
    rel = _load(ROOT / "results" / "reliability.json")
    lines = [
        "| Run | Threshold | Set | Images | Accepted | Accuracy (all) | Accuracy (accepted) | Rejected | AUROC |",
        "| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name in (rel["deploy"], "baseline_frozen_b0"):
        exp = rel["experiments"][name]
        rej = exp["rejection"]
        for set_name, r in rej["in_distribution"].items():
            acc_acc = "n/a" if r["accuracy_accepted"] is None else f"{r['accuracy_accepted']:.4f}"
            lines.append(
                f"| `{name}` | {rej['threshold']:.4f} | {set_name} | {r['n']} | {r['coverage']:.1%} | "
                f"{r['accuracy_all']:.4f} | {acc_acc} | {r['n'] - r['accepted']} | |"
            )
        for set_name, r in rej.get("out_of_distribution", {}).items():
            lines.append(
                f"| `{name}` | {rej['threshold']:.4f} | {set_name} (OOD) | {r['n']} | "
                f"{1 - r['rejection_rate']:.1%} | | | {r['rejected']} ({r['rejection_rate']:.1%}) | "
                f"{r['auroc_vs_both_tests']:.4f} |"
            )
    return "\n".join(lines)


def lesion_table() -> str:
    seg = _load(ROOT / "results" / "lesion" / "metrics.json")["test_fp16_weights"]
    v1 = _load(ROOT / "results" / "lesion" / "metrics_v1_plantseg_only.json")["test"]
    hsv = _load(ROOT / "results" / "lesion" / "hsv_baseline.json")["test"]
    lines = [
        "| Method | Test images | Dice (pixel-pooled) | IoU (pixel-pooled) | Mean Dice per image | Mean IoU per image | Precision | Recall |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    rows = (("HSV colour rule (old)", hsv), ("U-Net v1, PlantSeg only (not shipped)", v1),
            ("U-Net v2, + healthy negatives (shipped, fp16)", seg))
    for label, r in rows:
        lines.append(
            f"| {label} | {r['n_images']} | {r['dice_micro']:.4f} | {r['iou_micro']:.4f} | "
            f"{r['dice_mean_per_image']:.4f} | {r['iou_mean_per_image']:.4f} | "
            f"{r['precision_micro']:.4f} | {r['recall_micro']:.4f} |"
        )
    return "\n".join(lines)


def healthy_table() -> str:
    v1 = _load(ROOT / "results" / "lesion" / "plantvillage_healthy_check_v1.json")
    v2 = _load(ROOT / "results" / "lesion" / "plantvillage_healthy_check.json")
    lines = [
        "| Method | Healthy test leaves | Mean severity | Median | Share < 5% | Share > 20% |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for label, r in (("HSV colour rule (old)", v2["hsv_rule"]), ("U-Net v1 (not shipped)", v1["lesion_segmentation"]),
                     ("U-Net v2 (shipped)", v2["lesion_segmentation"])):
        lines.append(f"| {label} | {v2['n_images']} | {r['mean_pct']:.2f}% | {r['median_pct']:.2f}% | "
                     f"{r['share_below_5pct']:.1%} | {r['share_above_20pct']:.1%} |")
    return "\n".join(lines)


if __name__ == "__main__":
    for title, fn in (
        ("Classification", classification_table),
        ("Calibration", calibration_table),
        ("Rejection", rejection_table),
        ("Lesion segmentation", lesion_table),
        ("Healthy leaves", healthy_table),
    ):
        print(f"## {title}\n")
        try:
            print(fn())
        except FileNotFoundError as exc:
            print(f"(missing: {exc.filename})")
        print()
