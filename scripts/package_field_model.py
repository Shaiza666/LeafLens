"""Copy the chosen field checkpoint to models/ with its fitted temperature and threshold.

    python scripts/package_field_model.py --experiment mixed_finetune_b0
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", required=True)
    parser.add_argument("--output", default="models/leaflens_field.pt")
    args = parser.parse_args()
    metrics = json.loads((ROOT / "results" / "field" / args.experiment / "metrics.json").read_text())
    reliability = json.loads((ROOT / "results" / "reliability.json").read_text())
    fitted = reliability["experiments"][args.experiment]
    blob = torch.load(ROOT / metrics["checkpoint"], map_location="cpu", weights_only=False)
    blob["meta"]["temperature"] = float(fitted["temperature"])
    blob["meta"]["reject_threshold"] = float(fitted["rejection"]["threshold"])
    blob["meta"]["experiment"] = args.experiment
    destination = ROOT / args.output
    torch.save(blob, destination)
    print(json.dumps({"output": str(destination), "temperature": blob["meta"]["temperature"],
                      "reject_threshold": blob["meta"]["reject_threshold"],
                      "bytes": destination.stat().st_size}, indent=2))


if __name__ == "__main__":
    main()
