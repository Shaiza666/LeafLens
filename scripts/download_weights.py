"""Tell the reader where the deployable checkpoint lives.

LeafLens commits a checkpoint only when the file is small enough to keep in
git. This script does not invent a download URL. If the file is missing,
train it locally.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CANDIDATES = [
    ROOT / "models" / "leaflens_field.pt",
    ROOT / "models" / "leaflens.pt",
    ROOT / "models" / "mobilenetv3_small.pt",
    ROOT / "models" / "efficientnet_b0.pt",
]


def main() -> int:
    found = [path for path in CANDIDATES if path.is_file()]
    if not found:
        print("No checkpoint is in models/.")
        print("Train one with:")
        print("  leaflens train --config configs/mobilenetv3_small.yaml")
        print("The app starts without weights and explains that diagnosis is off.")
        return 1
    for path in found:
        size_mb = path.stat().st_size / (1024 * 1024)
        print(f"{path.relative_to(ROOT)}  {size_mb:.1f} MB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
