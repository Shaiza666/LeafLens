"""Look for near-duplicate photos between PlantDoc train and test (64-bit difference hash).

Writes results/field/plantdoc_overlap.json. A Hamming distance of 0-4 bits on
a 9x8 grayscale difference hash usually means the same photo, resized or
re-encoded.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

from leaflens.fielddata import load_plantdoc_index, split_plantdoc

ROOT = Path(__file__).resolve().parents[1]


def dhash(path: str) -> int:
    with Image.open(path) as image:
        small = np.asarray(image.convert("L").resize((9, 8), Image.BILINEAR), dtype=np.int16)
    bits = (small[:, 1:] > small[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def main() -> None:
    parts = split_plantdoc(load_plantdoc_index())
    train = parts["train"] + parts["val"]
    train_hashes = np.array([dhash(r["path"]) for r in train], dtype=np.uint64)
    matches = []
    for row in parts["test"]:
        h = np.uint64(dhash(row["path"]))
        dist = np.array([bin(int(x)).count("1") for x in (train_hashes ^ h)])
        best = int(dist.argmin())
        if dist[best] <= 4:
            matches.append({"test_id": row["id"], "train_id": train[best]["id"], "bits": int(dist[best]),
                            "same_label": train[best]["class_label"] == row["class_label"]})
    payload = {"n_test": len(parts["test"]), "n_train_and_val": len(train), "max_bits": 4,
               "n_test_with_near_duplicate": len(matches), "matches": matches}
    out = ROOT / "results" / "field" / "plantdoc_overlap.json"
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in payload.items() if k != "matches"}))


if __name__ == "__main__":
    main()
