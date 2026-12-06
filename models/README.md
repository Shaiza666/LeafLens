# Checkpoints

`leaflens train` writes an inference checkpoint (state dict plus a small metadata
block) to the path in the YAML config, usually `models/mobilenetv3_small.pt` or
`models/efficientnet_b0.pt`. Optimizer state is not stored.

The app loads `results/comparison.json` and uses `best_checkpoint` when that
file exists. Otherwise it looks for `models/leaflens.pt`, then the two names
above.

If this folder only has this note, diagnosis is turned off until you train:

```bash
leaflens train --config configs/mobilenetv3_small.yaml
```

`scripts/download_weights.py` prints the files that are present. It does not
fetch weights from the network.
