# Checkpoints

These files are the inference weights from the CPU run recorded in `results/`.

| File | Size | Role |
| --- | --- | --- |
| `efficientnet_b0.pt` | 15.75 MB | Best test macro-F1. The app loads this via `results/comparison.json`. |
| `mobilenetv3_small.pt` | 6.07 MB | Second backbone from the same split. |
| `efficientnet_b0.onnx` | 15.45 MB | ONNX export of the best checkpoint. Logits match PyTorch within 1e-5. |

Each file is a state dict plus a small metadata block (class list, image size, ImageNet mean and standard deviation). Optimizer state is not stored.

`scripts/download_weights.py` prints whatever is in this folder. It does not fetch weights from the network. To train again:

```bash
leaflens train --config configs/efficientnet_b0.yaml
leaflens export --checkpoint models/efficientnet_b0.pt --output models/efficientnet_b0.onnx
```

If this folder has no `.pt` file, the Gradio app and `POST /predict` stay up and say that diagnosis is off.
