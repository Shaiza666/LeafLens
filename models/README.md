# Checkpoints

These files are the inference weights from the CPU run recorded in `results/`.

| File | Size | Role |
| --- | --- | --- |
| `efficientnet_b0.pt` | 15.75 MB | Head-only lab checkpoint. Fallback if `leaflens_field.pt` is missing. |
| `mobilenetv3_small.pt` | 6.07 MB | Second backbone from the same split. |
| `leaflens_field.pt` | 15.75 MB | Field model the app loads first: EfficientNet-B0, last two stages fine-tuned on PlantVillage + PlantDoc. Its metadata holds the fitted temperature (1.486) and rejection threshold (0.3486). |
| `lesion_unet.pt` | 8.9 MB | Lesion U-Net (float16 weights) trained on PlantSeg plus healthy negatives. Severity = lesion area / leaf area. |
| `efficientnet_b0.onnx` | 15.45 MB | ONNX export of the best checkpoint. Logits match PyTorch within 1e-5. |

Each file is a state dict plus a small metadata block (class list, image size, ImageNet mean and standard deviation). Optimizer state is not stored.

`scripts/download_weights.py` prints whatever is in this folder. It does not fetch weights from the network. To train again:

```bash
leaflens train --config configs/efficientnet_b0.yaml
leaflens export --checkpoint models/efficientnet_b0.pt --output models/efficientnet_b0.onnx
```

If this folder has no `.pt` file, the Gradio app and `POST /predict` stay up and say that diagnosis is off.
