"""Grad-CAM heatmaps for the last convolutional layer."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from PIL import Image
from torch import nn

from leaflens.model import find_last_conv


class GradCAM:
    def __init__(self, model: nn.Module, target_layer: nn.Module | None = None) -> None:
        self.model = model
        self.target_layer = target_layer or find_last_conv(model)
        self._activations: torch.Tensor | None = None
        self._gradients: torch.Tensor | None = None
        self._handles = [
            self.target_layer.register_forward_hook(self._save_activations),
            self.target_layer.register_full_backward_hook(self._save_gradients),
        ]

    def close(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()

    def _save_activations(self, _module: nn.Module, _inputs: Any, output: torch.Tensor) -> None:
        self._activations = output

    def _save_gradients(self, _module: nn.Module, _grad_input: Any, grad_output: tuple[torch.Tensor, ...]) -> None:
        self._gradients = grad_output[0]

    def heatmap(self, batch: torch.Tensor, class_index: int | None = None) -> tuple[np.ndarray, int]:
        if batch.ndim != 4 or batch.shape[0] != 1:
            raise ValueError("Grad-CAM expects a batch of one image.")
        batch = batch.detach().requires_grad_(True)
        self.model.zero_grad(set_to_none=True)
        logits = self.model(batch)
        if class_index is None:
            class_index = int(logits.argmax(dim=1).item())
        score = logits[0, class_index]
        score.backward()
        if self._activations is None or self._gradients is None:
            raise RuntimeError("Grad-CAM hooks did not fire. The target layer may be unused.")
        weights = self._gradients.mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((weights * self._activations).sum(dim=1))[0]
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)
        return cam.detach().cpu().numpy(), class_index


def upsample_heatmap(heatmap: np.ndarray, width: int, height: int) -> np.ndarray:
    image = Image.fromarray(np.uint8(np.clip(heatmap, 0, 1) * 255))
    image = image.resize((width, height), resample=Image.BILINEAR)
    return np.asarray(image).astype(np.float32) / 255.0


def overlay_heatmap(image: Image.Image, heatmap: np.ndarray, alpha: float = 0.45) -> Image.Image:
    """Blend a red-yellow heatmap onto an RGB photo."""
    rgb = np.asarray(image.convert("RGB")).astype(np.float32) / 255.0
    heat = upsample_heatmap(heatmap, rgb.shape[1], rgb.shape[0])
    color = np.zeros_like(rgb)
    color[..., 0] = np.clip(heat * 2.0, 0, 1)
    color[..., 1] = np.clip(heat * 1.2, 0, 0.85)
    color[..., 2] = np.clip(0.2 * (1.0 - heat), 0, 0.2)
    mask = heat[..., None]
    blended = rgb * (1.0 - alpha * mask) + color * mask
    blended = np.clip(blended, 0, 1)
    return Image.fromarray(np.uint8(blended * 255))
