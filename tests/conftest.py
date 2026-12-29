"""Shared tiny network for tests that must not download data or weights."""

from __future__ import annotations

import torch
from torch import nn


class TinyClassifier(nn.Module):
    def __init__(self, num_classes: int = 4) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 4, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(4, 8, kernel_size=3, padding=1),
            nn.ReLU(),
        )
        self.head = nn.Linear(8, num_classes)

    def forward(self, batch: torch.Tensor) -> torch.Tensor:
        hidden = self.features(batch)
        pooled = hidden.mean(dim=(2, 3))
        return self.head(pooled)
