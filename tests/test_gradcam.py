import torch

from leaflens.gradcam import GradCAM, overlay_heatmap, upsample_heatmap
from tests.conftest import TinyClassifier


def test_heatmap_matches_spatial_size_and_overlays():
    model = TinyClassifier(num_classes=3)
    model.eval()
    batch = torch.rand(1, 3, 16, 16)
    cam = GradCAM(model)
    heat, index = cam.heatmap(batch)
    cam.close()
    assert heat.shape == (16, 16)
    assert 0 <= index < 3
    assert heat.min() >= 0
    assert heat.max() <= 1 + 1e-5
    assert float(heat.std()) > 0
    up = upsample_heatmap(heat, 32, 24)
    assert up.shape == (24, 32)
    from PIL import Image

    overlay = overlay_heatmap(Image.new("RGB", (32, 24), (20, 120, 30)), heat)
    assert overlay.size == (32, 24)
