import numpy as np
import torch
from PIL import Image

from leaflens.lesion import LesionUNet, SegCounter, dice_bce_loss
from leaflens.severity import estimate_severity, hsv_masks


def test_unet_output_matches_input_size():
    model = LesionUNet("mobilenetv3_small_100", pretrained=False)
    out = model(torch.randn(2, 3, 64, 64))
    assert out.shape == (2, 1, 64, 64)
    loss = dice_bce_loss(out, torch.zeros_like(out))
    assert torch.isfinite(loss)


def test_seg_counter_dice_and_iou():
    counter = SegCounter()
    pred = np.zeros((1, 4, 4), dtype=bool)
    truth = np.zeros((1, 4, 4), dtype=bool)
    pred[0, :2] = True  # 8 pixels
    truth[0, :1] = True  # 4 pixels, all inside pred
    counter.update(pred, truth)
    summary = counter.summary()
    assert abs(summary["dice_micro"] - 2 * 4 / (8 + 4)) < 1e-9
    assert abs(summary["iou_micro"] - 4 / 8) < 1e-9


class _HalfLesion(torch.nn.Module):
    """Marks the left half of any input as lesion."""

    def forward(self, batch):
        out = torch.full((batch.shape[0], 1, batch.shape[2], batch.shape[3]), -10.0)
        out[..., : batch.shape[3] // 2] = 10.0
        return out


def test_segmentation_severity_is_lesion_over_leaf():
    image = Image.new("RGB", (64, 64), (30, 140, 40))
    stats = estimate_severity(image, lesion_model=_HalfLesion())
    assert stats["method"] == "lesion-segmentation"
    assert abs(stats["severity_pct"] - 50.0) < 1.0
    assert stats["lesion_mask"].shape == (256, 256)


def test_hsv_masks_flag_brown_pixels():
    image = Image.new("RGB", (20, 20), (30, 140, 40))
    for x in range(10):
        for y in range(20):
            image.putpixel((x, y), (120, 60, 25))
    leaf, affected = hsv_masks(image, max_side=None)
    assert leaf.all()
    assert affected[:, :10].all() and not affected[:, 10:].any()
