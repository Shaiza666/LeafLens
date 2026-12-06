"""timm backbones used as PlantVillage classifiers."""

from __future__ import annotations

from torch import nn


def build_model(
    backbone: str,
    num_classes: int,
    *,
    pretrained: bool = False,
    dropout: float = 0.2,
) -> nn.Module:
    import timm

    try:
        model = timm.create_model(
            backbone,
            pretrained=pretrained,
            num_classes=num_classes,
            drop_rate=dropout,
        )
    except TypeError:
        model = timm.create_model(
            backbone,
            pretrained=pretrained,
            num_classes=num_classes,
        )
    return model


def freeze_for_transfer(model: nn.Module, *, freeze_backbone: bool, freeze_bn: bool) -> None:
    """Optionally train only the classification head and keep BatchNorm fixed.

    Small CPU subsets update BatchNorm running stats too aggressively, so
    ``freeze_bn`` keeps those layers in eval mode even while the head trains.
    """
    classifier = model.get_classifier() if hasattr(model, "get_classifier") else None
    head_params = set()
    if classifier is not None:
        head_params = {id(param) for param in classifier.parameters()}
    for param in model.parameters():
        if freeze_backbone and id(param) not in head_params:
            param.requires_grad = False
        else:
            param.requires_grad = True
    if freeze_bn:
        for module in model.modules():
            if isinstance(module, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d, nn.SyncBatchNorm)):
                module.eval()
                for param in module.parameters():
                    param.requires_grad = False


def count_parameters(model: nn.Module) -> tuple[int, int]:
    total = sum(param.numel() for param in model.parameters())
    trainable = sum(param.numel() for param in model.parameters() if param.requires_grad)
    return total, trainable


def find_last_conv(model: nn.Module) -> nn.Conv2d:
    last: nn.Conv2d | None = None
    for module in model.modules():
        if isinstance(module, nn.Conv2d):
            last = module
    if last is None:
        raise ValueError("The model has no Conv2d layer for Grad-CAM.")
    return last
