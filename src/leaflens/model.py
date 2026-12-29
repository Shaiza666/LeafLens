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


def freeze_for_transfer(
    model: nn.Module,
    *,
    freeze_backbone: bool,
    freeze_bn: bool,
    train_last_blocks: int = 0,
) -> None:
    """Optionally train only the classification head and keep BatchNorm fixed.

    Small CPU subsets update BatchNorm running stats too aggressively, so
    ``freeze_bn`` keeps those layers in eval mode even while the head trains.
    ``train_last_blocks`` unfreezes the last N stages of a timm EfficientNet or
    MobileNetV3 trunk, plus the final 1×1 convolution, on top of the head.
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
    if freeze_backbone and train_last_blocks > 0:
        for module in trunk_tail(model, train_last_blocks):
            for param in module.parameters():
                param.requires_grad = True
    if freeze_bn:
        for module in model.modules():
            if isinstance(module, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d, nn.SyncBatchNorm)):
                module.eval()
                for param in module.parameters():
                    param.requires_grad = False


def trunk_tail(model: nn.Module, n_blocks: int) -> list[nn.Module]:
    """Last ``n_blocks`` stages of the trunk and the layers between them and the head."""
    blocks = getattr(model, "blocks", None)
    if blocks is None or n_blocks <= 0:
        return []
    modules: list[nn.Module] = list(blocks)[-n_blocks:]
    for name in ("conv_head", "bn2"):
        layer = getattr(model, name, None)
        if isinstance(layer, nn.Module):
            modules.append(layer)
    return modules


def backbone_and_head_params(model: nn.Module) -> tuple[list[nn.Parameter], list[nn.Parameter]]:
    """Trainable parameters split into trunk and classifier groups."""
    classifier = model.get_classifier() if hasattr(model, "get_classifier") else None
    head_ids = {id(param) for param in classifier.parameters()} if classifier is not None else set()
    trunk: list[nn.Parameter] = []
    head: list[nn.Parameter] = []
    for param in model.parameters():
        if not param.requires_grad:
            continue
        (head if id(param) in head_ids else trunk).append(param)
    return trunk, head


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
