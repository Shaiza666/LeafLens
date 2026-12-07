from leaflens.config import load_config
from leaflens.fielddata import split_plantdoc
from leaflens.model import build_model, count_parameters, freeze_for_transfer


def test_plantdoc_split_keeps_test_and_stratifies():
    rows = []
    for index in range(40):
        rows.append({"id": index, "class_label": "Apple leaf", "split": "train", "target": 3})
    for index in range(40, 60):
        rows.append({"id": index, "class_label": "Corn rust leaf", "split": "train", "target": 8})
    rows.append({"id": 99, "class_label": "Apple leaf", "split": "test", "target": 3})
    rows.append({"id": 100, "class_label": "Unknown", "split": "train", "target": None})
    parts = split_plantdoc(rows, seed=42, val_fraction=0.25)
    assert [row["id"] for row in parts["test"]] == [99]
    assert len(parts["val"]) == 10 + 5
    assert len(parts["train"]) == 30 + 15
    ids = {row["id"] for row in parts["train"]} & {row["id"] for row in parts["val"]}
    assert not ids
    again = split_plantdoc(rows, seed=42, val_fraction=0.25)
    assert [r["id"] for r in again["val"]] == [r["id"] for r in parts["val"]]


def test_train_last_blocks_unfreezes_only_the_tail():
    model = build_model("efficientnet_b0", 38, pretrained=False)
    freeze_for_transfer(model, freeze_backbone=True, freeze_bn=True, train_last_blocks=0)
    _, head_only = count_parameters(model)
    freeze_for_transfer(model, freeze_backbone=True, freeze_bn=True, train_last_blocks=2)
    _, tail = count_parameters(model)
    assert tail > head_only
    assert not any(p.requires_grad for p in model.blocks[0].parameters())
    assert not any(p.requires_grad for p in model.bn2.parameters())


def test_field_configs_inherit_the_base():
    config = load_config("configs/field/mixed_finetune_b0.yaml")
    assert config["data"]["test_per_class"] == 16
    assert config["data"]["sources"] == ["plantvillage", "plantdoc"]
    assert config["train"]["train_last_blocks"] == 2
