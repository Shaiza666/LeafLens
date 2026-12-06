from leaflens.splits import Record, leakage_aware_split


def _records() -> list[Record]:
    rows: list[Record] = []
    index = 0
    for label, n_train_leaves, n_test_leaves in (
        ("Apple___healthy", 4, 2),
        ("Tomato___healthy", 1, 1),
    ):
        for leaf in range(n_train_leaves):
            for _frame in range(3):
                rows.append(Record(index, label, f"{label}-train-{leaf}", "train"))
                index += 1
        for leaf in range(n_test_leaves):
            for _frame in range(3):
                rows.append(Record(index, label, f"{label}-test-{leaf}", "test"))
                index += 1
    return rows


def test_split_has_no_leaf_leakage_and_is_stable():
    records = _records()
    first = leakage_aware_split(
        records,
        seed=7,
        train_per_class=4,
        val_per_class=2,
        test_per_class=2,
        max_images_per_leaf=2,
    )
    second = leakage_aware_split(
        records,
        seed=7,
        train_per_class=4,
        val_per_class=2,
        test_per_class=2,
        max_images_per_leaf=2,
    )
    assert first["train"] == second["train"]
    leaves = {}
    for split in ("train", "val", "test"):
        leaves[split] = {row["leaf_id"] for row in first[split]}
    assert leaves["train"].isdisjoint(leaves["val"])
    assert leaves["train"].isdisjoint(leaves["test"])
    assert leaves["val"].isdisjoint(leaves["test"])
    for row in first["test"]:
        assert row["official_split"] == "test"
    for row in first["train"] + first["val"]:
        assert row["official_split"] == "train"
    # One training leaf cannot be copied into both train and val.
    tomato_train_leaves = {
        row["leaf_id"] for row in first["train"] if row["class_label"] == "Tomato___healthy"
    }
    tomato_val_leaves = {
        row["leaf_id"] for row in first["val"] if row["class_label"] == "Tomato___healthy"
    }
    assert tomato_train_leaves
    assert not tomato_val_leaves
    assert first["per_class"]["Apple___healthy"]["test"] == 2
