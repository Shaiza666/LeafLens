import torch
from torch.utils.data import DataLoader, TensorDataset

from leaflens.engine import evaluate_loader, fit
from tests.conftest import TinyClassifier


def test_fit_writes_history_on_synthetic_batches(tmp_path):
    torch.manual_seed(0)
    images = torch.rand(8, 3, 16, 16)
    labels = torch.randint(0, 3, (8,))
    loader = DataLoader(TensorDataset(images, labels), batch_size=4)
    model = TinyClassifier(num_classes=3)
    history = fit(
        model,
        loader,
        loader,
        epochs=1,
        lr=1e-2,
        weight_decay=0.0,
        patience=2,
        device=torch.device("cpu"),
        use_amp=False,
        out_dir=tmp_path,
        class_names=["a", "b", "c"],
    )
    assert history["epochs_ran"] == 1
    assert (tmp_path / "history.json").is_file()
    assert (tmp_path / "training_curves.png").is_file()
    metrics = evaluate_loader(model, loader, torch.device("cpu"), ["a", "b", "c"])
    assert metrics["support"] == 8
    assert 0.0 <= metrics["accuracy"] <= 1.0
    assert 0.0 <= metrics["macro_f1"] <= 1.0
