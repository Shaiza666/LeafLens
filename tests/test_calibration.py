import numpy as np

from leaflens.calibration import (
    auroc,
    expected_calibration_error,
    fit_temperature,
    ood_report,
    selective_report,
    softmax,
    threshold_for_coverage,
)


def _synthetic(true_t: float, n: int = 4000, k: int = 5, seed: int = 0):
    rng = np.random.default_rng(seed)
    logits = rng.normal(0, 3, size=(n, k))
    probs = softmax(logits, true_t)
    targets = np.array([rng.choice(k, p=row) for row in probs])
    return logits, targets


def test_temperature_recovers_overconfidence():
    logits, targets = _synthetic(true_t=2.5)
    fitted = fit_temperature(logits, targets)
    assert 2.0 < fitted < 3.1
    before = expected_calibration_error(softmax(logits, 1.0), targets)["ece"]
    after = expected_calibration_error(softmax(logits, fitted), targets)["ece"]
    assert after < before


def test_threshold_and_reports():
    conf = np.linspace(0.01, 1.0, 100)
    cut = threshold_for_coverage(conf, 0.9)
    assert abs((conf >= cut).mean() - 0.9) <= 0.02
    probs = np.array([[0.9, 0.1], [0.4, 0.6], [0.55, 0.45]])
    targets = np.array([0, 0, 0])
    report = selective_report(probs, targets, threshold=0.58)
    assert report["accepted"] == 2
    assert report["wrong_total"] == 1
    assert ood_report(probs, 0.58)["rejected"] == 1
    assert auroc(np.array([0.9, 0.8]), np.array([0.1, 0.2])) == 1.0
