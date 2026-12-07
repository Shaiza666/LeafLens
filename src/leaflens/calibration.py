"""Temperature scaling, calibration error, and confidence thresholds.

All functions take raw logits and integer targets as NumPy arrays so they can
run on logits saved next to each experiment (``logits.npz``).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn.functional as F


def softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    scaled = logits / float(temperature)
    scaled = scaled - scaled.max(axis=1, keepdims=True)
    exp = np.exp(scaled)
    return exp / exp.sum(axis=1, keepdims=True)


def fit_temperature(logits: np.ndarray, targets: np.ndarray, max_iter: int = 200) -> float:
    """Single scalar T > 0 that minimises validation negative log-likelihood."""
    x = torch.as_tensor(logits, dtype=torch.float64)
    y = torch.as_tensor(targets, dtype=torch.long)
    log_t = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.LBFGS([log_t], lr=0.1, max_iter=max_iter, line_search_fn="strong_wolfe")

    def closure():
        optimizer.zero_grad()
        loss = F.cross_entropy(x / log_t.exp(), y)
        loss.backward()
        return loss

    optimizer.step(closure)
    return float(log_t.exp().item())


def nll(logits: np.ndarray, targets: np.ndarray, temperature: float = 1.0) -> float:
    probs = softmax(logits, temperature)
    picked = probs[np.arange(len(targets)), targets]
    return float(-np.log(np.clip(picked, 1e-12, None)).mean())


def expected_calibration_error(
    probs: np.ndarray, targets: np.ndarray, n_bins: int = 15
) -> dict[str, Any]:
    """Top-label ECE with equal-width confidence bins."""
    confidence = probs.max(axis=1)
    correct = (probs.argmax(axis=1) == targets).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bins = []
    for low, high in zip(edges[:-1], edges[1:], strict=True):
        mask = (confidence > low) & (confidence <= high)
        count = int(mask.sum())
        if count == 0:
            bins.append({"low": float(low), "high": float(high), "count": 0})
            continue
        acc = float(correct[mask].mean())
        conf = float(confidence[mask].mean())
        ece += abs(acc - conf) * count / len(targets)
        bins.append({"low": float(low), "high": float(high), "count": count, "accuracy": acc, "confidence": conf})
    return {"ece": float(ece), "n_bins": n_bins, "bins": bins}


def threshold_for_coverage(confidence: np.ndarray, coverage: float) -> float:
    """Confidence cut that keeps ``coverage`` of the given in-distribution scores."""
    return float(np.quantile(confidence, 1.0 - coverage))


def selective_report(probs: np.ndarray, targets: np.ndarray, threshold: float) -> dict[str, Any]:
    confidence = probs.max(axis=1)
    keep = confidence >= threshold
    correct = probs.argmax(axis=1) == targets
    kept = int(keep.sum())
    return {
        "n": int(len(targets)),
        "accepted": kept,
        "coverage": float(kept / max(len(targets), 1)),
        "accuracy_all": float(correct.mean()) if len(targets) else None,
        "accuracy_accepted": float(correct[keep].mean()) if kept else None,
        "wrong_and_rejected": int((~correct & ~keep).sum()),
        "wrong_total": int((~correct).sum()),
    }


def ood_report(probs: np.ndarray, threshold: float) -> dict[str, Any]:
    confidence = probs.max(axis=1)
    rejected = int((confidence < threshold).sum())
    return {
        "n": int(len(confidence)),
        "rejected": rejected,
        "rejection_rate": float(rejected / max(len(confidence), 1)),
        "median_confidence": float(np.median(confidence)) if len(confidence) else None,
    }


def auroc(in_scores: np.ndarray, out_scores: np.ndarray) -> float:
    """Probability that an in-distribution score is above an OOD score."""
    from sklearn.metrics import roc_auc_score

    labels = np.concatenate([np.ones(len(in_scores)), np.zeros(len(out_scores))])
    scores = np.concatenate([in_scores, out_scores])
    return float(roc_auc_score(labels, scores))
