"""Classification metrics and paired bootstrap confidence intervals (NumPy)."""

from __future__ import annotations

from typing import Callable

import numpy as np
from sklearn.metrics import confusion_matrix, f1_score


def accuracy(preds: np.ndarray, labels: np.ndarray) -> float:
    return float(np.mean(np.asarray(preds) == np.asarray(labels)))


def macro_f1(preds: np.ndarray, labels: np.ndarray, num_classes: int = 10) -> float:
    return float(f1_score(labels, preds, labels=list(range(num_classes)), average="macro", zero_division=0))


def confusion(preds: np.ndarray, labels: np.ndarray, num_classes: int = 10) -> np.ndarray:
    return confusion_matrix(labels, preds, labels=list(range(num_classes)))


def classification_report(probs: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    preds = np.asarray(probs).argmax(axis=1)
    k = np.asarray(probs).shape[1]
    return {"accuracy": accuracy(preds, labels), "macro_f1": macro_f1(preds, labels, k)}


def bootstrap_ci(
    metric: Callable[[np.ndarray], float],
    n: int,
    n_resamples: int = 1000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Percentile bootstrap CI for ``metric(indices)`` over ``n`` test examples.

    For a *paired* comparison, ``metric`` should compute the difference between
    two systems on the same resampled indices, e.g.
    ``lambda idx: ece(p_a[idx], y[idx]) - ece(p_b[idx], y[idx])``.

    Returns:
        (point_estimate, lower, upper)
    """
    rng = np.random.default_rng(seed)
    point = metric(np.arange(n))
    stats = np.empty(n_resamples)
    for i in range(n_resamples):
        stats[i] = metric(rng.integers(0, n, size=n))
    lo, hi = np.quantile(stats, [alpha / 2, 1 - alpha / 2])
    return float(point), float(lo), float(hi)


def mean_std(values: list[float]) -> dict[str, float]:
    """Mean and sample standard deviation (ddof=1) across seeds."""
    arr = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(arr.mean()),
        "std": float(arr.std(ddof=1)) if len(arr) > 1 else float("nan"),
        "n": int(len(arr)),
    }
