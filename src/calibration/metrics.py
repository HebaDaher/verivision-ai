"""Calibration metrics: ECE, NLL, Brier score and reliability-diagram bins (NumPy)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

_EPS = 1e-12


@dataclass
class ReliabilityBins:
    """Per-bin statistics for a reliability diagram."""

    edges: np.ndarray        # (B + 1,) bin edges in [0, 1]
    confidence: np.ndarray   # (B,) mean confidence per bin (nan if empty)
    accuracy: np.ndarray     # (B,) accuracy per bin (nan if empty)
    counts: np.ndarray       # (B,) number of samples per bin


def reliability_bins(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> ReliabilityBins:
    """Group predictions into equal-width confidence bins.

    Bin b covers (edges[b], edges[b+1]]; the first bin also includes 0.
    """
    probs = np.asarray(probs, dtype=np.float64)
    labels = np.asarray(labels)
    conf = probs.max(axis=1)
    correct = (probs.argmax(axis=1) == labels).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    # np.digitize with right=True puts x == edge into the lower bin.
    idx = np.clip(np.digitize(conf, edges[1:-1], right=True), 0, n_bins - 1)

    counts = np.bincount(idx, minlength=n_bins)
    conf_sum = np.bincount(idx, weights=conf, minlength=n_bins)
    acc_sum = np.bincount(idx, weights=correct, minlength=n_bins)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean_conf = np.where(counts > 0, conf_sum / counts, np.nan)
        mean_acc = np.where(counts > 0, acc_sum / counts, np.nan)
    return ReliabilityBins(edges, mean_conf, mean_acc, counts)


def expected_calibration_error(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> float:
    """ECE = sum_b (|B_b| / N) * |acc(B_b) - conf(B_b)| over non-empty bins.

    Equal-width binning (as in Guo et al., 2017). ECE depends on the number of
    bins and is a biased estimator, so the bin count is always reported.
    """
    bins = reliability_bins(probs, labels, n_bins)
    mask = bins.counts > 0
    weights = bins.counts[mask] / bins.counts.sum()
    return float(np.sum(weights * np.abs(bins.accuracy[mask] - bins.confidence[mask])))


def maximum_calibration_error(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> float:
    """Largest per-bin gap |acc - conf| over non-empty bins."""
    bins = reliability_bins(probs, labels, n_bins)
    mask = bins.counts > 0
    return float(np.max(np.abs(bins.accuracy[mask] - bins.confidence[mask])))


def negative_log_likelihood(probs: np.ndarray, labels: np.ndarray) -> float:
    """Mean of -log p(y_true | x). Lower is better; a proper scoring rule."""
    probs = np.asarray(probs, dtype=np.float64)
    p_true = probs[np.arange(len(labels)), np.asarray(labels)]
    return float(-np.mean(np.log(np.clip(p_true, _EPS, 1.0))))


def brier_score(probs: np.ndarray, labels: np.ndarray) -> float:
    """Multi-class Brier score: mean over samples of sum_k (p_k - y_k)^2. Range [0, 2]."""
    probs = np.asarray(probs, dtype=np.float64)
    onehot = np.zeros_like(probs)
    onehot[np.arange(len(labels)), np.asarray(labels)] = 1.0
    return float(np.mean(np.sum((probs - onehot) ** 2, axis=1)))


def calibration_report(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> dict[str, float]:
    return {
        "ece": expected_calibration_error(probs, labels, n_bins),
        "mce": maximum_calibration_error(probs, labels, n_bins),
        "nll": negative_log_likelihood(probs, labels),
        "brier": brier_score(probs, labels),
        "n_bins": n_bins,
    }
