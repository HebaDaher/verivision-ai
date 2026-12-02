"""Selective prediction: accept confident predictions, abstain on the rest.

Given a confidence score c(x) (higher = more confident) and a threshold tau,
the system *accepts* the prediction when c(x) >= tau and otherwise *abstains*
and recommends human review.

* coverage       = fraction of inputs accepted
* selective risk = error rate among accepted inputs
* AURC           = area under the risk-coverage curve (lower is better)

Thresholds must be chosen on validation or calibration data and then applied
unchanged to the test set.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class SelectiveResult:
    threshold: float
    coverage: float
    selective_risk: float
    selective_accuracy: float
    abstention_rate: float
    n_accepted: int


def decide(confidence: np.ndarray, threshold: float) -> np.ndarray:
    """Boolean array: True = accept, False = abstain."""
    return np.asarray(confidence) >= threshold


def evaluate_threshold(confidence: np.ndarray, correct: np.ndarray, threshold: float) -> SelectiveResult:
    accept = decide(confidence, threshold)
    correct = np.asarray(correct, dtype=bool)
    n_acc = int(accept.sum())
    coverage = n_acc / len(accept)
    if n_acc == 0:
        risk, acc = float("nan"), float("nan")
    else:
        acc = float(correct[accept].mean())
        risk = 1.0 - acc
    return SelectiveResult(threshold, coverage, risk, acc, 1.0 - coverage, n_acc)


def risk_coverage_curve(confidence: np.ndarray, correct: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Risk at every coverage level k/N, k = 1..N, accepting the k most confident.

    Ties in confidence are broken by a stable sort, which is a documented
    convention rather than a property of the model.
    """
    confidence = np.asarray(confidence, dtype=np.float64)
    errors = 1.0 - np.asarray(correct, dtype=np.float64)
    order = np.argsort(-confidence, kind="stable")
    cum_errors = np.cumsum(errors[order])
    k = np.arange(1, len(confidence) + 1)
    return k / len(confidence), cum_errors / k


def aurc(confidence: np.ndarray, correct: np.ndarray) -> float:
    """Area under the risk-coverage curve (mean selective risk over all coverages)."""
    _, risk = risk_coverage_curve(confidence, correct)
    return float(risk.mean())


def threshold_for_target_risk(confidence: np.ndarray, correct: np.ndarray, target_risk: float) -> float:
    """Lowest threshold whose selective risk on *this* (validation) data is <= target.

    Choosing the lowest such threshold maximises coverage. Returns +inf (abstain
    on everything) if no threshold achieves the target. The guarantee holds only
    on the data used to choose it; test-set risk can differ.
    """
    confidence = np.asarray(confidence, dtype=np.float64)
    order = np.argsort(-confidence, kind="stable")
    sorted_conf = confidence[order]
    _, risk = risk_coverage_curve(confidence, correct)
    best = np.inf
    # Only cut between distinct confidence values so the threshold is realisable.
    distinct_end = np.r_[sorted_conf[1:] != sorted_conf[:-1], True]
    ok = (risk <= target_risk) & distinct_end
    if ok.any():
        best = float(sorted_conf[np.flatnonzero(ok)[-1]])
    return best


def threshold_for_target_coverage(confidence: np.ndarray, target_coverage: float) -> float:
    """Threshold that accepts approximately ``target_coverage`` of this data."""
    if not 0 < target_coverage <= 1:
        raise ValueError("target_coverage must be in (0, 1]")
    return float(np.quantile(np.asarray(confidence, dtype=np.float64), 1.0 - target_coverage))
