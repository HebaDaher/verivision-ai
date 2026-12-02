"""Out-of-distribution detection metrics.

Positive-class convention (stated explicitly because results flip with it):
**OOD = positive (label 1), in-distribution = negative (label 0).** Every score
passed in must therefore be an *uncertainty* score, i.e. higher = more likely
OOD. For confidence scores such as MSP, pass ``-msp``.

* AUROC        - probability a random OOD image scores higher than a random ID image
* AUPR-Out     - average precision with OOD as the positive class
* FPR@95%TPR   - fraction of ID images wrongly flagged when 95% of OOD images are caught
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve


def _stack(id_scores: np.ndarray, ood_scores: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    y = np.r_[np.zeros(len(id_scores)), np.ones(len(ood_scores))]
    s = np.r_[np.asarray(id_scores, dtype=np.float64), np.asarray(ood_scores, dtype=np.float64)]
    return y, s


def fpr_at_tpr(id_scores: np.ndarray, ood_scores: np.ndarray, tpr_level: float = 0.95) -> float:
    y, s = _stack(id_scores, ood_scores)
    fpr, tpr, _ = roc_curve(y, s)
    return float(fpr[np.searchsorted(tpr, tpr_level, side="left")])


def ood_report(id_scores: np.ndarray, ood_scores: np.ndarray) -> dict[str, float]:
    y, s = _stack(id_scores, ood_scores)
    return {
        "auroc": float(roc_auc_score(y, s)),
        "aupr_out": float(average_precision_score(y, s)),
        "aupr_in": float(average_precision_score(1 - y, -s)),
        "fpr_at_95_tpr": fpr_at_tpr(id_scores, ood_scores, 0.95),
        "convention": "positive=OOD; higher score = more likely OOD",
    }


def roc_points(id_scores: np.ndarray, ood_scores: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    y, s = _stack(id_scores, ood_scores)
    fpr, tpr, _ = roc_curve(y, s)
    return fpr, tpr
