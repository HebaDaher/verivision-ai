import numpy as np
import pytest

from src.evaluation.ood import fpr_at_tpr, ood_report


def test_perfect_separation():
    r = ood_report(np.array([0.1, 0.2, 0.3]), np.array([0.7, 0.8, 0.9]))
    assert r["auroc"] == pytest.approx(1.0)
    assert r["aupr_out"] == pytest.approx(1.0)
    assert r["fpr_at_95_tpr"] == pytest.approx(0.0)


def test_reversed_scores_give_auroc_zero():
    r = ood_report(np.array([0.7, 0.8]), np.array([0.1, 0.2]))
    assert r["auroc"] == pytest.approx(0.0)


def test_random_scores_near_chance(rng):
    r = ood_report(rng.normal(size=5000), rng.normal(size=5000))
    assert r["auroc"] == pytest.approx(0.5, abs=0.03)


def test_fpr_at_tpr_hand_example():
    id_s = np.array([0.0, 0.1, 0.2, 0.3, 0.6])
    ood_s = np.array([0.5, 0.7, 0.8, 0.9])
    # Catching all OOD (TPR=1 >= .95) requires threshold 0.5 -> 1 of 5 ID flagged.
    assert fpr_at_tpr(id_s, ood_s, 0.95) == pytest.approx(0.2)
