import numpy as np
import pytest

from src.evaluation.selective import (
    aurc,
    decide,
    evaluate_threshold,
    risk_coverage_curve,
    threshold_for_target_coverage,
    threshold_for_target_risk,
)

CONF = np.array([0.95, 0.9, 0.8, 0.7, 0.6, 0.5])
CORRECT = np.array([1, 1, 1, 0, 1, 0], dtype=bool)


def test_decide_and_threshold_metrics():
    assert decide(CONF, 0.75).tolist() == [True, True, True, False, False, False]
    r = evaluate_threshold(CONF, CORRECT, 0.75)
    assert r.coverage == pytest.approx(0.5)
    assert r.selective_risk == pytest.approx(0.0)
    assert r.abstention_rate == pytest.approx(0.5)


def test_full_coverage_risk_equals_error_rate():
    r = evaluate_threshold(CONF, CORRECT, -np.inf)
    assert r.coverage == 1.0
    assert r.selective_risk == pytest.approx(2 / 6)


def test_abstaining_on_everything():
    r = evaluate_threshold(CONF, CORRECT, 2.0)
    assert r.coverage == 0.0 and np.isnan(r.selective_risk)


def test_risk_coverage_curve_and_aurc():
    cov, risk = risk_coverage_curve(CONF, CORRECT)
    assert np.allclose(cov, np.arange(1, 7) / 6)
    assert np.allclose(risk, [0, 0, 0, 1 / 4, 1 / 5, 2 / 6])
    assert aurc(CONF, CORRECT) == pytest.approx(np.mean([0, 0, 0, 1 / 4, 1 / 5, 2 / 6]))


def test_perfect_ranking_has_lower_aurc_than_reversed():
    good = aurc(CONF, CORRECT)
    bad = aurc(-CONF, CORRECT)
    assert good < bad


def test_threshold_for_target_risk_maximises_coverage():
    thr = threshold_for_target_risk(CONF, CORRECT, 0.0)
    assert thr == pytest.approx(0.8)
    assert threshold_for_target_risk(CONF, CORRECT, 0.25) == pytest.approx(0.6)
    assert threshold_for_target_risk(CONF[::-1], CORRECT[::-1], -1) == np.inf


def test_threshold_for_target_coverage():
    conf = np.linspace(0, 1, 101)
    thr = threshold_for_target_coverage(conf, 0.8)
    assert decide(conf, thr).mean() == pytest.approx(0.8, abs=0.02)
    with pytest.raises(ValueError):
        threshold_for_target_coverage(conf, 0)
