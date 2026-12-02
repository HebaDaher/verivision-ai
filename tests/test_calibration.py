import numpy as np
import pytest
from conftest import synthetic_logits

from src.calibration.metrics import (
    brier_score,
    expected_calibration_error,
    negative_log_likelihood,
    reliability_bins,
)
from src.calibration.temperature import TemperatureScaler, fit_temperature
from src.uncertainty.scores import softmax


def test_ece_zero_for_perfectly_calibrated_bin():
    # 4 samples at confidence 0.75, 3 of them correct -> accuracy 0.75 = confidence.
    probs = np.array([[0.75, 0.25]] * 4)
    labels = np.array([0, 0, 0, 1])
    assert expected_calibration_error(probs, labels, n_bins=10) == pytest.approx(0.0)


def test_ece_hand_computed():
    # Bin (0.8, 0.9]: two samples conf 0.9 -> wait, 0.9 falls in (0.8, 0.9].
    probs = np.array([[0.9, 0.1], [0.9, 0.1], [0.6, 0.4], [0.6, 0.4]])
    labels = np.array([0, 1, 0, 0])
    # bin A: conf 0.9, acc 0.5 -> gap 0.4 ; bin B: conf 0.6, acc 1.0 -> gap 0.4
    assert expected_calibration_error(probs, labels, n_bins=10) == pytest.approx(0.4)


def test_reliability_counts_sum():
    probs = softmax(np.random.default_rng(0).normal(size=(300, 10)))
    b = reliability_bins(probs, np.zeros(300, dtype=int), n_bins=15)
    assert b.counts.sum() == 300


def test_nll_and_brier_known_values():
    probs = np.array([[0.5, 0.5], [1.0, 0.0]])
    labels = np.array([0, 0])
    assert negative_log_likelihood(probs, labels) == pytest.approx(np.log(2) / 2)
    assert brier_score(probs, labels) == pytest.approx((0.25 + 0.25 + 0) / 2)


def test_temperature_reduces_overconfidence(rng):
    logits, y = synthetic_logits(rng, scale=3.0)
    T = fit_temperature(logits, y)
    assert T > 1.0  # overconfident logits need softening
    assert negative_log_likelihood(softmax(logits, T), y) <= negative_log_likelihood(softmax(logits), y)
    assert expected_calibration_error(softmax(logits, T), y) < expected_calibration_error(softmax(logits), y)


def test_temperature_recovers_known_value(rng):
    # Generate labels by sampling from softmax(z); then logits z*2 have true T = 2.
    z = rng.normal(0, 2, (20000, 5))
    p = softmax(z)
    y = np.array([rng.choice(5, p=row) for row in p])
    assert fit_temperature(z * 2.0, y) == pytest.approx(2.0, rel=0.08)


def test_temperature_never_changes_predictions(rng):
    logits, y = synthetic_logits(rng)
    scaler = TemperatureScaler().fit(logits, y)
    assert np.array_equal(scaler.transform(logits).argmax(1), logits.argmax(1))
