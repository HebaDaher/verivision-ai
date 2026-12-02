import numpy as np
import pytest

from src.uncertainty.scores import (
    max_softmax_probability,
    mc_dropout_statistics,
    predictive_entropy,
    softmax,
)


def test_softmax_normalised_and_stable():
    p = softmax(np.array([[1000.0, 1000.0, -1000.0], [0.0, 0.0, 0.0]]))
    assert np.allclose(p.sum(1), 1.0)
    assert np.allclose(p[1], 1 / 3)
    assert not np.isnan(p).any()


def test_softmax_rejects_nonpositive_temperature():
    with pytest.raises(ValueError):
        softmax(np.zeros((1, 3)), temperature=0)


def test_entropy_bounds():
    k = 10
    uniform = np.full((1, k), 1 / k)
    onehot = np.eye(k)[:1]
    assert predictive_entropy(uniform)[0] == pytest.approx(np.log(k))
    assert predictive_entropy(onehot)[0] == pytest.approx(0.0, abs=1e-9)
    assert predictive_entropy(uniform, normalize=True)[0] == pytest.approx(1.0)


def test_msp():
    assert max_softmax_probability(np.array([[0.2, 0.7, 0.1]]))[0] == pytest.approx(0.7)


def test_mc_statistics_identical_passes_have_zero_mutual_information():
    p = softmax(np.random.default_rng(0).normal(size=(4, 10)))
    stats = mc_dropout_statistics(np.stack([p] * 5))
    assert np.allclose(stats["mutual_information"], 0.0, atol=1e-9)
    assert np.allclose(stats["variance"], 0.0)


def test_mc_statistics_disagreement_gives_positive_mutual_information():
    a = np.array([[0.99, 0.01]])
    b = np.array([[0.01, 0.99]])
    stats = mc_dropout_statistics(np.stack([a, b]))
    assert stats["mutual_information"][0] > 0.5
    assert np.allclose(stats["mean_probs"], 0.5)
