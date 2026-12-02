"""Confidence and uncertainty scores computed from logits or probabilities (NumPy).

Convention used throughout the project:
* a *confidence* score is higher when the model is more sure (e.g. MSP);
* an *uncertainty* score is higher when the model is less sure (e.g. entropy).
"""

from __future__ import annotations

import numpy as np

_EPS = 1e-12


def softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Numerically stable softmax over the last axis, with optional temperature."""
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    z = np.asarray(logits, dtype=np.float64) / temperature
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def max_softmax_probability(probs: np.ndarray) -> np.ndarray:
    """MSP baseline (Hendrycks & Gimpel, 2017): confidence = max_k p_k."""
    return np.asarray(probs).max(axis=-1)


def predictive_entropy(probs: np.ndarray, normalize: bool = False) -> np.ndarray:
    """H(p) = -sum_k p_k log p_k, in nats. ``normalize`` divides by log K so H is in [0, 1]."""
    p = np.clip(np.asarray(probs, dtype=np.float64), _EPS, 1.0)
    h = -(p * np.log(p)).sum(axis=-1)
    if normalize:
        h = h / np.log(p.shape[-1])
    return h


def mc_dropout_statistics(mc_probs: np.ndarray) -> dict[str, np.ndarray]:
    """Summaries of T stochastic forward passes, ``mc_probs`` shaped (T, N, K).

    Returns:
        mean_probs: (N, K) predictive mean, used for the prediction itself.
        predictive_entropy: entropy of the mean (total uncertainty).
        expected_entropy: mean entropy of each pass (an aleatoric-style term).
        mutual_information: their difference (an epistemic-style term, >= 0).
        variance: predictive variance of the winning class across passes.
    """
    mc_probs = np.asarray(mc_probs, dtype=np.float64)
    if mc_probs.ndim != 3:
        raise ValueError("mc_probs must have shape (T, N, K)")
    mean_probs = mc_probs.mean(axis=0)
    total = predictive_entropy(mean_probs)
    expected = predictive_entropy(mc_probs).mean(axis=0)
    pred = mean_probs.argmax(axis=-1)
    var = mc_probs[:, np.arange(mc_probs.shape[1]), pred].var(axis=0)
    return {
        "mean_probs": mean_probs,
        "predictive_entropy": total,
        "expected_entropy": expected,
        "mutual_information": np.maximum(total - expected, 0.0),
        "variance": var,
    }


def confidence_scores(probs: np.ndarray) -> dict[str, np.ndarray]:
    """All single-pass scores, oriented so that higher means more confident."""
    return {
        "msp": max_softmax_probability(probs),
        "neg_entropy": -predictive_entropy(probs),
    }
