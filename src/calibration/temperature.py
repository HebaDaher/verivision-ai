"""Temperature scaling (Guo et al., 2017).

Calibrated probabilities are softmax(z / T) for a single scalar T > 0 shared by
all classes. T is chosen to minimise the negative log-likelihood on the
*calibration* subset only. Because dividing every logit by the same positive T
never changes which logit is largest, temperature scaling cannot change the
predicted class or the accuracy; it only changes the confidence.

The optimisation is done over log T (so T stays positive) with a bounded
scalar search on stored logits, which makes it independent of PyTorch and
exactly reproducible.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize_scalar

from src.calibration.metrics import negative_log_likelihood
from src.uncertainty.scores import softmax


def nll_at_temperature(logits: np.ndarray, labels: np.ndarray, temperature: float) -> float:
    return negative_log_likelihood(softmax(logits, temperature), labels)


def fit_temperature(
    logits: np.ndarray,
    labels: np.ndarray,
    t_min: float = 0.05,
    t_max: float = 20.0,
) -> float:
    """Return the temperature minimising NLL on the given (calibration) logits."""
    logits = np.asarray(logits, dtype=np.float64)
    labels = np.asarray(labels, dtype=int)
    if logits.ndim != 2 or len(logits) != len(labels):
        raise ValueError("logits must be (N, K) and match labels in length")

    def objective(log_t: float) -> float:
        return nll_at_temperature(logits, labels, float(np.exp(log_t)))

    result = minimize_scalar(
        objective, bounds=(np.log(t_min), np.log(t_max)), method="bounded",
        options={"xatol": 1e-6},
    )
    if not result.success:  # pragma: no cover - bounded search essentially always converges
        raise RuntimeError(f"Temperature optimisation failed: {result.message}")
    return float(np.exp(result.x))


class TemperatureScaler:
    """Fit on calibration logits, then apply to any other logits."""

    def __init__(self, temperature: float = 1.0) -> None:
        self.temperature = temperature

    def fit(self, logits: np.ndarray, labels: np.ndarray) -> "TemperatureScaler":
        self.temperature = fit_temperature(logits, labels)
        return self

    def transform(self, logits: np.ndarray) -> np.ndarray:
        return softmax(logits, self.temperature)
