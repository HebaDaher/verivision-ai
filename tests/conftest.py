import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))


@pytest.fixture
def rng():
    return np.random.default_rng(0)


def synthetic_logits(rng, n=2000, k=10, signal=3.0, scale=2.0):
    """Synthetic classifier whose true probabilities are softmax(z).

    Labels are sampled from softmax(z), so z is perfectly calibrated and the
    returned logits ``z * scale`` are overconfident with true temperature ``scale``.
    Larger ``signal`` means a more accurate classifier.
    """
    z = rng.normal(0, signal, (n, k))
    p = np.exp(z - z.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    y = (p.cumsum(1) > rng.random((n, 1))).argmax(1)
    return z * scale, y
