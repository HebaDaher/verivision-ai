"""Reproducible image corruptions at documented severity levels.

All functions take and return uint8 RGB arrays of shape (H, W, 3) or
(N, H, W, 3). Parameters are inspired by CIFAR-10-C (Hendrycks & Dietterich,
2019) but this is a re-implementation, not the official benchmark; results
should be described as "generated corruptions", not "CIFAR-10-C".

Severity 0 means clean. Noise is drawn from a seeded generator, so the same
seed always produces the same corrupted images.
"""

from __future__ import annotations

from typing import Callable

import numpy as np
from scipy.ndimage import gaussian_filter

# Severity 1..5 parameters.
SEVERITY_PARAMS: dict[str, tuple[float, ...]] = {
    "gaussian_noise": (0.04, 0.06, 0.08, 0.09, 0.10),    # std on a [0, 1] scale
    "gaussian_blur": (0.4, 0.6, 0.7, 0.8, 1.0),          # sigma in pixels
    "brightness": (0.1, 0.2, 0.3, 0.4, 0.5),             # additive shift on [0, 1]
    "contrast": (0.75, 0.5, 0.4, 0.3, 0.15),             # contrast factor (1 = unchanged)
}
CORRUPTIONS = tuple(SEVERITY_PARAMS)


def _to_float(img: np.ndarray) -> np.ndarray:
    if img.dtype != np.uint8:
        raise TypeError("Corruptions expect uint8 images")
    return img.astype(np.float64) / 255.0


def _to_uint8(x: np.ndarray) -> np.ndarray:
    return (np.clip(x, 0.0, 1.0) * 255.0).round().astype(np.uint8)


def gaussian_noise(img: np.ndarray, std: float, rng: np.random.Generator) -> np.ndarray:
    x = _to_float(img)
    return _to_uint8(x + rng.normal(0.0, std, size=x.shape))


def gaussian_blur(img: np.ndarray, sigma: float, rng: np.random.Generator | None = None) -> np.ndarray:
    x = _to_float(img)
    # Blur only the spatial axes, never across channels or across images.
    sig = [0.0] * x.ndim
    sig[-3], sig[-2] = sigma, sigma
    return _to_uint8(gaussian_filter(x, sigma=sig, mode="reflect"))


def brightness(img: np.ndarray, shift: float, rng: np.random.Generator | None = None) -> np.ndarray:
    return _to_uint8(_to_float(img) + shift)


def contrast(img: np.ndarray, factor: float, rng: np.random.Generator | None = None) -> np.ndarray:
    x = _to_float(img)
    mean = x.mean(axis=(-3, -2, -1), keepdims=True)
    return _to_uint8((x - mean) * factor + mean)


_FUNCS: dict[str, Callable[..., np.ndarray]] = {
    "gaussian_noise": gaussian_noise,
    "gaussian_blur": gaussian_blur,
    "brightness": brightness,
    "contrast": contrast,
}


def corrupt(img: np.ndarray, name: str, severity: int, seed: int = 0) -> np.ndarray:
    """Apply corruption ``name`` at ``severity`` (0 = clean, 1..5)."""
    if name not in _FUNCS:
        raise ValueError(f"Unknown corruption {name!r}; choose from {CORRUPTIONS}")
    if not 0 <= severity <= 5:
        raise ValueError("severity must be between 0 and 5")
    if severity == 0:
        return img.copy()
    param = SEVERITY_PARAMS[name][severity - 1]
    return _FUNCS[name](img, param, np.random.default_rng(seed))


def apply_custom(img: np.ndarray, name: str, value: float, seed: int = 0) -> np.ndarray:
    """Apply a corruption with an explicit parameter (used by the dashboard sliders)."""
    if name not in _FUNCS:
        raise ValueError(f"Unknown corruption {name!r}")
    return _FUNCS[name](img, value, np.random.default_rng(seed))
