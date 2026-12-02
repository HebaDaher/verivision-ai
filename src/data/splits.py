"""Stratified, seeded train / validation / calibration splits.

The official CIFAR-10 *training* set (50,000 images) is divided into three
disjoint subsets. The official *test* set is never touched here.

* train        - fits model weights
* validation   - early stopping, hyperparameter and threshold selection
* calibration  - fits the temperature in temperature scaling only

Split indices are saved to JSON so every model and seed uses exactly the same
partition, and so the split can be audited for leakage.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np

from src.utils.tracking import load_json, save_json


def stratified_split(
    labels: Sequence[int],
    fractions: dict[str, float],
    seed: int,
) -> dict[str, np.ndarray]:
    """Split indices so each subset keeps the class proportions of ``labels``.

    Args:
        labels: Class label for every example.
        fractions: Mapping of subset name to fraction; must sum to 1.
        seed: Seed for the shuffling generator.

    Returns:
        Mapping of subset name to a sorted array of indices.
    """
    labels = np.asarray(labels)
    if labels.ndim != 1:
        raise ValueError("labels must be one-dimensional")
    total = sum(fractions.values())
    if not np.isclose(total, 1.0):
        raise ValueError(f"Split fractions must sum to 1, got {total}")
    if any(f <= 0 for f in fractions.values()):
        raise ValueError("All split fractions must be positive")

    rng = np.random.default_rng(seed)
    names = list(fractions)
    buckets: dict[str, list[np.ndarray]] = {name: [] for name in names}

    for cls in np.unique(labels):
        cls_idx = np.flatnonzero(labels == cls)
        rng.shuffle(cls_idx)
        n = len(cls_idx)
        # Allocate by rounding cumulative boundaries, so sizes always sum to n.
        bounds = np.round(np.cumsum([fractions[k] for k in names]) * n).astype(int)
        start = 0
        for name, end in zip(names, bounds):
            buckets[name].append(cls_idx[start:end])
            start = end

    return {name: np.sort(np.concatenate(parts)) for name, parts in buckets.items()}


def check_disjoint(splits: dict[str, np.ndarray]) -> None:
    """Raise if any two subsets share an index (a data-leakage check)."""
    names = list(splits)
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            overlap = np.intersect1d(splits[a], splits[b])
            if overlap.size:
                raise AssertionError(f"Leakage: {overlap.size} indices shared by {a!r} and {b!r}")


def save_splits(splits: dict[str, np.ndarray], path: str | Path, meta: dict | None = None) -> None:
    payload = {"meta": meta or {}, "indices": {k: v.tolist() for k, v in splits.items()}}
    save_json(payload, path)


def load_splits(path: str | Path) -> dict[str, np.ndarray]:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Split file {path} not found. Run `python scripts/prepare_splits.py` first."
        )
    payload = load_json(path)
    splits = {k: np.asarray(v, dtype=int) for k, v in payload["indices"].items()}
    check_disjoint(splits)
    return splits
