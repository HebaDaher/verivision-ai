"""Builds the train / validation / calibration / test / OOD datasets from a config."""

from __future__ import annotations

import hashlib
import json
from typing import Any

import numpy as np

from src.data.datasets import (
    build_transforms,
    cifar10_labels,
    load_cifar10,
    load_svhn,
    preprocessing_for,
)
from src.data.splits import check_disjoint, load_splits, save_splits, stratified_split


def splits_fingerprint(splits: dict[str, np.ndarray]) -> str:
    """Short SHA-256 of the split indices, logged with every run to prove all runs used one partition."""
    blob = json.dumps({k: v.tolist() for k, v in sorted(splits.items())}).encode()
    return hashlib.sha256(blob).hexdigest()[:16]


def get_or_create_splits(cfg: dict[str, Any]) -> dict[str, np.ndarray]:
    from pathlib import Path

    d = cfg["data"]
    path = Path(d["splits_file"])
    if path.is_file():
        return load_splits(path)
    labels = cifar10_labels(d["data_dir"])
    splits = stratified_split(labels, d["fractions"], seed=d["split_seed"])
    check_disjoint(splits)
    save_splits(splits, path, meta={
        "dataset": "CIFAR-10 official training set (50,000 images)",
        "fractions": d["fractions"],
        "split_seed": d["split_seed"],
        "sizes": {k: int(len(v)) for k, v in splits.items()},
        "fingerprint": splits_fingerprint(splits),
    })
    return splits


def _limit(indices: np.ndarray, limit: int | None, seed: int) -> np.ndarray:
    if limit is None or limit >= len(indices):
        return indices
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(indices, size=limit, replace=False))


def build_datasets(cfg: dict[str, Any], seed: int) -> dict[str, Any]:
    """Return torch datasets: train (augmented), val, calibration, test, and the preprocessing."""
    from torch.utils.data import Subset

    d, m = cfg["data"], cfg["model"]
    prep = preprocessing_for(m["normalization"], m["image_size"])
    train_tf = build_transforms(prep, train=True, augment=d.get("augment", True))
    eval_tf = build_transforms(prep, train=False)
    splits = get_or_create_splits(cfg)

    train_full_aug = load_cifar10(d["data_dir"], train=True, transform=train_tf)
    train_full_eval = load_cifar10(d["data_dir"], train=True, transform=eval_tf)
    test = load_cifar10(d["data_dir"], train=False, transform=eval_tf)

    lt, le = d.get("limit_train"), d.get("limit_eval")
    out = {
        "train": Subset(train_full_aug, _limit(splits["train"], lt, seed).tolist()),
        "val": Subset(train_full_eval, _limit(splits["val"], le, seed).tolist()),
        "calibration": Subset(train_full_eval, _limit(splits["calibration"], le, seed).tolist()),
        "test": test if le is None else Subset(test, _limit(np.arange(len(test)), le, seed).tolist()),
        "preprocessing": prep,
        "splits_fingerprint": splits_fingerprint(splits),
    }
    return out


def build_ood_dataset(cfg: dict[str, Any], prep: Any) -> Any:
    from torch.utils.data import Subset

    svhn = load_svhn(cfg["data"]["data_dir"], transform=build_transforms(prep, train=False))
    limit = cfg["evaluation"].get("ood_limit")
    if limit is None:
        return svhn
    return Subset(svhn, _limit(np.arange(len(svhn)), limit, 0).tolist())
