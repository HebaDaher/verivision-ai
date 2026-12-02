import numpy as np
import pytest

from src.data.splits import check_disjoint, load_splits, save_splits, stratified_split

FRACS = {"train": 0.8, "val": 0.1, "calibration": 0.1}


def labels():
    return np.repeat(np.arange(10), 500)  # 5,000 balanced labels


def test_sizes_cover_everything_without_overlap():
    s = stratified_split(labels(), FRACS, seed=1)
    check_disjoint(s)
    assert sum(len(v) for v in s.values()) == 5000
    assert np.array_equal(np.sort(np.concatenate(list(s.values()))), np.arange(5000))
    assert (len(s["train"]), len(s["val"]), len(s["calibration"])) == (4000, 500, 500)


def test_stratification_keeps_class_balance():
    y = labels()
    s = stratified_split(y, FRACS, seed=1)
    for name, idx in s.items():
        counts = np.bincount(y[idx], minlength=10)
        assert counts.min() == counts.max(), name


def test_same_seed_same_split_and_different_seed_differs():
    a = stratified_split(labels(), FRACS, seed=7)
    b = stratified_split(labels(), FRACS, seed=7)
    c = stratified_split(labels(), FRACS, seed=8)
    assert all(np.array_equal(a[k], b[k]) for k in a)
    assert not np.array_equal(a["val"], c["val"])


def test_bad_fractions_rejected():
    with pytest.raises(ValueError):
        stratified_split(labels(), {"a": 0.5, "b": 0.4}, seed=0)


def test_leakage_detected():
    with pytest.raises(AssertionError):
        check_disjoint({"a": np.array([1, 2]), "b": np.array([2, 3])})


def test_roundtrip(tmp_path):
    s = stratified_split(labels(), FRACS, seed=3)
    save_splits(s, tmp_path / "s.json")
    loaded = load_splits(tmp_path / "s.json")
    assert all(np.array_equal(s[k], loaded[k]) for k in s)


def test_missing_split_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_splits(tmp_path / "nope.json")
