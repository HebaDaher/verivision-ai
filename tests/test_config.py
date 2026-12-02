from pathlib import Path

import pytest

from src.utils.config import apply_overrides, load_config

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


@pytest.mark.parametrize("name", ["custom_cnn", "resnet18", "mobilenet_v3_small", "smoke"])
def test_configs_load_and_inherit(name):
    cfg = load_config(CONFIGS / f"{name}.yaml")
    assert cfg["model"]["name"] in {"custom_cnn", "resnet18", "mobilenet_v3_small"}
    assert set(cfg["data"]["fractions"]) == {"train", "val", "calibration"}
    assert abs(sum(cfg["data"]["fractions"].values()) - 1) < 1e-9
    assert "test" not in cfg["data"]["fractions"]  # test set is never part of the split


def test_smoke_inherits_through_two_levels():
    cfg = load_config(CONFIGS / "smoke.yaml")
    assert cfg["model"]["name"] == "custom_cnn"
    assert cfg["training"]["epochs"] == 2
    assert cfg["training"]["optimizer"] == "sgd"  # from base.yaml


def test_overrides():
    cfg = apply_overrides({"a": {"b": 1}}, ["a.b=0.5", "c.d=true"])
    assert cfg == {"a": {"b": 0.5}, "c": {"d": True}}
    with pytest.raises(ValueError):
        apply_overrides({}, ["novalue"])


def test_missing_config():
    with pytest.raises(FileNotFoundError):
        load_config("does/not/exist.yaml")
