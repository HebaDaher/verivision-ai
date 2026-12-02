"""End-to-end post-hoc analysis on synthetic logits (no model or dataset needed)."""

import numpy as np
import pytest
from conftest import synthetic_logits

from src.evaluation.metrics import bootstrap_ci, macro_f1, mean_std
from src.evaluation.posthoc import analyze_arrays, flatten_headline
from src.utils.config import load_config

CFG = load_config("configs/smoke.yaml")


def _arrays(rng):
    a = {}
    for split in ("val", "calibration", "test"):
        a[f"{split}_logits"], a[f"{split}_labels"] = synthetic_logits(rng, n=1500, scale=3.0)
    a["svhn_logits"] = rng.normal(0, 3, (800, 10))          # flatter -> more uncertain
    a["svhn_labels"] = np.zeros(800, dtype=int)
    for sev, sig in ((1, 2.5), (3, 1.5), (5, 0.8)):
        a[f"corrupt__gaussian_noise__{sev}_logits"], a[f"corrupt__gaussian_noise__{sev}_labels"] = (
            synthetic_logits(rng, n=500, signal=sig, scale=3.0))
    p = rng.dirichlet(np.ones(10), size=(3, 1500))
    a["mc_test_probs"], a["mc_svhn_probs"] = p, rng.dirichlet(np.ones(10), size=(3, 800))
    return a


def test_analysis_runs_and_respects_rules(rng):
    results, curves = analyze_arrays(_arrays(rng), CFG)
    assert results["temperature_fitted_on"] == "calibration"
    assert results["selective"]["calibrated_msp"]["threshold_chosen_on"] == "validation"
    assert results["temperature"] > 1
    c = results["calibration"]
    assert c["temperature_scaled"]["ece"] < c["uncalibrated"]["ece"]
    boot = c["ece_reduction_bootstrap"]
    assert boot["ci_low"] <= boot["estimate"] <= boot["ci_high"]
    sel = results["selective"]["calibrated_msp"]
    assert sel["test_selective_risk"] <= 1 - results["test_classification"]["accuracy"] + 1e-9
    assert results["ood"]["entropy"]["auroc"] > 0.5
    rob = results["robustness"]["gaussian_noise"]
    assert rob["severity"] == [0, 1, 3, 5]
    assert rob["accuracy"][-1] < rob["accuracy"][1]
    assert "mc_mutual_information" in results["ood"]
    assert set(flatten_headline(results)) >= {"accuracy", "ece_calibrated", "ood_auroc_msp"}
    assert curves["confusion"].sum() == 1500


def test_figures_are_written(tmp_path, rng):
    from analyze import make_figures

    results, curves = analyze_arrays(_arrays(rng), CFG)
    make_figures("custom_cnn", tmp_path / "custom_cnn_seed0", results, curves, tmp_path / "figs", 1)
    names = {p.name for p in (tmp_path / "figs").iterdir()}
    assert {"reliability_diagram.png", "risk_coverage.png", "ood_roc.png", "confusion_matrix.png",
            "robustness_accuracy.png"} <= names


def test_bootstrap_ci_contains_point(rng):
    x = rng.normal(size=500)
    est, lo, hi = bootstrap_ci(lambda idx: float(x[idx].mean()), n=500, n_resamples=300)
    assert lo <= est <= hi and hi - lo < 0.3


def test_macro_f1_and_mean_std():
    assert macro_f1(np.array([0, 1, 2]), np.array([0, 1, 2]), 3) == pytest.approx(1.0)
    m = mean_std([1.0, 2.0, 3.0])
    assert m["mean"] == 2.0 and m["std"] == pytest.approx(1.0) and m["n"] == 3
    assert np.isnan(mean_std([1.0])["std"])
