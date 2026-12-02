"""Post-hoc analysis of stored logits: calibration, selective prediction, OOD and
robustness. Pure NumPy, so it is fast, testable and independent of the model.

Data-use rules enforced here:
* the temperature is fitted on the **calibration** split only;
* the selective-prediction threshold is chosen on the **validation** split only;
* the **test**, SVHN and corrupted sets are only ever evaluated, never used to fit.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from src.calibration.metrics import calibration_report, expected_calibration_error
from src.calibration.temperature import fit_temperature
from src.evaluation.metrics import bootstrap_ci, classification_report, confusion
from src.evaluation.ood import ood_report
from src.evaluation.selective import (
    aurc,
    evaluate_threshold,
    risk_coverage_curve,
    threshold_for_target_coverage,
)
from src.uncertainty.scores import mc_dropout_statistics, predictive_entropy, softmax


def _selective_block(conf_val: np.ndarray, correct_val: np.ndarray, conf_test: np.ndarray,
                     correct_test: np.ndarray, target_coverage: float) -> dict[str, Any]:
    thr = threshold_for_target_coverage(conf_val, target_coverage)
    res = evaluate_threshold(conf_test, correct_test, thr)
    return {
        "threshold": thr,
        "threshold_chosen_on": "validation",
        "target_coverage": target_coverage,
        "test_coverage": res.coverage,
        "test_selective_risk": res.selective_risk,
        "test_selective_accuracy": res.selective_accuracy,
        "test_abstention_rate": res.abstention_rate,
        "test_aurc": aurc(conf_test, correct_test),
        "val_coverage": evaluate_threshold(conf_val, correct_val, thr).coverage,
    }


def analyze_arrays(arrays: dict[str, np.ndarray], cfg: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return (results, curves). ``curves`` holds arrays for plotting only."""
    ev = cfg["evaluation"]
    n_bins = ev.get("ece_bins", 15)
    boot = ev.get("bootstrap", {})

    cal_logits, cal_y = arrays["calibration_logits"], arrays["calibration_labels"]
    val_logits, val_y = arrays["val_logits"], arrays["val_labels"]
    test_logits, test_y = arrays["test_logits"], arrays["test_labels"]

    T = fit_temperature(cal_logits, cal_y)
    p_test_raw, p_test_cal = softmax(test_logits), softmax(test_logits, T)
    p_val_raw, p_val_cal = softmax(val_logits), softmax(val_logits, T)
    correct_test = p_test_raw.argmax(1) == test_y
    correct_val = p_val_raw.argmax(1) == val_y

    results: dict[str, Any] = {"temperature": T, "temperature_fitted_on": "calibration"}
    results["test_classification"] = classification_report(p_test_raw, test_y)
    results["calibration"] = {
        "uncalibrated": calibration_report(p_test_raw, test_y, n_bins),
        "temperature_scaled": calibration_report(p_test_cal, test_y, n_bins),
    }
    # Paired bootstrap on the test set: ECE(uncalibrated) - ECE(scaled).
    point, lo, hi = bootstrap_ci(
        lambda idx: expected_calibration_error(p_test_raw[idx], test_y[idx], n_bins)
        - expected_calibration_error(p_test_cal[idx], test_y[idx], n_bins),
        n=len(test_y), n_resamples=boot.get("n_resamples", 1000), alpha=boot.get("alpha", 0.05),
    )
    results["calibration"]["ece_reduction_bootstrap"] = {
        "estimate": point, "ci_low": lo, "ci_high": hi, "alpha": boot.get("alpha", 0.05),
        "note": "Paired percentile bootstrap over test examples; temperature held fixed.",
    }

    tc = ev["selective"]["target_coverage"]
    scores_val = {
        "uncalibrated_msp": p_val_raw.max(1), "calibrated_msp": p_val_cal.max(1),
        "uncalibrated_neg_entropy": -predictive_entropy(p_val_raw),
        "calibrated_neg_entropy": -predictive_entropy(p_val_cal),
    }
    scores_test = {
        "uncalibrated_msp": p_test_raw.max(1), "calibrated_msp": p_test_cal.max(1),
        "uncalibrated_neg_entropy": -predictive_entropy(p_test_raw),
        "calibrated_neg_entropy": -predictive_entropy(p_test_cal),
    }
    results["selective"] = {
        k: _selective_block(scores_val[k], correct_val, scores_test[k], correct_test, tc) for k in scores_val
    }

    # OOD: CIFAR-10 test (ID, negative) vs SVHN (OOD, positive). Higher score = more OOD.
    p_svhn_raw, p_svhn_cal = softmax(arrays["svhn_logits"]), softmax(arrays["svhn_logits"], T)
    ood_scores = {
        "msp": (-p_test_raw.max(1), -p_svhn_raw.max(1)),
        "entropy": (predictive_entropy(p_test_raw), predictive_entropy(p_svhn_raw)),
        "calibrated_msp": (-p_test_cal.max(1), -p_svhn_cal.max(1)),
        "calibrated_entropy": (predictive_entropy(p_test_cal), predictive_entropy(p_svhn_cal)),
    }
    if "mc_test_probs" in arrays and "mc_svhn_probs" in arrays:
        mc_id, mc_ood = mc_dropout_statistics(arrays["mc_test_probs"]), mc_dropout_statistics(arrays["mc_svhn_probs"])
        ood_scores["mc_predictive_entropy"] = (mc_id["predictive_entropy"], mc_ood["predictive_entropy"])
        ood_scores["mc_mutual_information"] = (mc_id["mutual_information"], mc_ood["mutual_information"])
        results["mc_dropout_test"] = {
            **classification_report(mc_id["mean_probs"], test_y),
            **calibration_report(mc_id["mean_probs"], test_y, n_bins),
            "n_samples": int(arrays["mc_test_probs"].shape[0]),
        }
    results["ood"] = {k: ood_report(i, o) for k, (i, o) in ood_scores.items()}

    # Robustness, using the temperature and threshold from clean held-out data.
    thr = results["selective"]["calibrated_msp"]["threshold"]
    robustness: dict[str, dict[str, list]] = {}
    clean = {
        "accuracy": float(correct_test.mean()),
        "ece": results["calibration"]["temperature_scaled"]["ece"],
        "mean_entropy": float(predictive_entropy(p_test_cal).mean()),
        "coverage": results["selective"]["calibrated_msp"]["test_coverage"],
        "selective_risk": results["selective"]["calibrated_msp"]["test_selective_risk"],
    }
    for key in sorted(k for k in arrays if k.startswith("corrupt__") and k.endswith("_logits")):
        _, name, sev = key[: -len("_logits")].split("__")
        p = softmax(arrays[key], T)
        y = arrays[key.replace("_logits", "_labels")]
        sel = evaluate_threshold(p.max(1), p.argmax(1) == y, thr)
        entry = robustness.setdefault(name, {"severity": [0], **{m: [v] for m, v in clean.items()}})
        entry["severity"].append(int(sev))
        entry["accuracy"].append(float(np.mean(p.argmax(1) == y)))
        entry["ece"].append(expected_calibration_error(p, y, n_bins))
        entry["mean_entropy"].append(float(predictive_entropy(p).mean()))
        entry["coverage"].append(sel.coverage)
        entry["selective_risk"].append(sel.selective_risk)
    results["robustness"] = robustness

    curves = {
        "p_test_raw": p_test_raw, "p_test_cal": p_test_cal, "test_labels": test_y,
        "risk_coverage": {k: risk_coverage_curve(v, correct_test) for k, v in scores_test.items()},
        "ood_scores": ood_scores,
        "confusion": confusion(p_test_raw.argmax(1), test_y, p_test_raw.shape[1]),
    }
    return results, curves


def flatten_headline(results: dict[str, Any]) -> dict[str, float]:
    """Pick the headline numbers that are aggregated across seeds."""
    c, s, o = results["calibration"], results["selective"], results["ood"]
    return {
        "accuracy": results["test_classification"]["accuracy"],
        "macro_f1": results["test_classification"]["macro_f1"],
        "temperature": results["temperature"],
        "ece_uncalibrated": c["uncalibrated"]["ece"],
        "ece_calibrated": c["temperature_scaled"]["ece"],
        "nll_uncalibrated": c["uncalibrated"]["nll"],
        "nll_calibrated": c["temperature_scaled"]["nll"],
        "brier_uncalibrated": c["uncalibrated"]["brier"],
        "brier_calibrated": c["temperature_scaled"]["brier"],
        "aurc_uncalibrated_msp": s["uncalibrated_msp"]["test_aurc"],
        "aurc_calibrated_msp": s["calibrated_msp"]["test_aurc"],
        "selective_risk_calibrated_msp": s["calibrated_msp"]["test_selective_risk"],
        "coverage_calibrated_msp": s["calibrated_msp"]["test_coverage"],
        "ood_auroc_msp": o["msp"]["auroc"],
        "ood_auroc_entropy": o["entropy"]["auroc"],
        "ood_fpr95_msp": o["msp"]["fpr_at_95_tpr"],
    }
