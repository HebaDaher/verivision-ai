"""VeriVision AI research dashboard.

Run with:  streamlit run app/streamlit_app.py

Two kinds of output are shown and are always labelled:
* EXPERIMENTAL RESULTS - read from files produced by the training/evaluation
  pipeline (results/ and experiments/). Never typed in by hand.
* INTERACTIVE DEMONSTRATION - computed live for an image you provide. These are
  single examples, not evidence about the model's overall behaviour.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from app.data_access import RunFiles, discover_runs, figure_path, load_posthoc, load_summary  # noqa: E402
from src.robustness.corruptions import apply_custom  # noqa: E402
from src.utils.images import InvalidImageError, load_uploaded_image, to_cifar_array  # noqa: E402

st.set_page_config(page_title="VeriVision AI", page_icon="🔎", layout="wide")

RESULT_BADGE = "🟦 **Experimental result** — produced by the evaluation pipeline."
DEMO_BADGE = "🟧 **Interactive demonstration** — a single live example, not an experimental result."
NO_RESULTS = ("No experimental results found yet. Train and evaluate a model first "
              "(see README → *Reproducing the experiments*). Nothing is shown until real results exist.")


@st.cache_resource(show_spinner="Loading model…")
def get_predictor(checkpoint: str, posthoc: str | None):
    from src.inference import Predictor

    return Predictor(checkpoint, posthoc, device="cpu")


def pick_run(runs: list[RunFiles], key: str) -> RunFiles | None:
    if not runs:
        st.warning("No trained checkpoints found in `experiments/*/best.pt`.")
        return None
    labels = [f"{r.model} (seed {r.seed})" for r in runs]
    return runs[st.selectbox("Trained model", range(len(runs)), format_func=lambda i: labels[i], key=key)]


def get_image(key: str) -> np.ndarray | None:
    up = st.file_uploader("Upload an image (PNG, JPEG, BMP or WEBP, ≤ 5 MB)",
                          type=["png", "jpg", "jpeg", "bmp", "webp"], key=key)
    if up is None:
        return None
    try:
        return to_cifar_array(load_uploaded_image(up.getvalue()))
    except InvalidImageError as exc:
        st.error(f"Image rejected: {exc}")
        return None


def show_figure(model: str, name: str, caption: str) -> None:
    p = figure_path(model, name)
    if p is None:
        st.info(f"Figure `{name}` has not been generated yet.")
    else:
        st.image(str(p), caption=caption, use_container_width=True)


# --------------------------------------------------------------------- pages
def page_overview() -> None:
    st.title("VeriVision AI")
    st.subheader("Uncertainty-aware and explainable deep learning for reliable image classification")
    st.markdown("""
**Research problem.** Deep networks often output high confidence even when wrong. This project measures
whether temperature scaling, uncertainty estimates and selective prediction (abstaining when unsure) make
CIFAR-10 classifiers more reliable, and how they behave on out-of-distribution (SVHN) and corrupted images.

**Pipeline.** `train.py` → best checkpoint (validation loss) → `evaluate.py` stores logits for
validation, calibration, test, SVHN and corrupted test images → `analyze.py` fits the temperature on the
*calibration* split, chooses the abstention threshold on the *validation* split and evaluates on the
*test* split only.

**Limitations.** CIFAR-10 images are 32×32 and photos you upload are very different, so live predictions
on your own images are demonstrations only. Softmax confidence, even after calibration, is not a guaranteed
probability of correctness. Grad-CAM shows influential regions, not reasoning. Abstention lowers error
among accepted predictions; it does not remove it. Not every unfamiliar image will be detected.
""")


def page_prediction(runs: list[RunFiles]) -> None:
    st.title("Image prediction")
    st.markdown(DEMO_BADGE)
    run = pick_run(runs, "pred_run")
    img = get_image("pred_upload")
    if run is None or img is None:
        return
    pred = get_predictor(str(run.checkpoint), str(run.posthoc) if run.posthoc else None).predict(img)
    if run.posthoc is None:
        st.warning("No post-hoc file for this run: temperature = 1 and threshold = 0 (always accept).")

    from src.explainability.gradcam import overlay_heatmap

    c1, c2, c3 = st.columns([1, 1, 1.3])
    c1.image(img, caption="Input (resized to 32×32)", use_container_width=True)
    c2.image(overlay_heatmap(img, pred.heatmap), caption=f"Grad-CAM for '{pred.predicted_class}'",
             use_container_width=True)
    with c3:
        if pred.accepted:
            st.success(f"**Accepted:** {pred.predicted_class}")
        else:
            st.warning(f"**Abstained** — recommend human review (model's top guess: {pred.predicted_class})")
        st.metric("Calibrated confidence", f"{pred.calibrated_confidence:.3f}",
                  delta=f"uncalibrated {pred.raw_confidence:.3f}", delta_color="off")
        st.metric("Predictive entropy (nats, max ln 10 ≈ 2.303)", f"{pred.entropy:.3f}")
        st.caption(f"Temperature T = {pred.temperature:.3f} · acceptance threshold = {pred.threshold:.3f} "
                   "(chosen on validation data)")
    st.bar_chart(pd.DataFrame(pred.top5, columns=["class", "probability"]).set_index("class"))


def page_comparison() -> None:
    st.title("Model comparison")
    st.markdown(RESULT_BADGE)
    summary = load_summary()
    if not summary:
        st.info(NO_RESULTS)
        return
    rows = []
    for model, s in summary.items():
        m, info = s["metrics"], s.get("model_info", {})

        def fmt(k: str) -> str:
            v = m[k]
            return f"{v['mean']:.4f}" + ("" if np.isnan(v["std"]) else f" ± {v['std']:.4f}")

        rows.append({
            "Model": model, "Seeds": len(s["seeds"]), "Accuracy": fmt("accuracy"), "Macro F1": fmt("macro_f1"),
            "ECE (uncal.)": fmt("ece_uncalibrated"), "ECE (temp. scaled)": fmt("ece_calibrated"),
            "Latency ms": f"{info.get('latency_ms_median', float('nan')):.2f}",
            "Latency device": info.get("latency_device", ""),
            "Parameters": f"{info.get('parameters', 0):,}", "Size MB": info.get("model_size_mb", ""),
        })
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    st.caption("Mean ± sample standard deviation across independent training seeds, CIFAR-10 official test set. "
               "Latency is single-image median and depends on hardware.")


def page_calibration(runs: list[RunFiles]) -> None:
    st.title("Calibration laboratory")
    st.markdown(RESULT_BADGE)
    run = pick_run(runs, "cal_run")
    if run is None:
        return
    post = load_posthoc(run)
    if post is None:
        st.info(NO_RESULTS)
        return
    c = post["calibration"]
    df = pd.DataFrame({"Uncalibrated": c["uncalibrated"], "Temperature scaled": c["temperature_scaled"]}).T
    st.dataframe(df[["ece", "mce", "nll", "brier"]].style.format("{:.4f}"), use_container_width=True)
    b = c["ece_reduction_bootstrap"]
    st.caption(f"T = {post['temperature']:.3f} (fitted on the calibration split). ECE reduction "
               f"{b['estimate']:.4f}, {int((1 - b['alpha']) * 100)}% paired bootstrap CI "
               f"[{b['ci_low']:.4f}, {b['ci_high']:.4f}].")
    show_figure(run.model, "reliability_diagram.png", "Reliability diagram, CIFAR-10 test set")

    if run.logits is not None:
        st.markdown("---")
        st.markdown(DEMO_BADGE + " Explore how ECE on the saved test logits changes with the temperature.")
        from src.calibration.metrics import expected_calibration_error
        from src.uncertainty.scores import softmax

        with np.load(run.logits) as f:
            logits, labels = f["test_logits"], f["test_labels"]
        t = st.slider("Temperature T", 0.25, 5.0, float(round(post["temperature"], 2)), 0.05)
        st.metric("Test ECE at this T", f"{expected_calibration_error(softmax(logits, t), labels):.4f}")
        st.caption("Choosing T by looking at test ECE would be test-set leakage; the reported T comes "
                   "from the calibration split.")


def page_robustness(runs: list[RunFiles]) -> None:
    st.title("Robustness laboratory")
    tab_res, tab_demo = st.tabs(["Experimental results", "Try a corruption"])
    with tab_res:
        st.markdown(RESULT_BADGE)
        run = pick_run(runs, "rob_run")
        if run is not None:
            for name, cap in (("robustness_accuracy.png", "Accuracy vs severity"),
                              ("robustness_ece.png", "Calibration error vs severity"),
                              ("robustness_mean_entropy.png", "Uncertainty vs severity"),
                              ("robustness_selective_risk.png", "Selective risk vs severity")):
                show_figure(run.model, name, cap)
    with tab_demo:
        st.markdown(DEMO_BADGE)
        run = pick_run(runs, "rob_demo_run")
        img = get_image("rob_upload")
        if run is None or img is None:
            return
        kind = st.selectbox("Corruption", ["gaussian_noise", "gaussian_blur", "brightness", "contrast"])
        ranges = {"gaussian_noise": (0.0, 0.3, 0.05), "gaussian_blur": (0.0, 2.0, 0.6),
                  "brightness": (-0.5, 0.5, 0.2), "contrast": (0.05, 1.0, 0.5)}
        lo, hi, default = ranges[kind]
        value = st.slider("Strength", lo, hi, default)
        corrupted = apply_custom(img, kind, value, seed=0)
        predictor = get_predictor(str(run.checkpoint), str(run.posthoc) if run.posthoc else None)
        cols = st.columns(2)
        for col, (title, im) in zip(cols, (("Original", img), ("Corrupted", corrupted))):
            p = predictor.predict(im, explain=False)
            col.image(im, caption=title, use_container_width=True)
            col.write(f"**{p.predicted_class}** · confidence {p.calibrated_confidence:.3f} · "
                      f"entropy {p.entropy:.3f} · {'accepted' if p.accepted else 'abstained'}")


def page_uncertainty(runs: list[RunFiles]) -> None:
    st.title("Uncertainty laboratory")
    st.markdown(RESULT_BADGE)
    run = pick_run(runs, "unc_run")
    if run is None:
        return
    post = load_posthoc(run)
    if post is None:
        st.info(NO_RESULTS)
        return
    st.subheader("Selective prediction (threshold chosen on validation data)")
    sel = pd.DataFrame(post["selective"]).T[
        ["threshold", "test_coverage", "test_selective_risk", "test_selective_accuracy", "test_aurc"]]
    st.dataframe(sel.astype(float).style.format("{:.4f}"), use_container_width=True)
    show_figure(run.model, "risk_coverage.png", "Risk-coverage curves, CIFAR-10 test")
    show_figure(run.model, "confidence_hist.png", "Confidence of correct vs incorrect predictions")
    st.subheader("Out-of-distribution detection: CIFAR-10 test (ID) vs SVHN test (OOD)")
    ood = pd.DataFrame(post["ood"]).T[["auroc", "aupr_out", "fpr_at_95_tpr"]]
    st.dataframe(ood.astype(float).style.format("{:.4f}"), use_container_width=True)
    st.caption("Convention: OOD is the positive class; higher score means more likely OOD.")
    show_figure(run.model, "ood_roc.png", "OOD ROC curves")


def page_findings() -> None:
    st.title("Research findings")
    summary_md = ROOT / "results" / "summary.md"
    if summary_md.is_file():
        st.markdown(RESULT_BADGE)
        st.markdown(summary_md.read_text(encoding="utf-8"))
    else:
        st.info(NO_RESULTS)
    st.markdown("""
### Methodology and reproducibility
* Protocol: `docs/RESEARCH_PROTOCOL.md` (written before final experiments).
* Splits: stratified 80/10/10 of the official CIFAR-10 training set (train / validation / calibration),
  seed 2024, fingerprint logged with every run. The official test set is used only for final evaluation.
* Every run logs its config, software environment, git commit and per-epoch history in `experiments/`.
* Reproduce: `python scripts/train.py --config configs/<model>.yaml`, then `evaluate.py`, then `analyze.py`.

### Known limitations
See the *Limitations* section of the README and `docs/RESEARCH_PROTOCOL.md` (threats to validity).
""")


PAGES = {
    "Overview": lambda r: page_overview(),
    "Image prediction": page_prediction,
    "Model comparison": lambda r: page_comparison(),
    "Calibration laboratory": page_calibration,
    "Robustness laboratory": page_robustness,
    "Uncertainty laboratory": page_uncertainty,
    "Research findings": lambda r: page_findings(),
}


def main() -> None:
    st.sidebar.title("VeriVision AI")
    choice = st.sidebar.radio("Page", list(PAGES))
    st.sidebar.caption("🟦 experimental result · 🟧 interactive demonstration")
    PAGES[choice](discover_runs())


main()
