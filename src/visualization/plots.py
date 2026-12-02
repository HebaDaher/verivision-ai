"""Publication-style figures. Every function draws only the data it is given.

Each figure gets a title, labelled axes with units where they apply, a legend
when there is more than one series, and an optional ``context`` subtitle (e.g.
"ResNet-18, CIFAR-10 test, 3 seeds") so the figure is interpretable on its own.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from src.calibration.metrics import ReliabilityBins  # noqa: E402

PALETTE = ["#2a6fdb", "#e0663a", "#2a9d6f", "#8e5bd0", "#c9a227", "#6b7280"]

plt.rcParams.update({
    "figure.dpi": 120, "savefig.dpi": 200, "font.size": 10, "axes.titlesize": 11,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25,
})


def _finish(fig: plt.Figure, ax: plt.Axes, title: str, context: str | None, path: str | Path | None) -> plt.Figure:
    ax.set_title(title if not context else f"{title}\n{context}")
    fig.tight_layout()
    if path is not None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, bbox_inches="tight")
    return fig


def training_curves(history: dict[str, Sequence[float]], metric: str, context: str | None = None,
                    path: str | Path | None = None) -> plt.Figure:
    """``metric`` is 'loss' or 'accuracy'; history needs train_<metric> and val_<metric>."""
    fig, ax = plt.subplots(figsize=(5.5, 3.8))
    epochs = history["epoch"]
    ax.plot(epochs, history[f"train_{metric}"], label="Training", color=PALETTE[0])
    ax.plot(epochs, history[f"val_{metric}"], label="Validation", color=PALETTE[1])
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Cross-entropy loss (nats)" if metric == "loss" else "Accuracy (fraction)")
    ax.legend()
    return _finish(fig, ax, f"Training and validation {metric}", context, path)


def reliability_diagram(bins_by_label: dict[str, ReliabilityBins], context: str | None = None,
                        path: str | Path | None = None) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(4.8, 4.8))
    ax.plot([0, 1], [0, 1], "--", color="#9ca3af", label="Perfect calibration")
    for i, (label, b) in enumerate(bins_by_label.items()):
        centers = (b.edges[:-1] + b.edges[1:]) / 2
        mask = b.counts > 0
        ax.plot(centers[mask], b.accuracy[mask], "o-", color=PALETTE[i % len(PALETTE)], label=label, ms=4)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Confidence (max softmax probability)")
    ax.set_ylabel("Observed accuracy in bin")
    ax.legend(loc="upper left")
    return _finish(fig, ax, "Reliability diagram", context, path)


def risk_coverage(curves: dict[str, tuple[np.ndarray, np.ndarray]], context: str | None = None,
                  path: str | Path | None = None) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(5.5, 3.8))
    for i, (label, (cov, risk)) in enumerate(curves.items()):
        ax.plot(cov, risk, label=label, color=PALETTE[i % len(PALETTE)])
    ax.set_xlabel("Coverage (fraction of inputs accepted)")
    ax.set_ylabel("Selective risk (error rate on accepted)")
    ax.set_xlim(0, 1)
    ax.legend()
    return _finish(fig, ax, "Risk-coverage curves", context, path)


def roc_curves(curves: dict[str, tuple[np.ndarray, np.ndarray]], context: str | None = None,
               path: str | Path | None = None) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(4.8, 4.8))
    ax.plot([0, 1], [0, 1], "--", color="#9ca3af", label="Chance")
    for i, (label, (fpr, tpr)) in enumerate(curves.items()):
        ax.plot(fpr, tpr, label=label, color=PALETTE[i % len(PALETTE)])
    ax.axhline(0.95, color="#9ca3af", lw=0.8, ls=":")
    ax.set_xlabel("False positive rate (ID flagged as OOD)")
    ax.set_ylabel("True positive rate (OOD detected)")
    ax.legend(loc="lower right")
    return _finish(fig, ax, "OOD detection ROC (positive = OOD)", context, path)


def robustness_curves(results: dict[str, Sequence[float]], ylabel: str, title: str,
                      context: str | None = None, path: str | Path | None = None) -> plt.Figure:
    """``results`` maps a series label to a value per severity 0..5."""
    fig, ax = plt.subplots(figsize=(5.5, 3.8))
    for i, (label, values) in enumerate(results.items()):
        ax.plot(range(len(values)), values, "o-", label=label, color=PALETTE[i % len(PALETTE)], ms=4)
    ax.set_xlabel("Corruption severity (0 = clean)")
    ax.set_ylabel(ylabel)
    ax.legend()
    return _finish(fig, ax, title, context, path)


def confusion_matrix_plot(cm: np.ndarray, class_names: Sequence[str], context: str | None = None,
                          path: str | Path | None = None) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(6.2, 5.4))
    norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(class_names)), class_names, rotation=45, ha="right")
    ax.set_yticks(range(len(class_names)), class_names)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.grid(False)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, f"{norm[i, j]:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if norm[i, j] > 0.5 else "black")
    fig.colorbar(im, ax=ax, label="Fraction of true class")
    return _finish(fig, ax, "Confusion matrix (row-normalised)", context, path)


def confidence_histogram(confidence: np.ndarray, correct: np.ndarray, context: str | None = None,
                         path: str | Path | None = None) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(5.5, 3.8))
    bins = np.linspace(0, 1, 31)
    correct = np.asarray(correct, dtype=bool)
    ax.hist(confidence[correct], bins=bins, alpha=0.65, density=True, label="Correct", color=PALETTE[0])
    ax.hist(confidence[~correct], bins=bins, alpha=0.65, density=True, label="Incorrect", color=PALETTE[1])
    ax.set_xlabel("Confidence (max softmax probability)")
    ax.set_ylabel("Density")
    ax.legend()
    return _finish(fig, ax, "Confidence: correct vs incorrect predictions", context, path)


def model_comparison_bars(values: dict[str, tuple[float, float]], ylabel: str, title: str,
                          context: str | None = None, path: str | Path | None = None) -> plt.Figure:
    """``values`` maps model name to (mean, std); std may be nan for single runs."""
    fig, ax = plt.subplots(figsize=(5.5, 3.8))
    names = list(values)
    means = [values[n][0] for n in names]
    stds = [0 if np.isnan(values[n][1]) else values[n][1] for n in names]
    ax.bar(names, means, yerr=stds, capsize=4, color=PALETTE[: len(names)])
    ax.set_ylabel(ylabel)
    return _finish(fig, ax, title, context, path)
