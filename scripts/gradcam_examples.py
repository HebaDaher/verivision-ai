"""Make a Grad-CAM figure with correct, incorrect and abstained (uncertain) test examples.

Usage:
    python scripts/gradcam_examples.py --config configs/resnet18.yaml --seed 0
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from _common import base_parser, resolve, run_dir  # noqa: E402

from src.data.datasets import CIFAR10_CLASSES, load_cifar10  # noqa: E402
from src.explainability.gradcam import overlay_heatmap  # noqa: E402
from src.inference import Predictor  # noqa: E402
from src.utils.reproducibility import get_device  # noqa: E402


def main() -> None:
    p = base_parser(__doc__)
    p.add_argument("--per-group", type=int, default=3)
    p.add_argument("--results-dir", default="results")
    args = p.parse_args()
    cfg, seeds = resolve(args)
    run = run_dir(cfg, seeds[0])
    predictor = Predictor(run / "best.pt", run / "posthoc.json", str(get_device(cfg.get("device", "auto"))))
    test = load_cifar10(cfg["data"]["data_dir"], train=False, transform=None)

    groups: dict[str, list] = {"Correct, accepted": [], "Incorrect": [], "Abstained (uncertain)": []}
    rng = np.random.default_rng(0)
    for idx in rng.permutation(len(test.data)):
        img, label = test.data[idx], test.targets[idx]
        pred = predictor.predict(img, explain=False)
        correct = pred.predicted_class == CIFAR10_CLASSES[label]
        key = "Abstained (uncertain)" if not pred.accepted else ("Correct, accepted" if correct else "Incorrect")
        if len(groups[key]) < args.per_group:
            groups[key].append((img, label, predictor.predict(img, explain=True)))
        if all(len(v) >= args.per_group for v in groups.values()):
            break

    n = args.per_group
    fig, axes = plt.subplots(3, 2 * n, figsize=(2.0 * 2 * n, 6.6))
    for r, (title, items) in enumerate(groups.items()):
        for c in range(n):
            ax_img, ax_cam = axes[r, 2 * c], axes[r, 2 * c + 1]
            for ax in (ax_img, ax_cam):
                ax.axis("off")
            if c >= len(items):
                continue
            img, label, pred = items[c]
            ax_img.imshow(img)
            ax_img.set_title(f"true: {CIFAR10_CLASSES[label]}", fontsize=8)
            ax_cam.imshow(overlay_heatmap(img, pred.heatmap))
            ax_cam.set_title(f"pred: {pred.predicted_class}\nconf {pred.calibrated_confidence:.2f}", fontsize=8)
        axes[r, 0].text(-0.15, 0.5, title, transform=axes[r, 0].transAxes, rotation=90,
                        va="center", ha="right", fontsize=9)
    fig.suptitle(f"Grad-CAM, {cfg['model']['name']} (CIFAR-10 test). Heatmaps show influential regions, "
                 "not proof of correct reasoning.", fontsize=9)
    fig.tight_layout()
    out = Path(args.results_dir) / "figures" / cfg["model"]["name"] / "gradcam_examples.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200, bbox_inches="tight")
    print("Saved", out)


if __name__ == "__main__":
    main()
