"""Run a trained checkpoint over every evaluation set and store raw logits.

Writes ``experiments/<model>_seed<k>/logits.npz`` containing logits and labels for
validation, calibration, test, SVHN (OOD) and each corruption/severity, plus
optional MC Dropout probabilities, and ``model_info.json`` with parameter count,
size and latency. All analysis is then done on these arrays by analyze.py.

Usage:
    python scripts/evaluate.py --config configs/resnet18.yaml
"""

from __future__ import annotations

import numpy as np
import torch
from _common import base_parser, resolve, run_dir

from src.data.datasets import ArrayDataset, build_transforms, load_cifar10, make_loader
from src.data.pipeline import build_datasets, build_ood_dataset
from src.evaluation.predict import collect_logits, measure_latency
from src.models.factory import count_parameters, load_checkpoint, model_size_mb
from src.robustness.corruptions import corrupt
from src.uncertainty.mc_dropout import mc_dropout_probs
from src.utils.reproducibility import get_device, set_seed
from src.utils.tracking import save_json


def evaluate_one(cfg: dict, seed: int) -> None:
    set_seed(seed)
    device = get_device(cfg.get("device", "auto"))
    out_dir = run_dir(cfg, seed)
    model, meta = load_checkpoint(out_dir / "best.pt", device)
    ev, d = cfg["evaluation"], cfg["data"]
    bs, nw = ev["batch_size"], d["num_workers"]

    data = build_datasets(cfg, seed)
    prep = data["preprocessing"]
    arrays: dict[str, np.ndarray] = {}

    def run(name: str, dataset: object) -> None:
        logits, labels = collect_logits(model, make_loader(dataset, bs, shuffle=False, num_workers=nw), device)
        arrays[f"{name}_logits"], arrays[f"{name}_labels"] = logits, labels
        print(f"{name:28s} n={len(labels):6d} acc={np.mean(logits.argmax(1) == labels):.4f}")

    for split in ("val", "calibration", "test"):
        run(split, data[split])
    ood = build_ood_dataset(cfg, prep)
    run("svhn", ood)

    # Robustness: corrupt raw uint8 test images, then apply the normal eval transform.
    rob = ev["robustness"]
    raw_test = load_cifar10(d["data_dir"], train=False, transform=None)
    images, labels = raw_test.data, np.asarray(raw_test.targets)
    if rob.get("limit"):
        idx = np.random.default_rng(rob.get("seed", 0)).choice(len(images), rob["limit"], replace=False)
        images, labels = images[np.sort(idx)], labels[np.sort(idx)]
    eval_tf = build_transforms(prep, train=False)
    for name in rob["corruptions"]:
        for sev in rob["severities"]:
            corrupted = corrupt(images, name, sev, seed=rob.get("seed", 0))
            run(f"corrupt__{name}__{sev}", ArrayDataset(corrupted, labels, eval_tf))

    if ev["mc_dropout"]["enabled"]:
        n = ev["mc_dropout"]["n_samples"]
        for split, ds in (("test", data["test"]), ("svhn", ood)):
            probs, _ = mc_dropout_probs(model, make_loader(ds, bs, shuffle=False, num_workers=nw), device, n)
            arrays[f"mc_{split}_probs"] = probs.astype(np.float32)
            print(f"MC Dropout {split}: {n} passes")

    np.savez_compressed(out_dir / "logits.npz", **arrays)
    info = {
        "model_name": meta["model_name"],
        "parameters": count_parameters(model),
        "model_size_mb": round(model_size_mb(model), 3),
        "input_size": prep.image_size,
        "latency_device": str(device) + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""),
        **measure_latency(model, (3, prep.image_size, prep.image_size), device),
    }
    save_json(info, out_dir / "model_info.json")
    print("Saved", out_dir / "logits.npz")


def main() -> None:
    args = base_parser(__doc__).parse_args()
    cfg, seeds = resolve(args)
    for seed in seeds:
        evaluate_one(cfg, seed)


if __name__ == "__main__":
    main()
