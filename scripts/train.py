"""Train a model on the CIFAR-10 training split, early-stopping on validation loss.

Usage:
    python scripts/train.py --config configs/resnet18.yaml            # all seeds in config
    python scripts/train.py --config configs/smoke.yaml               # quick pipeline check
    python scripts/train.py --config configs/custom_cnn.yaml --seed 1 --set training.epochs=30
"""

from __future__ import annotations

from _common import base_parser, resolve, run_dir, run_name

from src.data.datasets import make_loader
from src.data.pipeline import build_datasets
from src.models.factory import build_model, count_parameters, model_size_mb
from src.training.trainer import TrainConfig, fit
from src.utils.reproducibility import environment_info, get_device, set_seed
from src.utils.tracking import ExperimentTracker


def train_one(cfg: dict, seed: int) -> None:
    set_seed(seed)
    device = get_device(cfg.get("device", "auto"))
    data = build_datasets(cfg, seed)
    t, m, d = cfg["training"], cfg["model"], cfg["data"]

    train_loader = make_loader(data["train"], t["batch_size"], shuffle=True, num_workers=d["num_workers"], seed=seed)
    val_loader = make_loader(data["val"], cfg["evaluation"]["batch_size"], shuffle=False, num_workers=d["num_workers"])

    model = build_model(m["name"], num_classes=10, pretrained=m.get("pretrained", False), **m.get("kwargs", {}))
    tracker = ExperimentTracker(cfg["output_dir"], run_name(cfg, seed))
    env = environment_info()
    env["device"] = str(device)
    tracker.log_config({**cfg, "seed": seed, "splits_fingerprint": data["splits_fingerprint"]}, env)
    print(f"Training {m['name']} seed={seed} on {device} | params={count_parameters(model):,}")

    train_cfg = TrainConfig(**{k: t[k] for k in (
        "epochs", "optimizer", "lr", "momentum", "weight_decay", "scheduler",
        "label_smoothing", "patience", "max_batches_per_epoch")})
    metadata = {
        "model_name": m["name"],
        "num_classes": 10,
        "model_kwargs": m.get("kwargs", {}),
        "normalization": m["normalization"],
        "image_size": m["image_size"],
        "pretrained_init": bool(m.get("pretrained", False)),
        "seed": seed,
        "splits_fingerprint": data["splits_fingerprint"],
    }
    summary = fit(model, train_loader, val_loader, train_cfg, device,
                  run_dir(cfg, seed) / "best.pt", tracker, metadata)
    summary.update({"parameters": count_parameters(model), "model_size_mb": round(model_size_mb(model), 3)})
    tracker.log_final(summary)
    print("Done:", summary)


def main() -> None:
    args = base_parser(__doc__).parse_args()
    cfg, seeds = resolve(args)
    for seed in seeds:
        train_one(cfg, seed)


if __name__ == "__main__":
    main()
