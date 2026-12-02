"""Training loop with validation, LR scheduling, early stopping and checkpointing."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
from torch import nn

from src.models.factory import save_checkpoint
from src.utils.tracking import ExperimentTracker


@dataclass
class EarlyStopping:
    """Stop when the monitored validation loss has not improved for ``patience`` epochs."""

    patience: int = 10
    min_delta: float = 0.0
    best: float = math.inf
    bad_epochs: int = 0

    def step(self, value: float) -> bool:
        """Record ``value``; return True if this is a new best."""
        if value < self.best - self.min_delta:
            self.best = value
            self.bad_epochs = 0
            return True
        self.bad_epochs += 1
        return False

    @property
    def should_stop(self) -> bool:
        return self.bad_epochs >= self.patience


@dataclass
class TrainConfig:
    epochs: int = 60
    optimizer: str = "sgd"
    lr: float = 0.05
    momentum: float = 0.9
    weight_decay: float = 5e-4
    scheduler: str = "cosine"
    label_smoothing: float = 0.0
    patience: int = 15
    max_batches_per_epoch: int | None = None  # smoke tests only
    extra: dict[str, Any] = field(default_factory=dict)


def build_optimizer(model: nn.Module, cfg: TrainConfig) -> torch.optim.Optimizer:
    if cfg.optimizer == "sgd":
        return torch.optim.SGD(
            model.parameters(), lr=cfg.lr, momentum=cfg.momentum,
            weight_decay=cfg.weight_decay, nesterov=True,
        )
    if cfg.optimizer == "adamw":
        return torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    raise ValueError(f"Unknown optimizer {cfg.optimizer!r}")


def build_scheduler(optimizer: torch.optim.Optimizer, cfg: TrainConfig) -> Any:
    if cfg.scheduler == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs)
    if cfg.scheduler == "step":
        return torch.optim.lr_scheduler.StepLR(optimizer, step_size=max(cfg.epochs // 3, 1), gamma=0.1)
    if cfg.scheduler == "none":
        return None
    raise ValueError(f"Unknown scheduler {cfg.scheduler!r}")


def _run_epoch(
    model: nn.Module,
    loader: Any,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
    max_batches: int | None = None,
) -> dict[str, float]:
    training = optimizer is not None
    model.train(training)
    total_loss, total_correct, total = 0.0, 0, 0
    with torch.set_grad_enabled(training):
        for i, (x, y) in enumerate(loader):
            if max_batches is not None and i >= max_batches:
                break
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            logits = model(x)
            loss = criterion(logits, y)
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * y.size(0)
            total_correct += (logits.argmax(1) == y).sum().item()
            total += y.size(0)
    if total == 0:
        raise RuntimeError("Loader produced no batches")
    return {"loss": total_loss / total, "accuracy": total_correct / total}


def fit(
    model: nn.Module,
    train_loader: Any,
    val_loader: Any,
    cfg: TrainConfig,
    device: torch.device,
    checkpoint_path: str | Path,
    tracker: ExperimentTracker,
    checkpoint_metadata: dict[str, Any],
) -> dict[str, Any]:
    """Train ``model``; keep the checkpoint with the lowest validation loss.

    Returns a summary of the best epoch. The test set is never seen here.
    """
    model.to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=cfg.label_smoothing)
    optimizer = build_optimizer(model, cfg)
    scheduler = build_scheduler(optimizer, cfg)
    stopper = EarlyStopping(patience=cfg.patience)
    best: dict[str, Any] = {}

    for epoch in range(1, cfg.epochs + 1):
        t0 = time.time()
        train_m = _run_epoch(model, train_loader, criterion, device, optimizer, cfg.max_batches_per_epoch)
        val_m = _run_epoch(model, val_loader, criterion, device, None, cfg.max_batches_per_epoch)
        lr = optimizer.param_groups[0]["lr"]
        if scheduler is not None:
            scheduler.step()

        row = {
            "epoch": epoch,
            "train_loss": train_m["loss"],
            "train_accuracy": train_m["accuracy"],
            "val_loss": val_m["loss"],
            "val_accuracy": val_m["accuracy"],
            "lr": lr,
            "epoch_seconds": round(time.time() - t0, 2),
        }
        tracker.log_epoch(row)
        print(
            f"epoch {epoch:3d} | train loss {train_m['loss']:.4f} acc {train_m['accuracy']:.4f} | "
            f"val loss {val_m['loss']:.4f} acc {val_m['accuracy']:.4f} | lr {lr:.5f}",
            flush=True,
        )

        if stopper.step(val_m["loss"]):
            best = {"best_epoch": epoch, "best_val_loss": val_m["loss"], "best_val_accuracy": val_m["accuracy"]}
            save_checkpoint(checkpoint_path, model, {**checkpoint_metadata, **best})
        if stopper.should_stop:
            print(f"Early stopping after epoch {epoch} (no val-loss improvement for {cfg.patience} epochs)")
            break

    best["epochs_run"] = epoch
    return best
