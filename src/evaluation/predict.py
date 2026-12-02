"""Collect logits from a trained model so all post-hoc analysis can run on arrays."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import torch
from torch import nn


@torch.no_grad()
def collect_logits(model: nn.Module, loader: Any, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    """Run the model in eval mode over ``loader``; return (logits, labels) as arrays."""
    model.eval()
    all_logits, all_labels = [], []
    for x, y in loader:
        all_logits.append(model(x.to(device)).float().cpu())
        all_labels.append(torch.as_tensor(y))
    return torch.cat(all_logits).numpy(), torch.cat(all_labels).numpy()


@torch.no_grad()
def measure_latency(
    model: nn.Module, input_shape: tuple[int, ...], device: torch.device, n_warmup: int = 10, n_runs: int = 50
) -> dict[str, float]:
    """Median single-image latency in milliseconds on ``device``.

    Latency depends on hardware, so it is always reported with the device name.
    """
    model.eval()
    x = torch.randn(1, *input_shape, device=device)
    for _ in range(n_warmup):
        model(x)
    times = []
    for _ in range(n_runs):
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000)
    return {"latency_ms_median": float(np.median(times)), "latency_ms_p90": float(np.percentile(times, 90))}
