"""Monte Carlo Dropout (Gal & Ghahramani, 2016).

At test time, dropout is kept *on* and the model is run T times. The spread of
the T predictions approximates model (epistemic) uncertainty. Batch
normalisation must stay in *eval* mode, otherwise its statistics would change
with each test batch and leak information between test examples.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from torch import nn


def enable_mc_dropout(model: nn.Module) -> int:
    """Put the model in eval mode, then switch only dropout layers back to train.

    Returns the number of dropout layers activated (0 means MC Dropout is not
    meaningful for this model).
    """
    model.eval()
    n = 0
    for m in model.modules():
        if isinstance(m, (nn.Dropout, nn.Dropout2d, nn.Dropout3d, nn.AlphaDropout)):
            m.train()
            n += 1
    return n


@torch.no_grad()
def mc_dropout_probs(
    model: nn.Module, loader: Any, device: torch.device, n_samples: int = 20, temperature: float = 1.0
) -> tuple[np.ndarray, np.ndarray]:
    """Return (probs of shape (T, N, K), labels) from T stochastic passes."""
    if enable_mc_dropout(model) == 0:
        raise ValueError("Model has no dropout layers; MC Dropout is not applicable.")
    per_pass: list[list[torch.Tensor]] = [[] for _ in range(n_samples)]
    labels = []
    for x, y in loader:
        x = x.to(device)
        for t in range(n_samples):
            per_pass[t].append(torch.softmax(model(x) / temperature, dim=1).cpu())
        labels.append(torch.as_tensor(y))
    model.eval()
    probs = torch.stack([torch.cat(p) for p in per_pass]).numpy()
    return probs, torch.cat(labels).numpy()
