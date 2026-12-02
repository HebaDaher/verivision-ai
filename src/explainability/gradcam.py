"""Grad-CAM (Selvaraju et al., 2017).

For target class c and feature maps A^k of a chosen convolutional layer:

    alpha_k^c = (1 / Z) * sum_{i,j} d y^c / d A^k_{ij}      (global-average-pooled gradients)
    L^c       = ReLU( sum_k alpha_k^c * A^k )                (weighted combination)

The map is upsampled to the input size and scaled to [0, 1]. It shows which
regions most increased the class score *for this model*; it is not evidence
that the model reasoned correctly or causally.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


class GradCAM:
    def __init__(self, model: nn.Module, target_layer: nn.Module) -> None:
        self.model = model
        self.target_layer = target_layer
        self._activations: torch.Tensor | None = None
        self._gradients: torch.Tensor | None = None
        # A tensor hook on the layer output is used instead of a module backward
        # hook, which is fragile with the in-place ReLUs inside ResNet blocks.
        self._handles = [target_layer.register_forward_hook(self._save_activation)]

    def _save_activation(self, module: nn.Module, inp: tuple, out: torch.Tensor) -> None:
        self._activations = out.detach()
        if out.requires_grad:
            out.register_hook(self._save_gradient)

    def _save_gradient(self, grad: torch.Tensor) -> None:
        self._gradients = grad.detach()

    def remove_hooks(self) -> None:
        for h in self._handles:
            h.remove()

    def __enter__(self) -> "GradCAM":
        return self

    def __exit__(self, *exc: object) -> None:
        self.remove_hooks()

    def __call__(self, x: torch.Tensor, class_idx: int | None = None) -> tuple[np.ndarray, int]:
        """Compute the heatmap for a single image tensor of shape (1, C, H, W).

        Returns (heatmap of shape (H, W) in [0, 1], class index explained).
        """
        if x.ndim != 4 or x.shape[0] != 1:
            raise ValueError("GradCAM expects a single image with shape (1, C, H, W)")
        self.model.eval()
        x = x.clone().requires_grad_(True)
        logits = self.model(x)
        if class_idx is None:
            class_idx = int(logits.argmax(dim=1).item())
        self.model.zero_grad(set_to_none=True)
        logits[0, class_idx].backward()

        assert self._activations is not None and self._gradients is not None
        weights = self._gradients.mean(dim=(2, 3), keepdim=True)          # alpha_k^c
        cam = F.relu((weights * self._activations).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)
        cam = cam[0, 0]
        cam = cam - cam.min()
        if cam.max() > 0:
            cam = cam / cam.max()
        return cam.cpu().numpy(), class_idx


def overlay_heatmap(image: np.ndarray, heatmap: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """Blend a [0, 1] heatmap (H, W) onto a uint8 RGB image (H, W, 3)."""
    import matplotlib

    if image.shape[:2] != heatmap.shape:
        raise ValueError("image and heatmap must share height and width")
    colored = matplotlib.colormaps["jet"](heatmap)[..., :3]
    blended = (1 - alpha) * image.astype(np.float64) / 255.0 + alpha * colored
    return (np.clip(blended, 0, 1) * 255).round().astype(np.uint8)
