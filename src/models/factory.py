"""Model construction, Grad-CAM layer lookup and safe checkpoint I/O.

ResNet-18 (Model B) adaptation for CIFAR-10
-------------------------------------------
torchvision's ResNet-18 was designed for 224x224 ImageNet images: a 7x7 stride-2
stem followed by max pooling shrinks a 32x32 input to 8x8 before the first
residual stage. Two documented options are supported:

* ``cifar_stem: true`` (default): replace the stem with a 3x3 stride-1 conv and
  remove the max-pool, keeping 32x32 inputs. The new stem conv is randomly
  initialised; every other layer keeps its ImageNet weights.
* ``cifar_stem: false``: keep the original architecture and resize inputs
  (e.g. to 224), which preserves all pretrained weights but costs far more compute.

In both cases the final fully connected layer is replaced by a 10-way layer.

MobileNetV3-Small (Model C)
---------------------------
Keeps its ImageNet weights and architecture; inputs are resized (default 96x96)
and normalised with ImageNet statistics. The last classifier layer is replaced.
These differences from Model A are unavoidable and are reported with results.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import nn

from src.models.custom_cnn import CustomCNN

MODEL_NAMES = ("custom_cnn", "resnet18", "mobilenet_v3_small")


def build_model(name: str, num_classes: int = 10, pretrained: bool = True, **kwargs: Any) -> nn.Module:
    if name == "custom_cnn":
        return CustomCNN(num_classes=num_classes, **kwargs)

    if name == "resnet18":
        from torchvision.models import ResNet18_Weights, resnet18

        weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        model = resnet18(weights=weights)
        if kwargs.get("cifar_stem", True):
            model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
            model.maxpool = nn.Identity()
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        return model

    if name == "mobilenet_v3_small":
        from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

        weights = MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
        model = mobilenet_v3_small(weights=weights)
        last = model.classifier[-1]
        model.classifier[-1] = nn.Linear(last.in_features, num_classes)
        return model

    raise ValueError(f"Unknown model {name!r}; choose from {MODEL_NAMES}")


def gradcam_target_layer(model: nn.Module, name: str) -> nn.Module:
    if name == "custom_cnn":
        return model.gradcam_layer  # type: ignore[return-value]
    if name == "resnet18":
        return model.layer4[-1]  # type: ignore[index]
    if name == "mobilenet_v3_small":
        return model.features[-1]  # type: ignore[index]
    raise ValueError(f"No Grad-CAM layer registered for {name!r}")


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def model_size_mb(model: nn.Module) -> float:
    """Size of parameters plus buffers in megabytes (float32 storage)."""
    n_bytes = sum(t.numel() * t.element_size() for t in list(model.parameters()) + list(model.buffers()))
    return n_bytes / (1024**2)


def save_checkpoint(path: str | Path, model: nn.Module, metadata: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state": model.state_dict(), "metadata": metadata}, path)


def load_checkpoint(path: str | Path, device: str | torch.device = "cpu") -> tuple[nn.Module, dict[str, Any]]:
    """Rebuild a model from a checkpoint written by :func:`save_checkpoint`.

    Uses ``weights_only=True`` so that loading cannot execute arbitrary pickled
    code. Only load checkpoints you trained yourself or obtained from a trusted
    source.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found: {path}. Train a model first (see README) or download trusted weights."
        )
    ckpt = torch.load(path, map_location=device, weights_only=True)
    if "model_state" not in ckpt or "metadata" not in ckpt:
        raise ValueError(f"{path} is not a VeriVision checkpoint")
    meta = ckpt["metadata"]
    model = build_model(
        meta["model_name"], num_classes=meta.get("num_classes", 10), pretrained=False,
        **meta.get("model_kwargs", {}),
    )
    model.load_state_dict(ckpt["model_state"])
    model.to(device).eval()
    return model, meta
