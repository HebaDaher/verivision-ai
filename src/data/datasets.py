"""Dataset loading and preprocessing for CIFAR-10 (in-distribution) and SVHN (OOD).

Datasets are downloaded by torchvision into ``data_dir`` and never committed to
the repository. Preprocessing is defined per model because pretrained ImageNet
models expect ImageNet normalisation (and optionally a larger input size),
whereas the custom CNN is trained from scratch on 32x32 inputs.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

CIFAR10_CLASSES: tuple[str, ...] = (
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
)

# Per-channel statistics. CIFAR-10 values are the commonly used training-set
# statistics; ImageNet values are the ones used by torchvision pretrained weights.
CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2470, 0.2435, 0.2616)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@dataclass(frozen=True)
class Preprocessing:
    """Everything needed to turn a raw RGB image into a model input."""

    image_size: int
    mean: tuple[float, float, float]
    std: tuple[float, float, float]


def preprocessing_for(normalization: str, image_size: int) -> Preprocessing:
    if normalization == "cifar10":
        return Preprocessing(image_size, CIFAR10_MEAN, CIFAR10_STD)
    if normalization == "imagenet":
        return Preprocessing(image_size, IMAGENET_MEAN, IMAGENET_STD)
    raise ValueError(f"Unknown normalization {normalization!r} (use 'cifar10' or 'imagenet')")


def build_transforms(prep: Preprocessing, train: bool, augment: bool = True) -> Any:
    """Torchvision transform pipeline. Augmentation is applied to training data only."""
    from torchvision import transforms as T

    ops: list[Any] = []
    if train and augment:
        ops += [T.RandomCrop(32, padding=4), T.RandomHorizontalFlip()]
    if prep.image_size != 32:
        ops.append(T.Resize(prep.image_size, antialias=True))
    ops += [T.ToTensor(), T.Normalize(prep.mean, prep.std)]
    return T.Compose(ops)


def load_cifar10(data_dir: str | Path, train: bool, transform: Any = None, download: bool = True) -> Any:
    from torchvision.datasets import CIFAR10

    return CIFAR10(root=str(data_dir), train=train, transform=transform, download=download)


def load_svhn(data_dir: str | Path, transform: Any = None, download: bool = True) -> Any:
    """SVHN *test* split, used purely as out-of-distribution evaluation data."""
    from torchvision.datasets import SVHN

    return SVHN(root=str(data_dir), split="test", transform=transform, download=download)


def cifar10_labels(data_dir: str | Path, download: bool = True) -> np.ndarray:
    """Labels of the official CIFAR-10 training set (no image decoding needed)."""
    ds = load_cifar10(data_dir, train=True, transform=None, download=download)
    return np.asarray(ds.targets, dtype=int)


class ArrayDataset:
    """Wraps a uint8 image array (N, H, W, 3) and labels as a torch-style dataset.

    Used for corrupted images, which are generated as arrays.
    """

    def __init__(self, images: np.ndarray, labels: np.ndarray, transform: Any = None) -> None:
        if images.ndim != 4 or images.shape[-1] != 3:
            raise ValueError("images must have shape (N, H, W, 3)")
        if len(images) != len(labels):
            raise ValueError("images and labels must have the same length")
        self.images = images
        self.labels = np.asarray(labels, dtype=int)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int) -> tuple[Any, int]:
        from PIL import Image

        img = Image.fromarray(self.images[idx])
        if self.transform is not None:
            img = self.transform(img)
        return img, int(self.labels[idx])


def make_loader(dataset: Any, batch_size: int, shuffle: bool, num_workers: int = 2, seed: int = 0) -> Any:
    import torch
    from torch.utils.data import DataLoader

    from src.utils.reproducibility import seed_worker

    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        worker_init_fn=seed_worker,
        generator=generator,
    )
