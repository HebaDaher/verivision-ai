"""Safe validation of user-uploaded images for the dashboard.

Uploaded files are only ever decoded as images by Pillow; they are never
executed or written to disk.
"""

from __future__ import annotations

import io

import numpy as np
from PIL import Image, UnidentifiedImageError

ALLOWED_FORMATS = {"PNG", "JPEG", "BMP", "WEBP"}
MAX_FILE_BYTES = 5 * 1024 * 1024       # 5 MB
MAX_PIXELS = 4096 * 4096                # guards against decompression bombs
MIN_SIDE = 8


class InvalidImageError(ValueError):
    """Raised when an upload is not an acceptable image."""


def load_uploaded_image(data: bytes) -> Image.Image:
    """Validate raw upload bytes and return an RGB PIL image."""
    if not data:
        raise InvalidImageError("The file is empty.")
    if len(data) > MAX_FILE_BYTES:
        raise InvalidImageError(f"File is larger than {MAX_FILE_BYTES // (1024 * 1024)} MB.")
    try:
        with Image.open(io.BytesIO(data)) as probe:
            fmt = probe.format
            width, height = probe.size
            probe.verify()  # integrity check without full decode
    except (UnidentifiedImageError, OSError, SyntaxError) as exc:
        raise InvalidImageError("The file is not a readable image.") from exc
    if fmt not in ALLOWED_FORMATS:
        raise InvalidImageError(f"Unsupported format {fmt}; use one of {sorted(ALLOWED_FORMATS)}.")
    if width * height > MAX_PIXELS:
        raise InvalidImageError("Image dimensions are too large.")
    if min(width, height) < MIN_SIDE:
        raise InvalidImageError(f"Image must be at least {MIN_SIDE}x{MIN_SIDE} pixels.")
    # verify() leaves the image unusable, so reopen for decoding.
    img = Image.open(io.BytesIO(data))
    img.load()
    return img.convert("RGB")


def to_cifar_array(img: Image.Image, size: int = 32) -> np.ndarray:
    """Center-crop to square and resize to ``size`` x ``size``; return uint8 (H, W, 3)."""
    w, h = img.size
    side = min(w, h)
    left, top = (w - side) // 2, (h - side) // 2
    img = img.crop((left, top, left + side, top + side)).resize((size, size), Image.BICUBIC)
    return np.asarray(img, dtype=np.uint8)
