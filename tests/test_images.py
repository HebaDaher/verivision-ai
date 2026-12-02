import io

import numpy as np
import pytest
from PIL import Image

from src.utils.images import MAX_FILE_BYTES, InvalidImageError, load_uploaded_image, to_cifar_array


def _png(w=40, h=30, mode="RGB"):
    buf = io.BytesIO()
    Image.new(mode, (w, h), color=128 if mode == "L" else (10, 200, 30)).save(buf, format="PNG")
    return buf.getvalue()


def test_valid_png_and_grayscale_converted():
    assert load_uploaded_image(_png()).mode == "RGB"
    assert load_uploaded_image(_png(mode="L")).mode == "RGB"


@pytest.mark.parametrize("data", [b"", b"not an image at all", b"%PDF-1.4 fake"])
def test_invalid_bytes_rejected(data):
    with pytest.raises(InvalidImageError):
        load_uploaded_image(data)


def test_too_large_file_rejected():
    with pytest.raises(InvalidImageError):
        load_uploaded_image(b"\x89PNG" + b"0" * (MAX_FILE_BYTES + 1))


def test_tiny_image_rejected():
    with pytest.raises(InvalidImageError):
        load_uploaded_image(_png(4, 4))


def test_unsupported_format_rejected():
    buf = io.BytesIO()
    Image.new("RGB", (20, 20)).save(buf, format="GIF")
    with pytest.raises(InvalidImageError):
        load_uploaded_image(buf.getvalue())


def test_to_cifar_array_shape():
    arr = to_cifar_array(load_uploaded_image(_png(80, 50)))
    assert arr.shape == (32, 32, 3) and arr.dtype == np.uint8
