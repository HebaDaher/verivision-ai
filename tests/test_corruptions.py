import numpy as np
import pytest

from src.robustness.corruptions import CORRUPTIONS, apply_custom, corrupt


@pytest.fixture
def img(rng):
    return rng.integers(0, 256, (32, 32, 3), dtype=np.uint8)


@pytest.mark.parametrize("name", CORRUPTIONS)
def test_shape_dtype_and_severity_zero(img, name):
    assert np.array_equal(corrupt(img, name, 0), img)
    for sev in range(1, 6):
        out = corrupt(img, name, sev)
        assert out.shape == img.shape and out.dtype == np.uint8


@pytest.mark.parametrize("name", CORRUPTIONS)
def test_batch_matches_single(img, name):
    if name == "gaussian_noise":
        pytest.skip("noise draws differ by array shape")
    batch = np.stack([img, img])
    assert np.array_equal(corrupt(batch, name, 3)[0], corrupt(img, name, 3))


def test_noise_is_seeded(img):
    assert np.array_equal(corrupt(img, "gaussian_noise", 3, seed=5), corrupt(img, "gaussian_noise", 3, seed=5))
    assert not np.array_equal(corrupt(img, "gaussian_noise", 3, seed=5), corrupt(img, "gaussian_noise", 3, seed=6))


def test_severity_increases_distortion(img):
    for name in CORRUPTIONS:
        d = [np.abs(corrupt(img, name, s).astype(int) - img).mean() for s in (1, 5)]
        assert d[1] > d[0], name


def test_bad_inputs(img):
    with pytest.raises(ValueError):
        corrupt(img, "fog", 1)
    with pytest.raises(ValueError):
        corrupt(img, "contrast", 6)
    with pytest.raises(TypeError):
        corrupt(img.astype(np.float32), "contrast", 1)
    assert apply_custom(img, "brightness", 0.0).shape == img.shape
