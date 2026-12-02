import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")

from src.explainability.gradcam import GradCAM, overlay_heatmap  # noqa: E402
from src.models.factory import build_model, gradcam_target_layer  # noqa: E402


@pytest.mark.parametrize("name,size", [("custom_cnn", 32), ("resnet18", 32), ("mobilenet_v3_small", 96)])
def test_heatmap_shape_and_range(name, size):
    torch.manual_seed(0)
    model = build_model(name, pretrained=False)
    with GradCAM(model, gradcam_target_layer(model, name)) as cam:
        heat, cls = cam(torch.randn(1, 3, size, size))
    assert heat.shape == (size, size)
    assert 0.0 <= heat.min() and heat.max() <= 1.0 + 1e-6
    assert 0 <= cls < 10


def test_explicit_class_and_bad_input():
    model = build_model("custom_cnn")
    with GradCAM(model, gradcam_target_layer(model, "custom_cnn")) as cam:
        _, cls = cam(torch.randn(1, 3, 32, 32), class_idx=3)
        assert cls == 3
        with pytest.raises(ValueError):
            cam(torch.randn(2, 3, 32, 32))


def test_overlay():
    img = np.zeros((32, 32, 3), dtype=np.uint8)
    out = overlay_heatmap(img, np.random.rand(32, 32))
    assert out.shape == (32, 32, 3) and out.dtype == np.uint8
