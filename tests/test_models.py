import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")

from src.models.factory import build_model, count_parameters, gradcam_target_layer, model_size_mb  # noqa: E402

CASES = [("custom_cnn", 32, {}), ("resnet18", 32, {"cifar_stem": True}), ("mobilenet_v3_small", 96, {})]


@pytest.mark.parametrize("name,size,kwargs", CASES)
def test_output_shape_and_probabilities(name, size, kwargs):
    model = build_model(name, num_classes=10, pretrained=False, **kwargs).eval()
    with torch.no_grad():
        logits = model(torch.randn(4, 3, size, size))
    assert logits.shape == (4, 10)
    probs = torch.softmax(logits, dim=1)
    assert torch.allclose(probs.sum(1), torch.ones(4), atol=1e-5)
    assert count_parameters(model) > 0 and model_size_mb(model) > 0
    assert gradcam_target_layer(model, name) is not None


def test_resnet_cifar_stem_keeps_resolution():
    model = build_model("resnet18", pretrained=False, cifar_stem=True)
    assert model.conv1.stride == (1, 1)
    assert isinstance(model.maxpool, torch.nn.Identity)


def test_unknown_model():
    with pytest.raises(ValueError):
        build_model("vgg")
