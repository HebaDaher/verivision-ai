"""Dashboard inference path, checkpoint safety and missing-checkpoint handling."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")

from src.inference import Predictor  # noqa: E402
from src.models.factory import build_model, load_checkpoint, save_checkpoint  # noqa: E402
from src.utils.tracking import save_json  # noqa: E402


def _checkpoint(tmp_path, name="custom_cnn", size=32, norm="cifar10"):
    model = build_model(name, pretrained=False)
    path = tmp_path / f"{name}.pt"
    save_checkpoint(path, model, {"model_name": name, "num_classes": 10, "model_kwargs": {},
                                  "normalization": norm, "image_size": size})
    return path


@pytest.mark.parametrize("name,size,norm", [("custom_cnn", 32, "cifar10"), ("mobilenet_v3_small", 96, "imagenet")])
def test_predictor_outputs(tmp_path, name, size, norm):
    ckpt = _checkpoint(tmp_path, name, size, norm)
    post = tmp_path / "posthoc.json"
    save_json({"temperature": 1.5, "selective": {"calibrated_msp": {"threshold": 0.99}}}, post)
    pred = Predictor(ckpt, post).predict(np.random.randint(0, 256, (32, 32, 3), dtype=np.uint8))
    assert len(pred.top5) == 5
    assert sum(p for _, p in pred.top5) <= 1.0 + 1e-6
    assert pred.top5[0][1] == pytest.approx(pred.calibrated_confidence)
    assert pred.temperature == 1.5 and pred.accepted == (pred.calibrated_confidence >= 0.99)
    assert pred.heatmap.shape == (32, 32)


def test_missing_checkpoint(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_checkpoint(tmp_path / "missing.pt")


def test_foreign_checkpoint_rejected(tmp_path):
    path = tmp_path / "foreign.pt"
    torch.save({"weights": torch.zeros(1)}, path)
    with pytest.raises(ValueError):
        load_checkpoint(path)
