"""Training smoke test and reproducibility check on tiny random data (CPU, seconds)."""

import pytest

torch = pytest.importorskip("torch")

from torch.utils.data import DataLoader, TensorDataset  # noqa: E402

from src.models.factory import build_model, load_checkpoint  # noqa: E402
from src.training.trainer import EarlyStopping, TrainConfig, fit  # noqa: E402
from src.utils.reproducibility import set_seed  # noqa: E402
from src.utils.tracking import ExperimentTracker  # noqa: E402

META = {"model_name": "custom_cnn", "num_classes": 10, "model_kwargs": {},
        "normalization": "cifar10", "image_size": 32}


def _loaders(seed):
    g = torch.Generator().manual_seed(123)
    x, y = torch.randn(64, 3, 32, 32, generator=g), torch.randint(0, 10, (64,), generator=g)
    ds = TensorDataset(x, y)
    return (DataLoader(ds, batch_size=16, shuffle=True, generator=torch.Generator().manual_seed(seed)),
            DataLoader(ds, batch_size=32))


def _train(tmp_path, tag, seed=0):
    set_seed(seed)
    model = build_model("custom_cnn")
    train_loader, val_loader = _loaders(seed)
    cfg = TrainConfig(epochs=2, lr=0.01, patience=5)
    summary = fit(model, train_loader, val_loader, cfg, torch.device("cpu"),
                  tmp_path / tag / "best.pt", ExperimentTracker(tmp_path, tag), META)
    return model, summary


def test_training_runs_and_checkpoints(tmp_path):
    _, summary = _train(tmp_path, "run")
    assert summary["epochs_run"] == 2 and "best_val_loss" in summary
    assert (tmp_path / "run" / "history.csv").is_file()
    model, meta = load_checkpoint(tmp_path / "run" / "best.pt")
    assert meta["model_name"] == "custom_cnn" and not model.training


def test_same_seed_is_reproducible(tmp_path):
    a, _ = _train(tmp_path, "a", seed=0)
    b, _ = _train(tmp_path, "b", seed=0)
    for (ka, va), (_, vb) in zip(a.state_dict().items(), b.state_dict().items()):
        assert torch.equal(va, vb), ka


def test_early_stopping_logic():
    es = EarlyStopping(patience=2)
    assert es.step(1.0) and not es.step(1.1) and not es.should_stop
    assert not es.step(1.2) and es.should_stop
