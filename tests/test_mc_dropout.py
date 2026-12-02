import pytest

torch = pytest.importorskip("torch")

from src.models.factory import build_model  # noqa: E402
from src.uncertainty.mc_dropout import enable_mc_dropout, mc_dropout_probs  # noqa: E402


def test_dropout_active_batchnorm_frozen():
    model = build_model("custom_cnn")
    n = enable_mc_dropout(model)
    assert n >= 4
    for m in model.modules():
        if isinstance(m, (torch.nn.Dropout, torch.nn.Dropout2d)):
            assert m.training
        if isinstance(m, torch.nn.BatchNorm2d):
            assert not m.training


def test_stochastic_passes_differ_and_bn_stats_unchanged():
    torch.manual_seed(0)
    model = build_model("custom_cnn")
    bn = next(m for m in model.modules() if isinstance(m, torch.nn.BatchNorm2d))
    before = bn.running_mean.clone()
    x = torch.randn(8, 3, 32, 32)
    loader = [(x, torch.zeros(8, dtype=torch.long))]
    probs, labels = mc_dropout_probs(model, loader, torch.device("cpu"), n_samples=5)
    assert probs.shape == (5, 8, 10) and labels.shape == (8,)
    assert not torch.allclose(torch.as_tensor(probs[0]), torch.as_tensor(probs[1]))
    assert torch.equal(bn.running_mean, before)
    assert not model.training


def test_model_without_dropout_rejected():
    model = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(3 * 32 * 32, 10))
    with pytest.raises(ValueError):
        mc_dropout_probs(model, [], torch.device("cpu"), n_samples=2)
