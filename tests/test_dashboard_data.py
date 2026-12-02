from app.data_access import discover_runs, figure_path, load_posthoc, load_summary


def test_discovery_and_empty_results(tmp_path):
    assert discover_runs(tmp_path) == []
    assert load_summary(tmp_path) == {}
    assert figure_path("custom_cnn", "x.png", tmp_path) is None


def test_discovers_checkpoints(tmp_path):
    run = tmp_path / "resnet18_seed2"
    run.mkdir()
    (run / "best.pt").write_bytes(b"")
    (run / "posthoc.json").write_text('{"temperature": 1.3}')
    (found,) = discover_runs(tmp_path)
    assert (found.model, found.seed) == ("resnet18", 2)
    assert load_posthoc(found)["temperature"] == 1.3
    assert found.logits is None
