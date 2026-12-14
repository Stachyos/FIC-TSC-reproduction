"""Offline integration tests for the included study records."""

import json
from shutil import copytree

import pytest

from experiments import layout, timing
from experiments.backbones import run_pair

pytestmark = pytest.mark.skipif(
    not (layout.RESULTS / layout.MAIN).is_file(), reason="requires the packaged study results"
)


def test_published_results_need_no_upstream_checkout_or_gpu(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(run_pair, "ensure_upstream", lambda *_: pytest.fail("started training"))
    monkeypatch.setattr(timing.torch.cuda, "is_available", lambda: False)
    for dataset in layout.DATASETS.values():
        for model in layout.MODELS:
            baseline, fic = run_pair.run_pair(model, dataset, 0, 2)
            assert baseline["epsilon"] is None and fic["epsilon"] == 2
        for method in ("fic", "sam"):
            assert timing.main(method, dataset, 2)["validated"]


@pytest.mark.parametrize("field", ["learning_rate", "input_sha256"])
def test_changed_protocol_is_not_a_published_run(tmp_path, field):
    pair = layout.pair_root("Heartbeat", "TimesNet")
    protocol = layout.read_json(pair / "protocol.json")
    protocol[field] = {} if field == "input_sha256" else 0.002
    (tmp_path / "protocol.json").write_text(json.dumps(protocol))
    with pytest.raises(ValueError, match="different settings|source changed"):
        run_pair.read_pair(tmp_path, "TimesNet", "Heartbeat")


@pytest.mark.parametrize("field", ["source_sha256", "measured_seconds"])
def test_timing_rejects_inconsistent_pair_or_samples(tmp_path, field):
    for method in ("fic", "sam"):
        target = tmp_path / "Heartbeat" / method
        copytree(layout.timing_root("Heartbeat", method), target)
    if field == "source_sha256":
        path = target / "launch.json"
        record = layout.read_json(path)
        record[field]["extra.py"] = "changed"
    else:
        path = target / "result.json"
        record = layout.read_json(path)
        record["members"][0][field].pop()
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="different conditions|Invalid benchmark"):
        timing.main("sam", "Heartbeat", 2, output_dir=tmp_path)


def test_failed_measurement_allows_retry(tmp_path, monkeypatch):
    def fail(*args):
        raise RuntimeError("failed measurement")

    monkeypatch.setattr(timing, "measure", fail)
    monkeypatch.setattr(timing.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(timing.torch, "set_num_threads", lambda *_: None)
    root = layout.condition_root("Heartbeat", 2)
    for _ in range(2):
        with pytest.raises(RuntimeError, match="failed measurement"):
            timing.main("fic", "Heartbeat", 2, reuse_training=root, output_dir=tmp_path)
        assert not (tmp_path / "Heartbeat" / "fic").exists()


def test_refuse_partial_timing_without_overwriting_it(tmp_path):
    folder = tmp_path / "Heartbeat" / "fic"
    folder.mkdir(parents=True)
    log = folder / "launch.json"
    log.write_text("{}")
    with pytest.raises(FileExistsError, match="Incomplete timing"):
        timing.main("fic", "Heartbeat", 2, output_dir=tmp_path)
    assert log.read_text() == "{}"


def test_pair_requires_both_checkpoints(tmp_path):
    root = layout.pair_root("Heartbeat", "TimesNet")
    copytree(root, tmp_path / "pair", ignore=lambda *_: {"checkpoints"})
    with pytest.raises(ValueError, match="Missing final checkpoint"):
        run_pair.read_pair(tmp_path / "pair", "TimesNet", "Heartbeat")
