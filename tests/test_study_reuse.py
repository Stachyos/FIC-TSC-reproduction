"""Offline integration tests for the included study records."""

import json
from pathlib import Path
from shutil import copytree

import pytest

from experiments import layout, timing
from experiments.backbones import run_pair

pytestmark = pytest.mark.skipif(
    not (layout.RESULTS / layout.MAIN).is_file(), reason="requires the packaged study results"
)


def test_published_results_need_no_upstream_checkout_or_gpu(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(run_pair, "run_group", lambda *_: pytest.fail("started training"))
    monkeypatch.setattr(timing.torch.cuda, "is_available", lambda: False)
    for dataset in layout.DATASETS.values():
        for model in layout.MODELS:
            baseline, fic = run_pair.run_pair(model, dataset, 0, 2)
            assert baseline["epsilon"] is None and fic["epsilon"] == 2
        for method in ("fic", "sam"):
            assert timing.main(method, dataset, 2)["mean_iteration_seconds"] > 0


def test_timing_reuse_only_needs_result_json(tmp_path):
    folder = tmp_path / "Heartbeat/sam"
    folder.mkdir(parents=True)
    record = dict(mean_iteration_seconds=0.123)
    (folder / "result.json").write_text(json.dumps(record))
    assert timing.main("sam", "Heartbeat", 2, output_dir=tmp_path) == record


@pytest.mark.parametrize("method", ["fic", "sam"])
def test_timing_cache_keeps_thresholds_separate(tmp_path, monkeypatch, method):
    folder = tmp_path / "Heartbeat" / method
    folder.mkdir(parents=True)
    original = dict(comparison_epsilon=2, mean_iteration_seconds=0.02)
    (folder / "result.json").write_text(json.dumps(original))
    measured = []

    def measure(method, dataset, epsilon, *_):
        measured.append(epsilon)
        return dict(comparison_epsilon=epsilon, mean_iteration_seconds=0.04)

    monkeypatch.setattr(timing, "measure", measure)
    monkeypatch.setattr(timing.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(timing.torch, "set_num_threads", lambda *_: None)
    for _ in range(2):
        assert timing.main(method, "Heartbeat", 4, output_dir=tmp_path)["comparison_epsilon"] == 4
    assert measured == [4]
    assert timing.main(method, "Heartbeat", 2, output_dir=tmp_path) == original
    assert not layout.timing_ready(tmp_path / "eps4/Heartbeat" / method)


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


def test_partial_timing_can_retry_without_losing_logs(tmp_path, monkeypatch):
    folder = tmp_path / "Heartbeat" / "fic"
    folder.mkdir(parents=True)
    log = folder / "launch.json"
    log.write_text("{}")
    (folder / "result.json.tmp").write_bytes(b"partial")
    saved = layout.read_json(layout.timing_root("Heartbeat", "fic") / "result.json")
    monkeypatch.setattr(timing.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(timing.torch.cuda, "get_device_name", lambda _: saved["gpu"])
    monkeypatch.setattr(timing.torch, "set_num_threads", lambda *_: None)
    monkeypatch.setattr(timing, "measure", lambda *_: saved)
    timing.main("fic", "Heartbeat", 2, output_dir=tmp_path)
    assert layout.timing_ready(folder)
    assert next(folder.parent.glob("fic.incomplete-*/launch.json")).read_text() == "{}"
    assert next(folder.parent.glob("fic.incomplete-*/result.json.tmp")).read_bytes() == b"partial"


def test_pair_reuses_summary_without_checkpoints(tmp_path):
    root = layout.pair_root("Heartbeat", "TimesNet")
    copytree(root, tmp_path / "pair", ignore=lambda *_: {"checkpoints", "run.log"})
    assert run_pair.read_pair(tmp_path / "pair", "TimesNet", "Heartbeat") == run_pair.read_pair(
        root, "TimesNet", "Heartbeat"
    )


def test_pair_repairs_missing_table_without_training(tmp_path, monkeypatch):
    model, dataset = "TimesNet", "Heartbeat"
    root = tmp_path / model / dataset
    copytree(layout.pair_root(dataset, model), root)
    expected = run_pair.read_pair(root, model, dataset)
    monkeypatch.setattr(run_pair, "run_group", lambda *_: pytest.fail("started training"))
    (root / "comparison.csv").unlink()
    assert run_pair.run_pair(model, dataset, 0, 2, tmp_path) == expected
    assert run_pair.read_pair(root, model, dataset) == expected


def test_pair_recovers_predictions_and_supports_read_only_evaluation(tmp_path, monkeypatch):
    model, dataset = "TimesNet", "Heartbeat"
    source = layout.pair_root(dataset, model)
    out = tmp_path / model / dataset
    copytree(source, out, ignore=lambda *_: {"test_results", "checkpoints"})
    for group in layout.GROUPS:
        weight = out / group / layout.CHECKPOINT
        weight.parent.mkdir(parents=True)
        weight.touch()
    (tmp_path / "run.py").touch()
    monkeypatch.setitem(run_pair.UPSTREAMS, model, (tmp_path, "revision", None))
    monkeypatch.setattr(run_pair, "data_directory", lambda *_: tmp_path)
    monkeypatch.setattr(run_pair, "run_group", lambda *_: pytest.fail("started training"))
    calls = []

    def infer(command, cwd, **kwargs):
        assert "experiments.backbones.evaluate" in command
        groups = command[command.index(str(out)) + 1 :]
        calls.append(groups)
        for group in groups:
            copytree(source / group / "test_results/run", Path(cwd) / "test_results" / group)

    monkeypatch.setattr(run_pair.subprocess, "run", infer)
    expected = run_pair.read_pair(source, model, dataset)
    assert not layout.pair_ready(out)
    assert run_pair.run_pair(model, dataset, 0, 2, tmp_path, evaluate_only=True) == expected
    assert not list(out.rglob("*.npz"))
    (out / "comparison.csv").unlink()
    assert run_pair.run_pair(model, dataset, 0, 2, tmp_path) == expected
    assert layout.pair_ready(out)
    (out / "fic" / layout.PREDICTIONS).unlink()
    assert run_pair.run_pair(model, dataset, 0, 2, tmp_path) == expected
    assert calls == [["baseline", "fic"], ["baseline", "fic"], ["fic"]]


def test_study_only_repeats_evaluation_when_training_is_intact(tmp_path, monkeypatch):
    from experiments import reports, study

    src = layout.condition_root("CBF", 2)
    monkeypatch.setattr(layout, "RESULTS", tmp_path)
    monkeypatch.setattr(reports, "RESULTS", tmp_path)
    root = layout.condition_root("CBF", 2)
    copytree(src, root, ignore=lambda *_: {"latest.pt"})
    (root / "probabilities.npy").unlink()
    job = study.ensemble("main", "CBF", root, 2)
    assert job.command[2] == "test"
    from tsbench import cli, runner

    calls = []
    monkeypatch.setattr(runner, "test_experiment", lambda path, **kw: calls.append(path))
    assert cli.main(job.command[2:]) == 0
    assert calls == [root]


def test_cached_timing_requires_no_evaluation_or_predictions(tmp_path, monkeypatch):
    source = layout.condition_root("Heartbeat", 2)
    folder = tmp_path / "trained"
    copytree(
        source,
        folder,
        ignore=lambda *_: {
            "latest.pt",
            "metrics.json",
            "probabilities.npy",
            "test_predictions.csv",
        },
    )
    plan = layout.read_json(folder / "run_plan.json")
    plan["runs"]["Heartbeat/seed_0"].update(state="trained", output_dir=str(folder))
    (folder / "run_plan.json").write_text(json.dumps(plan))
    dest = tmp_path / "Heartbeat/fic"
    copytree(layout.timing_root("Heartbeat", "fic"), dest)
    record = layout.read_json(dest / "result.json")
    record["output_dir"] = str(folder)
    for field in ("accuracy", "test_samples", "correct"):
        record.pop(field, None)
    for member in record["members"]:
        member.pop("accuracy", None)
    (dest / "result.json").write_text(json.dumps(record))
    monkeypatch.setattr(timing.torch.cuda, "is_available", lambda: False)
    assert timing.main("fic", "Heartbeat", 2, folder, tmp_path) == record
