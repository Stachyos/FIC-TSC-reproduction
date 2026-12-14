"""Exercise the project plan without training or requiring saved results."""

import json
from collections import Counter

import pytest

from experiments import layout, reports, study
from tsbench import cli


@pytest.fixture
def empty_study(tmp_path, monkeypatch):
    monkeypatch.setattr(layout, "RESULTS", tmp_path)
    monkeypatch.setattr(reports, "RESULTS", tmp_path)
    return tmp_path


def test_empty_plan_is_deduplicated_and_fixed(empty_study):
    jobs = list(study.jobs("custom-python"))
    assert Counter(j.stage for j in jobs) == {
        "main": 24,
        "ablation": 18,
        "sam": 4,
        "backbones": 8,
        "timing": 8,
    }
    seen = set()
    for job in jobs:
        assert job.command
        if job.stage == "timing":
            assert "--reuse-training" in job.command
        elif job.stage == "backbones":
            assert job.command[0] == "custom-python"
            assert job.command[-4:] == ("--seed", "0", "--epsilon", "2")
        else:
            cfg = cli.parse_args(job.command[2:])
            assert cfg.datasets == [job.dataset]
            assert cfg.seeds == [0] and cfg.ensemble_size == 5 and cfg.epochs == 1500
            assert cfg.checkpoint_metric == "final_epoch"
            if job.stage == "sam":
                assert not cfg.fic_enabled and cfg.sam_rho == 0.05
            key = job.dataset, cfg.fic_epsilon, cfg.sam_rho
            assert key not in seen
            seen.add(key)
    for name in layout.DATASETS.values():
        assert all((name, eps, None) in seen for eps in (None, 2, 4, 10, 20))


def test_plan_and_status_cannot_launch_jobs(empty_study, monkeypatch):
    monkeypatch.setattr(study.subprocess, "run", lambda *a, **kw: pytest.fail("started training"))
    for action in ("plan", "status"):
        assert cli.main(["study", action]) == 0
    assert not list(empty_study.iterdir())


def test_trained_plan_gets_evaluation_only(empty_study):
    (empty_study / "run_plan.json").write_text(
        json.dumps({"runs": {"Heartbeat/seed_0": {"state": "trained"}}})
    )
    job = study.ensemble("main", "Heartbeat", empty_study, 2)
    assert job.command[2] == "test"


def test_runs_have_stable_paths_by_experiment(empty_study):
    assert (
        layout.pair_root("Heartbeat", "TimesNet")
        == empty_study / "backbones/runs/TimesNet/Heartbeat"
    )
    assert layout.timing_root("Heartbeat", "fic") == empty_study / "sam/runs/Heartbeat/fic/timing"
    assert layout.condition_root("Heartbeat", sam=True) == empty_study / "sam/runs/Heartbeat/sam"
    assert layout.condition_root("Heartbeat", 4) == empty_study / "ablation/runs/Heartbeat/eps4"
    assert layout.condition_root("Heartbeat", 2) == empty_study / "main/runs/Heartbeat"
    assert layout.condition_root("Handwriting", 2) == empty_study / "ablation/runs/Handwriting/eps2"


def test_unrelated_pairs_are_never_selected_by_score(empty_study):
    for name in ("one", "two"):
        pair = layout.pair_root("Heartbeat", "TimesNet") / name
        pair.mkdir(parents=True)
        (pair / "comparison.csv").touch()
    job = next(j for j in study.jobs() if j.stage == "backbones" and j.dataset == "Heartbeat")
    assert job.command


def test_timing_subdirectories_never_supply_training_runs(empty_study):
    folder = layout.timing_root("Heartbeat", "sam") / "training"
    folder.mkdir(parents=True)
    (folder / "run_plan.json").touch()
    root = layout.condition_root("Heartbeat", sam=True)
    job = study.ensemble("sam", "Heartbeat", root, None, sam=True)
    assert job.command[2] == "run"
    assert str(root) in job.command and str(folder) not in job.command


def test_single_run_plan_cannot_be_reused_for_another_dataset(tmp_path):
    from tsbench.progress import prepare_plan, planned_folder

    settings = dict(epochs=1500, ensemble_size=5, single_run=True)
    with pytest.raises(ValueError, match="exactly one dataset"):
        prepare_plan(tmp_path, ["CBF", "Heartbeat"], [0], settings)
    plan = prepare_plan(tmp_path, ["CBF"], [0], settings)
    assert planned_folder(tmp_path, tmp_path, "fic_tsc", "CBF", 0, plan) == tmp_path
    assert planned_folder(tmp_path, tmp_path.parent, "fic_tsc", "CBF", 0, plan) is None
    with pytest.raises(ValueError, match="different experiment plan"):
        prepare_plan(tmp_path, ["Heartbeat"], [0], settings)


def test_export_requires_new_destination(tmp_path):
    with pytest.raises(FileExistsError, match="new export directory"):
        cli.main(["study", "export", "--destination", str(tmp_path)])


@pytest.mark.parametrize("state", ["testing", "failed", "interrupted", "running"])
def test_recover_evaluation_without_retraining(empty_study, state):
    root = layout.condition_root("Heartbeat", 2)
    root.mkdir(parents=True)
    (root / "run_plan.json").write_text(
        json.dumps({"runs": {"Heartbeat/seed_0": {"state": state}}})
    )
    (root / "training_result.json").write_text("{}")
    for method in ("fic", "sam"):
        marker = layout.timing_root("Heartbeat", method) / "result.json"
        marker.parent.mkdir(parents=True)
        marker.write_text("{}")
    jobs = [j for j in study.jobs() if j.dataset == "Heartbeat"]
    assert next(j for j in jobs if j.label == "eps2").command[2] == "test"
    assert all(not j.command for j in jobs if j.stage == "timing")


def test_failed_training_without_completed_weights_resumes_training(empty_study):
    (empty_study / "run_plan.json").write_text(
        json.dumps({"runs": {"Heartbeat/seed_0": {"state": "failed"}}})
    )
    assert study.ensemble("main", "Heartbeat", empty_study, 2).command[2] == "run"


def test_fresh_plan_ignores_included_results_without_starting_jobs(capfd):
    assert cli.main(["study", "plan", "--fresh"]) == 0
    output = capfd.readouterr().out
    assert "67 pending tasks" in output
    assert "distribution_discrepancy" in output and "figure2" in output
    assert "instance_norm_illustration" in output and "revin_effectiveness" in output
    assert "plots and diagnostics" in output
    assert "reuse " not in output


def test_fresh_study_and_resume_use_same_isolated_root(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(study, "REPO", tmp_path)
    root = tmp_path / "new"
    calls = []

    def worker(command, cwd, env):
        assert cwd == tmp_path
        assert env["FIC_TSC_RESULTS"] == str(root)
        assert root.is_dir()
        calls.append(command[4])
        return study.subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(study.subprocess, "run", worker)
    args = ["--results-dir", str(root)]
    assert cli.main(["study", "run", "--fresh", *args, "--tslib-python", "my python"]) == 0
    assert '--tslib-python "my python"' in capsys.readouterr().out
    marker = root / "existing"
    marker.write_text("untouched")
    with pytest.raises(FileExistsError):
        cli.main(["study", "run", "--fresh", *args])
    for action in ["status", "run", "report", "figures"]:
        assert cli.main(["study", action, *args]) == 0
    assert cli.main(["study", "export", *args, "--destination", str(tmp_path / "snapshot")]) == 0
    assert marker.read_text() == "untouched"
    assert calls == ["run", "status", "run", "report", "figures", "export"]


def test_fresh_study_protects_published_and_unrelated_directories(tmp_path, monkeypatch):
    monkeypatch.setattr(study, "REPO", tmp_path)
    for root in [tmp_path, tmp_path / "results", tmp_path / "reports/subdir"]:
        with pytest.raises(ValueError, match="separate study directory"):
            study.execute("run", fresh=True, results_dir=root)
    with pytest.raises(FileNotFoundError, match="--fresh"):
        study.execute("run", results_dir=tmp_path / "missing")
    with pytest.raises(ValueError, match="only valid"):
        study.execute("export", fresh=True)


def test_full_run_prepares_data_and_generates_figures_before_summary(empty_study, monkeypatch):
    from tsbench import data
    from experiments.preliminary import config

    events = []
    inputs = set()
    monkeypatch.setattr(data, "download_dataset", lambda name, **kw: inputs.add(name))
    monkeypatch.setattr(study.subprocess, "run", lambda args, **kw: events.append(args))
    monkeypatch.setattr(reports, "build", lambda: events.append("summary"))
    assert study.execute("run") == 0
    assert inputs == {"ArrowHead", *config.DATASETS.values()}
    assert [cmd[2].split(".")[-1] for cmd in events[:4]] == list(config.FIGURES)
    assert events[-2][1:] == ("main.py", "study", "figures")
    assert events[-1] == "summary"
    assert len(events) == 68


def test_full_plan_reuses_steps_with_all_files(empty_study, monkeypatch):
    from experiments.preliminary import config

    folder = empty_study / "preliminary/figures"
    folder.mkdir(parents=True)
    monkeypatch.setattr(study, "jobs", lambda _: [])
    for name in ("figure2.png", "revin_effectiveness.png"):
        (folder / name).touch()
    pending = {job.dataset for job in study.full_plan() if job.command}
    assert "figure2" not in pending
    assert "revin_effectiveness" in pending
    for name in config.FIGURES["revin_effectiveness"]:
        (folder / name).touch()
    assert all(job.dataset != "revin_effectiveness" or not job.command for job in study.full_plan())


def test_status_does_not_scan_artifacts(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("status performed a full check")

    monkeypatch.setattr(reports, "score", forbidden)
    monkeypatch.setattr(reports, "pair_row", forbidden)
    monkeypatch.setattr(reports, "timing_row", forbidden)
    assert study.execute("status") == 0


def test_external_study_directory_is_supported(tmp_path, monkeypatch):
    monkeypatch.setattr(study, "REPO", tmp_path / "repo")
    output = tmp_path / "external"
    monkeypatch.setattr(
        study.subprocess, "run", lambda *a, **kw: study.subprocess.CompletedProcess(a, 0)
    )
    assert study.execute("run", fresh=True, results_dir=output) == 0
    assert output.is_dir()
