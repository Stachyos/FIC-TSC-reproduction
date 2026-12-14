"""Exercise scheduling with fake datasets and trainers; never start experiments."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from tsbench import cli, data, report, runner
from tsbench.catalog import FIC_UNI8, SELECTED40, get_datasets, resolve_dataset


@pytest.fixture
def execution(monkeypatch, tmp_path):
    state = SimpleNamespace(
        loads=[],
        runs=[],
        stages=[],
        reports=[],
        load_errors=set(),
        run_errors=set(),
        interrupts=set(),
    )

    def load(name, **kwargs):
        state.loads.append((name, kwargs))
        if name in state.load_errors:
            raise OSError(f"missing dataset: {name}")
        return SimpleNamespace(name=name, archive=resolve_dataset(name)[1])

    def run(dataset, model, seed, options, on_start=None, stage="run"):
        state.runs.append((dataset.name, model, seed, dict(options)))
        state.stages.append(stage)
        out = Path(options["output_dir"]) / model / dataset.name / f"seed_{seed}" / "mock"
        if on_start:
            on_start(out.resolve())
        if dataset.name in state.interrupts:
            raise KeyboardInterrupt
        if dataset.name in state.run_errors:
            raise RuntimeError(f"failed trainer: {dataset.name}")
        result = {"output_dir": str(out.resolve())}
        if stage == "train":
            result["training_only"] = True
        return result

    monkeypatch.setattr(data, "load_dataset", load)
    monkeypatch.setattr(runner, "run_experiment", run)
    monkeypatch.setattr(runner.torch, "set_num_threads", lambda count: None)
    monkeypatch.setattr(report, "make_report", lambda *args: state.reports.append(args))
    state.output = tmp_path / "results"
    return state


def read_plan(output):
    return json.loads((output / "run_plan.json").read_text(encoding="utf-8"))


def test_default_run_schedules_exactly_two_uea_six_ucr_with_paper_defaults(execution):
    assert cli.main(["run", "--output-dir", str(execution.output)]) == 0
    assert [row[0] for row in execution.runs] == list(FIC_UNI8)
    assert len(execution.runs) == len(set(row[0] for row in execution.runs)) == 8
    assert sum(resolve_dataset(row[0])[1] == "UEA" for row in execution.runs) == 2
    assert sum(resolve_dataset(row[0])[1] == "UCR" for row in execution.runs) == 6
    for name, model, seed, options in execution.runs:
        assert model == "fic_tsc" and seed == 0
        assert options["ensemble_size"] == 5 and options["epochs"] == 1500
        assert options["max_train"] is None and options["max_test"] is None
        assert options["patience"] == 0 and options["resume"] is True
        assert options["auto_batch"] is False and options["profile"] == "benchmark"
        assert options["optimizer"] == "adamw" and options["lr"] == 0.005
        assert options["weight_decay"] == 0.0001 and options["fic_epsilon"] == 2.0
        assert options["val_fraction"] == 0.0 and options["scheduler"] == "none"
        assert (
            options["batch_size"] is None and options["batch_size_policy"] == "fic_uni_by_archive"
        )
    plan = read_plan(execution.output)
    assert plan["datasets"] == list(FIC_UNI8) and plan["seeds"] == [0]
    assert plan["training"]["model"] == "fic_tsc"
    assert len(plan["runs"]) == 8
    assert all(row["state"] == "complete" for row in plan["runs"].values())
    assert execution.reports == [(str(execution.output), "benchmark")]


def test_explicit_inceptiontime_and_legacy_suite_still_schedule_40(execution):
    assert (
        cli.main(
            [
                "run",
                "--model",
                "itime",
                "--suite",
                "selected40",
                "--output-dir",
                str(execution.output),
            ]
        )
        == 0
    )
    assert [row[0] for row in execution.runs] == list(SELECTED40)
    for _, model, seed, options in execution.runs:
        assert model == "itime" and seed == 0
        assert options["optimizer"] == "adam" and options["lr"] == 0.001
        assert options["weight_decay"] == 0.0 and options["fic_epsilon"] is None
        assert options["val_fraction"] == 0.0 and options["batch_size"] == 64


def test_fic_auto_batch_cannot_silently_change_paper_batch_sizes(execution):
    with pytest.raises(ValueError, match="configured physical batches"):
        cli.main(["train", "--auto-batch", "--output-dir", str(execution.output)])
    assert execution.loads == [] and execution.runs == []
    assert not execution.output.exists()


def test_frozen_configuration_selects_all_datasets_and_explicit_options_override():
    config_path = Path(__file__).resolve().parents[1] / "configs" / "study.json"
    args = cli.parse_args(["run", "--config", str(config_path)])
    assert len(get_datasets(args.datasets)) == 24
    assert set(FIC_UNI8).issubset(args.datasets)
    assert args.seeds == [0] and args.ensemble_size == 5 and args.epochs == 1500
    assert args.batch_size is None and args.resume and not args.auto_batch
    changed = cli.parse_args(
        ["run", "--config", str(config_path), "--epochs", "7", "--no-resume", "--auto-batch"]
    )
    assert changed.epochs == 7 and changed.seeds == [0] and changed.ensemble_size == 5
    assert not changed.resume and changed.auto_batch


@pytest.mark.parametrize("flag", ["--suite", "--suite=smoke"])
def test_explicit_suite_replaces_dataset_list_in_json(tmp_path, flag):
    config_path = tmp_path / "options.json"
    config_path.write_text(json.dumps({"datasets": ["Coffee"], "epochs": 1500}), encoding="utf-8")
    selection = [flag, "smoke"] if flag == "--suite" else [flag]
    args = cli.parse_args(["run", "--config", str(config_path), *selection])
    assert args.datasets is None and args.suite == "smoke"


def test_explicit_datasets_replace_suite_in_json(tmp_path):
    config_path = tmp_path / "options.json"
    config_path.write_text(json.dumps({"suite": "selected40"}), encoding="utf-8")
    args = cli.parse_args(["run", "--config", str(config_path), "--datasets", "Coffee"])
    assert args.datasets == ["Coffee"] and args.suite is None


def test_failures_continue_and_same_command_recovers_failed_runs(execution):
    arguments = [
        "run",
        "--datasets",
        "Coffee",
        "Beef",
        "Fish",
        "--output-dir",
        str(execution.output),
    ]
    execution.load_errors.add("Coffee")
    execution.run_errors.add("Beef")
    assert cli.main(arguments) == 1
    plan = read_plan(execution.output)
    assert plan["runs"]["Coffee/seed_0"]["state"] == "failed"
    assert plan["runs"]["Beef/seed_0"]["state"] == "failed"
    assert "output_dir" in plan["runs"]["Beef/seed_0"]
    assert plan["runs"]["Fish/seed_0"]["state"] == "complete"
    failures = json.loads((execution.output / "failures.json").read_text(encoding="utf-8"))
    assert {row["dataset"] for row in failures} == {"Coffee", "Beef"}
    assert len(execution.reports) == 1
    execution.load_errors.clear()
    execution.run_errors.clear()
    assert cli.main(arguments) == 0
    assert all(row["state"] == "complete" for row in read_plan(execution.output)["runs"].values())
    assert json.loads((execution.output / "failures.json").read_text(encoding="utf-8")) == []
    assert len(execution.reports) == 2


def test_keyboard_interrupt_preserves_member_directory_for_restart(execution):
    arguments = ["run", "--datasets", "Coffee", "Beef", "--output-dir", str(execution.output)]
    execution.interrupts.add("Coffee")
    assert cli.main(arguments) == 130
    plan = read_plan(execution.output)
    stopped = plan["runs"]["Coffee/seed_0"]
    assert stopped["state"] == "interrupted" and stopped["output_dir"].endswith("mock")
    assert plan["runs"]["Beef/seed_0"]["state"] == "pending"
    assert execution.reports == []
    execution.interrupts.clear()
    assert cli.main(arguments) == 0
    restarted = read_plan(execution.output)["runs"]["Coffee/seed_0"]
    assert restarted["state"] == "complete" and restarted["output_dir"] == stopped["output_dir"]


@pytest.mark.parametrize(
    "failure_kind,error_type", [("load_errors", OSError), ("run_errors", RuntimeError)]
)
def test_fail_fast_records_failure_before_stopping(execution, failure_kind, error_type):
    getattr(execution, failure_kind).add("Coffee")
    with pytest.raises(error_type):
        cli.main(
            [
                "run",
                "--datasets",
                "Coffee",
                "Beef",
                "--fail-fast",
                "--output-dir",
                str(execution.output),
            ]
        )
    plan = read_plan(execution.output)
    assert plan["runs"]["Coffee/seed_0"]["state"] == "failed"
    assert plan["runs"]["Beef/seed_0"]["state"] == "pending"
    assert [name for name, _ in execution.loads] == ["Coffee"]
    assert execution.reports == []


def test_subset_options_mark_run_and_report_as_smoke(execution):
    assert (
        cli.main(
            [
                "run",
                "--datasets",
                "Coffee",
                "--max-train",
                "8",
                "--output-dir",
                str(execution.output),
            ]
        )
        == 0
    )
    assert execution.runs[0][3]["profile"] == "smoke"
    assert execution.reports == [(str(execution.output), "smoke")]


@pytest.mark.parametrize(
    "arguments",
    [
        ["--seeds", "-1"],
        ["--batch-size", "1"],
        ["--seeds", "4294967296"],
        ["--ensemble-size", "0"],
        ["--patience", "-1"],
        ["--epochs", "0"],
        ["--val-fraction", "1"],
        ["--max-train", "0"],
        ["--checkpoint-every", "0"],
        ["--log-every", "0"],
        ["--models", "OtherModel"],
    ],
)
def test_invalid_experiments_fail_before_loading_any_dataset(execution, arguments):
    with pytest.raises(ValueError):
        cli.main(["run", "--output-dir", str(execution.output), *arguments])
    assert execution.loads == [] and execution.runs == []
    assert not execution.output.exists()


def test_smoke_accepts_custom_repeats_and_size(execution):
    assert (
        cli.main(
            [
                "smoke",
                "--datasets",
                "CBF",
                "--seeds",
                "1",
                "8",
                "8",
                "--ensemble-size",
                "1",
                "--patience",
                "2",
                "--output-dir",
                str(execution.output),
            ]
        )
        == 0
    )
    assert [row[2] for row in execution.runs] == [1, 8]
    assert all(row[3]["ensemble_size"] == 1 and row[3]["patience"] == 2 for row in execution.runs)


def test_unknown_json_option_is_rejected(tmp_path):
    config_path = tmp_path / "invalid.json"
    config_path.write_text(json.dumps({"typo_epochs": 1500}), encoding="utf-8")
    with pytest.raises(SystemExit):
        cli.parse_args(["run", "--config", str(config_path)])


def test_atomic_json_recovers_from_transient_windows_reader_lock(tmp_path, monkeypatch):
    target = tmp_path / "run_plan.json"
    target.write_text(json.dumps({"state": "previous"}), encoding="utf-8")
    original_replace = Path.replace
    attempts = []
    delays = []

    def locked_twice(source, destination):
        attempts.append((source, destination))
        if len(attempts) < 3:
            assert json.loads(target.read_text(encoding="utf-8")) == {"state": "previous"}
            raise PermissionError("Windows reader holds the destination briefly")
        return original_replace(source, destination)

    monkeypatch.setattr(Path, "replace", locked_twice)
    monkeypatch.setattr(runner.time, "sleep", lambda delay: delays.append(delay))
    runner.save_json(target, {"state": "complete", "dataset": "Coffee"})
    assert len(attempts) == 3 and len(delays) == 2
    assert json.loads(target.read_text(encoding="utf-8")) == {
        "state": "complete",
        "dataset": "Coffee",
    }
    assert not target.with_suffix(".json.tmp").exists()


def test_atomic_json_reports_permanent_permission_error(tmp_path, monkeypatch):
    attempts = []

    def permanently_locked(source, destination):
        attempts.append(source)
        raise PermissionError("Destination remains unavailable")

    monkeypatch.setattr(Path, "replace", permanently_locked)
    monkeypatch.setattr(runner.time, "sleep", lambda delay: None)
    with pytest.raises(PermissionError, match="remains unavailable"):
        runner.save_json(tmp_path / "run_plan.json", {"state": "complete"})
    assert 1 < len(attempts) < 10


def test_train_uses_the_same_plan_settings_as_run_but_does_not_report(execution, monkeypatch):
    from tsbench import progress

    shown = []
    monkeypatch.setattr(progress, "show_status", lambda root: shown.append(root))
    arguments = ["--datasets", "Coffee", "Beef", "--output-dir", str(execution.output)]
    assert cli.main(["train", *arguments]) == 0
    trained_plan = read_plan(execution.output)
    assert execution.stages == ["train", "train"]
    assert all(row["state"] == "trained" for row in trained_plan["runs"].values())
    assert all(
        "stage" not in options and "training_only" not in options
        for _, _, _, options in execution.runs
    )
    assert execution.reports == [] and shown == [str(execution.output)]
    assert cli.main(["run", *arguments]) == 0
    assert read_plan(execution.output)["training"] == trained_plan["training"]
    assert execution.stages[-2:] == ["run", "run"]


def test_frozen_train_configuration_matches_run_defaults():
    config_path = Path(__file__).resolve().parents[1] / "configs" / "study.json"
    run = vars(cli.parse_args(["run", "--config", str(config_path)]))
    train = vars(cli.parse_args(["train", "--config", str(config_path)]))
    assert run.pop("command") == "run" and train.pop("command") == "train"
    assert run == train


def test_repeated_train_loading_failure_keeps_saved_ensemble_directory(execution, monkeypatch):
    from tsbench import progress

    monkeypatch.setattr(progress, "show_status", lambda root: None)
    arguments = ["train", "--datasets", "Coffee", "--output-dir", str(execution.output)]
    assert cli.main(arguments) == 0
    before = read_plan(execution.output)["runs"]["Coffee/seed_0"]
    execution.load_errors.add("Coffee")
    assert cli.main(arguments) == 1
    after = read_plan(execution.output)["runs"]["Coffee/seed_0"]
    assert after["state"] == "failed"
    assert after["output_dir"] == before["output_dir"]


@pytest.fixture
def evaluation(execution, monkeypatch):
    from tsbench import progress

    monkeypatch.setattr(progress, "show_status", lambda root: None)
    assert (
        cli.main(["train", "--datasets", "Coffee", "Beef", "--output-dir", str(execution.output)])
        == 0
    )
    calls, errors, interrupts = [], set(), set()

    def forbidden(*args, **kwargs):
        raise AssertionError(
            "Testing must not train, load data in CLI, or construct a new experiment plan"
        )

    def test_saved(folder, **kwargs):
        calls.append((folder, kwargs))
        name = folder.parts[-3]
        if name in interrupts:
            raise KeyboardInterrupt
        if name in errors:
            raise ValueError(f"missing member checkpoint: {name}")
        return dict(
            dataset=name,
            seed=int(folder.parts[-2].removeprefix("seed_")),
            output_dir=str(folder.resolve()),
        )

    monkeypatch.setattr(runner, "test_experiment", test_saved, raising=False)
    monkeypatch.setattr(runner, "run_experiment", forbidden)
    monkeypatch.setattr(data, "load_dataset", forbidden)
    monkeypatch.setattr(progress, "prepare_plan", forbidden)
    return SimpleNamespace(execution=execution, calls=calls, errors=errors, interrupts=interrupts)


def test_test_command_evaluates_saved_members_without_training_or_new_plan(evaluation):
    execution = evaluation.execution
    before = read_plan(execution.output)
    assert cli.main(["test", "--output-dir", str(execution.output)]) == 0
    assert [folder.parts[-3] for folder, _ in evaluation.calls] == ["Coffee", "Beef"]
    assert all(
        options == dict(data_dir=None, device="auto", batch_size=None)
        for _, options in evaluation.calls
    )
    after = read_plan(execution.output)
    assert before["training"] == after["training"]
    assert all(row["state"] == "complete" for row in after["runs"].values())
    assert len(execution.runs) == 2 and len(execution.loads) == 2
    assert execution.reports == [(str(execution.output), "benchmark")]
    assert json.loads((execution.output / "test_failures.json").read_text()) == []
    # Repeating test recomputes predictions from the same weights; it never trains.
    assert cli.main(["test", "--output-dir", str(execution.output)]) == 0
    assert len(evaluation.calls) == 4 and len(execution.runs) == 2


def test_copied_plan_evaluates_only_inside_the_copy(evaluation, tmp_path):
    from shutil import copytree

    source = evaluation.execution.output
    destination = tmp_path / "copy"
    copytree(source, destination)
    assert cli.main(["test", "--output-dir", str(destination)]) == 0
    assert [folder for folder, _ in evaluation.calls] == [
        destination / "fic_tsc" / name / "seed_0" / "mock" for name in ("Coffee", "Beef")
    ]
    assert all(r["state"] == "trained" for r in read_plan(source)["runs"].values())


def test_test_selection_and_inference_options_use_saved_plan(evaluation):
    execution = evaluation.execution
    assert (
        cli.main(
            [
                "test",
                "--output-dir",
                str(execution.output),
                "--datasets",
                "coffee",
                "--seeds",
                "0",
                "--device",
                "cpu",
                "--batch-size",
                "1",
                "--data-dir",
                "moved-cache",
            ]
        )
        == 0
    )
    assert len(evaluation.calls) == 1
    folder, options = evaluation.calls[0]
    assert folder.parts[-3] == "Coffee"
    assert options == dict(data_dir="moved-cache", device="cpu", batch_size=1)
    assert read_plan(execution.output)["runs"]["Beef/seed_0"]["state"] == "trained"


def test_test_failure_continues_and_can_be_retried_without_training(evaluation):
    execution = evaluation.execution
    evaluation.errors.add("Coffee")
    arguments = ["test", "--output-dir", str(execution.output)]
    assert cli.main(arguments) == 1
    plan = read_plan(execution.output)
    assert plan["runs"]["Coffee/seed_0"]["state"] == "failed"
    assert plan["runs"]["Coffee/seed_0"]["output_dir"].endswith("mock")
    assert plan["runs"]["Beef/seed_0"]["state"] == "complete"
    failures = json.loads((execution.output / "test_failures.json").read_text())
    assert len(failures) == 1 and failures[0]["dataset"] == "Coffee"
    evaluation.errors.clear()
    assert cli.main(arguments) == 0
    assert all(row["state"] == "complete" for row in read_plan(execution.output)["runs"].values())
    assert json.loads((execution.output / "test_failures.json").read_text()) == []
    assert len(execution.runs) == 2


def test_test_interruption_keeps_checkpoint_location_for_restart(evaluation):
    execution = evaluation.execution
    evaluation.interrupts.add("Coffee")
    arguments = ["test", "--output-dir", str(execution.output)]
    assert cli.main(arguments) == 130
    plan = read_plan(execution.output)
    assert plan["runs"]["Coffee/seed_0"]["state"] == "interrupted"
    assert plan["runs"]["Coffee/seed_0"]["output_dir"].endswith("mock")
    assert plan["runs"]["Beef/seed_0"]["state"] == "trained"
    evaluation.interrupts.clear()
    assert cli.main(arguments) == 0
    assert len(execution.runs) == 2


@pytest.mark.parametrize(
    "options",
    [
        ["--datasets", "Fish"],
        ["--seeds", "1"],
        ["--seeds", "-1"],
        ["--batch-size", "0"],
        ["--threads", "0"],
        ["--datasets", "Coffee", "--suite", "smoke"],
    ],
)
def test_test_rejects_unplanned_or_invalid_selection_before_evaluation(evaluation, options):
    execution = evaluation.execution
    with pytest.raises(ValueError):
        cli.main(["test", "--output-dir", str(execution.output), *options])
    assert evaluation.calls == []
    assert all(row["state"] == "trained" for row in read_plan(execution.output)["runs"].values())


def test_test_requires_an_existing_training_plan(execution):
    with pytest.raises(ValueError, match="run train first"):
        cli.main(["test", "--output-dir", str(execution.output)])
    assert execution.loads == [] and execution.runs == []
    assert not execution.output.exists()


def test_test_missing_trained_directory_does_not_fall_back_to_training(evaluation):
    execution = evaluation.execution
    plan = read_plan(execution.output)
    plan["runs"]["Coffee/seed_0"].pop("output_dir")
    runner.save_json(execution.output / "run_plan.json", plan)
    assert cli.main(["test", "--datasets", "Coffee", "--output-dir", str(execution.output)]) == 1
    assert evaluation.calls == []
    assert read_plan(execution.output)["runs"]["Coffee/seed_0"]["state"] == "failed"


def test_test_cannot_read_another_dataset_directory(evaluation):
    execution = evaluation.execution
    plan = read_plan(execution.output)
    plan["runs"]["Coffee/seed_0"]["output_dir"] = plan["runs"]["Beef/seed_0"]["output_dir"]
    runner.save_json(execution.output / "run_plan.json", plan)
    assert cli.main(["test", "--datasets", "Coffee", "--output-dir", str(execution.output)]) == 1
    assert evaluation.calls == []


def test_test_fail_fast_records_error_and_preserves_unvisited_runs(evaluation):
    execution = evaluation.execution
    evaluation.errors.add("Coffee")
    with pytest.raises(ValueError, match="missing member"):
        cli.main(["test", "--output-dir", str(execution.output), "--fail-fast"])
    plan = read_plan(execution.output)
    assert plan["runs"]["Coffee/seed_0"]["state"] == "failed"
    assert plan["runs"]["Beef/seed_0"]["state"] == "trained"
    assert len(evaluation.calls) == 1


@pytest.mark.parametrize(("failure", "status"), [("errors", 1), ("interrupts", 130)])
def test_unsuccessful_retest_keeps_completed_plan(evaluation, failure, status):
    root = evaluation.execution.output
    args = ["test", "--output-dir", str(root)]
    assert cli.main(args) == 0
    plan = root / "run_plan.json"
    before = plan.read_bytes()
    getattr(evaluation, failure).add("Coffee")
    assert cli.main(args) == status
    assert plan.read_bytes() == before
