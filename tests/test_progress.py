"""Experiment bookkeeping tests use tiny JSON fixtures, never training."""

import json

import pytest

from tsbench import progress, runner


@pytest.fixture(autouse=True)
def stable_revision(monkeypatch):
    monkeypatch.setattr(runner, "code_revision", lambda: "progress-test-code")


def options(**overrides):
    result = dict(
        epochs=1500,
        ensemble_size=5,
        batch_size=64,
        lr=0.001,
        seed=0,
        resume=True,
        overwrite=False,
        checkpoint_every=50,
        log_every=50,
    )
    result.update(overrides)
    return result


def write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_existing_plan_keeps_states_and_allows_runtime_control_changes(tmp_path):
    plan = progress.prepare_plan(tmp_path, ["Coffee", "Beef"], [0], options())
    output = tmp_path / "itime" / "Coffee" / "seed_0" / "selected"
    progress.update_plan(tmp_path, plan, "Coffee", 0, "interrupted", output_dir=str(output))
    restored = progress.prepare_plan(
        tmp_path,
        ["Coffee", "Beef"],
        [0],
        options(checkpoint_every=10, log_every=1, resume=False, overwrite=True),
    )
    assert restored["plan_id"] == plan["plan_id"]
    assert restored["runs"]["Coffee/seed_0"]["state"] == "interrupted"
    assert restored["runs"]["Coffee/seed_0"]["output_dir"] == str(output)
    assert restored["runs"]["Beef/seed_0"]["state"] == "pending"


@pytest.mark.parametrize(
    "names,seeds,settings",
    [
        (["Coffee", "Beef"], [1], options()),
        (["Coffee", "Beef"], [0], options(epochs=2)),
        (["Coffee", "Beef"], [0], options(ensemble_size=1)),
        (["Coffee", "Beef"], [0], options(batch_size=32)),
        (["Coffee", "Beef"], [0], options(model="fic_tsc")),
        (["Coffee", "Beef"], [0], options(fic_epsilon=2.0)),
    ],
)
def test_changed_experiment_cannot_reuse_old_plan(tmp_path, names, seeds, settings):
    progress.prepare_plan(tmp_path, ["Coffee", "Beef"], [0], options())
    with pytest.raises(ValueError, match="different"):
        progress.prepare_plan(tmp_path, names, seeds, settings)


def test_code_change_rejects_resume_into_old_plan(tmp_path, monkeypatch):
    progress.prepare_plan(tmp_path, ["Coffee"], [0], options())
    monkeypatch.setattr(runner, "code_revision", lambda: "different-code")
    with pytest.raises(ValueError, match="different"):
        progress.prepare_plan(tmp_path, ["Coffee"], [0], options())


def test_dataset_subsets_and_expansion_preserve_completed_runs_and_protocol(tmp_path):
    names = [
        "UWaveGestureLibrary",
        "Heartbeat",
        "FaceAll",
        "MiddlePhalanxOutlineAgeGroup",
        "MiddlePhalanxTW",
        "DistalPhalanxOutlineAgeGroup",
        "DistalPhalanxTW",
        "ProximalPhalanxTW",
    ]
    settings = options(model="fic_tsc", batch_size=None, lr=0.005)
    plan = progress.prepare_plan(tmp_path, names[:1], [0], settings)
    folder = tmp_path / "fic_tsc" / names[0] / "seed_0" / "active"
    progress.update_plan(tmp_path, plan, names[0], 0, "trained", output_dir=str(folder))
    expanded = progress.prepare_plan(tmp_path, list(reversed(names)), [0], settings)
    assert expanded["plan_id"] == plan["plan_id"]
    assert expanded["datasets"] == [
        names[0],
        *[name for name in reversed(names) if name != names[0]],
    ]
    assert len(expanded["runs"]) == 8
    assert expanded["runs"][f"{names[0]}/seed_0"]["state"] == "trained"
    assert expanded["runs"][f"{names[0]}/seed_0"]["output_dir"] == str(folder)
    assert all(expanded["runs"][f"{name}/seed_0"]["state"] == "pending" for name in names[1:])
    subset = progress.prepare_plan(tmp_path, ["heartbeat"], [0], settings)
    assert subset["plan_id"] == expanded["plan_id"]
    assert subset["datasets"] == expanded["datasets"]
    assert subset["runs"] == expanded["runs"]


def test_compatible_legacy_dataset_dependent_plan_id_is_migrated(tmp_path):
    plan = progress.prepare_plan(tmp_path, ["Coffee", "Beef"], [0], options())
    expected_id = plan["plan_id"]
    plan["plan_id"] = "old-dataset-dependent-id"
    plan["runs"]["Coffee/seed_0"]["state"] = "trained"
    write_json(tmp_path / "run_plan.json", plan)
    restored = progress.prepare_plan(tmp_path, ["Coffee"], [0], options())
    assert restored["plan_id"] == expected_id
    assert restored["datasets"] == ["Coffee", "Beef"]
    assert restored["runs"]["Coffee/seed_0"]["state"] == "trained"
    assert json.loads((tmp_path / "run_plan.json").read_text())["plan_id"] == expected_id


def test_status_counts_only_active_recorded_member_directories(tmp_path, capsys):
    plan = progress.prepare_plan(tmp_path, ["Coffee", "Beef"], [0], options())
    active = tmp_path / "itime" / "Coffee" / "seed_0" / "active"
    stale = tmp_path / "itime" / "Coffee" / "seed_0" / "old_signature"
    complete = {"result": {"epochs_trained": 1500}}
    for directory in (active, stale):
        for member in range(5):
            write_json(directory / f"member_{member}" / "training_complete.json", complete)
    write_json(active / "metrics.json", {"dataset": "Coffee", "seed": 0})
    progress.update_plan(tmp_path, plan, "Coffee", 0, "complete", output_dir=str(active))
    progress.update_plan(tmp_path, plan, "Beef", 0, "failed", error="fake download error")
    progress.show_status(tmp_path)
    text = capsys.readouterr().out
    assert "1/2" in text and "5/10" in text
    assert "FAILED" in text and "Beef" in text and "fake download error" in text
    assert "10/10" not in text


def test_interrupted_member_status_is_visible(tmp_path, capsys):
    plan = progress.prepare_plan(tmp_path, ["Coffee"], [0], options())
    active = tmp_path / "itime" / "Coffee" / "seed_0" / "active"
    write_json(
        active / "member_2" / "training_status.json",
        dict(state="running", epoch=50, target_epochs=1500, updated_at="test-UTC"),
    )
    progress.update_plan(tmp_path, plan, "Coffee", 0, "interrupted", output_dir=str(active))
    progress.show_status(tmp_path)
    text = capsys.readouterr().out
    assert "Coffee" in text and "member_2" in text and "50/1500" in text


def test_status_without_plan_is_read_only(tmp_path, capsys):
    progress.show_status(tmp_path)
    assert "No " in capsys.readouterr().out
    assert list(tmp_path.iterdir()) == []


def test_trained_but_untested_ensemble_and_partial_members_are_distinguished(tmp_path, capsys):
    plan = progress.prepare_plan(tmp_path, ["Coffee", "Beef"], [0], options())
    for name, count in [("Coffee", 5), ("Beef", 2)]:
        folder = tmp_path / "itime" / name / "seed_0" / "active"
        for member in range(count):
            write_json(
                folder / f"member_{member}" / "training_complete.json",
                {"result": {"epochs_trained": 1500}},
            )
        progress.update_plan(
            tmp_path,
            plan,
            name,
            0,
            "trained" if count == 5 else "failed",
            output_dir=str(folder),
            error="" if count == 5 else "interrupted training",
        )
    progress.show_status(tmp_path)
    text = capsys.readouterr().out
    assert "Trained ensembles: 1/2; tested ensembles: 0/2" in text
    assert "completed networks: 7/10" in text
    assert "TRAINED: Coffee" in text


def test_completed_training_remains_counted_after_a_failed_test(tmp_path, capsys):
    plan = progress.prepare_plan(tmp_path, ["Coffee"], [0], options())
    folder = tmp_path / "itime" / "Coffee" / "seed_0" / "active"
    for member in range(5):
        write_json(
            folder / f"member_{member}" / "training_complete.json",
            {"result": {"epochs_trained": 1500}},
        )
    progress.update_plan(
        tmp_path, plan, "Coffee", 0, "failed", output_dir=str(folder), error="test unavailable"
    )
    progress.show_status(tmp_path)
    text = capsys.readouterr().out
    assert "Trained ensembles: 1/1; tested ensembles: 0/1" in text
    assert "FAILED" in text and "test unavailable" in text


def test_fic_status_uses_fic_namespace_and_ignores_old_baseline_directories(tmp_path, capsys):
    plan = progress.prepare_plan(
        tmp_path,
        ["UWaveGestureLibrary", "Heartbeat"],
        [0],
        options(model="fic_tsc", batch_size=None),
    )
    active = tmp_path / "fic_tsc" / "UWaveGestureLibrary" / "seed_0" / "active"
    old_baseline = tmp_path / "itime" / "Heartbeat" / "seed_0" / "old"
    for folder in (active, old_baseline):
        for member in range(5):
            write_json(
                folder / f"member_{member}" / "training_complete.json",
                {"result": {"epochs_trained": 1500}},
            )
    progress.update_plan(
        tmp_path, plan, "UWaveGestureLibrary", 0, "trained", output_dir=str(active)
    )
    progress.update_plan(tmp_path, plan, "Heartbeat", 0, "complete", output_dir=str(old_baseline))
    write_json(old_baseline / "metrics.json", {"model": "itime"})
    progress.show_status(tmp_path)
    text = capsys.readouterr().out
    assert "Model: fic_tsc" in text
    assert "completed networks: 5/10" in text
    assert "Trained ensembles: 1/2; tested ensembles: 0/2" in text


def test_status_does_not_count_another_datasets_recorded_directory_twice(tmp_path, capsys):
    plan = progress.prepare_plan(tmp_path, ["Coffee", "Beef"], [0], options())
    folder = tmp_path / "itime" / "Coffee" / "seed_0" / "active"
    for member in range(5):
        write_json(
            folder / f"member_{member}" / "training_complete.json",
            {"result": {"epochs_trained": 1500}},
        )
    for name in ("Coffee", "Beef"):
        progress.update_plan(tmp_path, plan, name, 0, "trained", output_dir=str(folder))
    progress.show_status(tmp_path)
    assert "completed networks: 5/10" in capsys.readouterr().out
