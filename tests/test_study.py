"""Exercise the project plan without training or requiring saved results."""

from collections import Counter
import json

import pytest

from experiments import layout, reports, study
from tsbench import cli


@pytest.fixture
def empty_study(tmp_path, monkeypatch):
    for module in (layout, study, reports):
        monkeypatch.setattr(module, "ROOT", tmp_path / "final_epoch")
    monkeypatch.setattr(layout, "RESULTS", tmp_path)
    return tmp_path / "final_epoch"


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
    for _, name, _ in layout.DATASETS:
        assert all((name, eps, None) in seen for eps in (None, 2, 4, 10, 20))


def test_plan_and_status_cannot_launch_jobs(empty_study, monkeypatch):
    monkeypatch.setattr(study.subprocess, "run", lambda *a, **kw: pytest.fail("started training"))
    for action in ("plan", "status"):
        assert cli.main(["study", action]) == 0
    assert not empty_study.exists()


def test_trained_plan_gets_evaluation_only(empty_study):
    empty_study.mkdir()
    (empty_study / "run_plan.json").write_text(
        json.dumps({"runs": {"Heartbeat/seed_0": {"state": "trained"}}})
    )
    job = study.ensemble("main", "Heartbeat", empty_study, 2)
    assert job.command[2] == "test"


def test_ambiguous_pair_is_never_selected_by_score(empty_study):
    for name in ("one", "two"):
        pair = empty_study.parent / "tslib" / f"hb_timesnet_e2_s0_final-epoch_{name}"
        pair.mkdir(parents=True)
        (pair / "comparison.csv").touch()
    with pytest.raises(ValueError, match="Multiple results"):
        layout.pair_root("HB", "TimesNet")


def test_archived_and_other_threshold_timings_are_excluded(empty_study):
    for eps in (4, 10):
        run = empty_study / f"hb_ours_eps{eps}_local_20261213"
        run.mkdir(parents=True)
        (run / "result.json").touch()
    assert layout.timing_root("HB", "fic") is None


def test_timing_subdirectories_never_supply_training_runs(empty_study):
    for method in ("ours", "sam_vs"):
        folder = empty_study / f"hb_{method}_eps4_local_20261213" / "training"
        folder.mkdir(parents=True)
        (folder / "run_plan.json").touch()
    assert layout.sam_root("HB") == empty_study / "sam" / "hb"
    assert layout.condition_root("Heartbeat", "heartbeat_figure5", 4) == (
        empty_study / "heartbeat_figure5" / "eps4"
    )


def test_wrong_checkpoint_rule_is_rejected(empty_study):
    folder = empty_study / "old"
    folder.mkdir(parents=True)
    (empty_study / "run_plan.json").write_text(
        json.dumps({"runs": {"Heartbeat/seed_0": {"state": "complete", "output_dir": str(folder)}}})
    )
    (folder / "config.json").write_text(
        json.dumps(
            dict(
                dataset="Heartbeat",
                archive="UEA",
                model="fic_tsc",
                seed=0,
                epochs=1500,
                ensemble_size=5,
                checkpoint_metric="train_loss",
            )
        )
    )
    with pytest.raises(ValueError, match="checkpoint_metric"):
        layout.checked_run(empty_study, "Heartbeat", 2)
