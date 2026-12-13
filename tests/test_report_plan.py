"""Reporting checks use saved metric fixtures only; no model training or downloads."""

import json

import numpy as np
import pandas as pd

from tsbench.catalog import ANALYSIS10, UCR85, resolve_dataset
from tsbench.report import METRICS, make_report


def save_plan(root, datasets, seeds=(0,), ensemble_size=5, model=None):
    training = {"profile": "benchmark"}
    if model is not None:
        training["model"] = model
    plan = dict(
        datasets=list(datasets),
        seeds=list(seeds),
        epochs=1500,
        ensemble_size=ensemble_size,
        training=training,
        runs={
            f"{name}/seed_{seed}": dict(dataset=name, seed=seed, state="pending")
            for name in datasets
            for seed in seeds
        },
    )
    (root / "run_plan.json").write_text(json.dumps(plan), encoding="utf-8")
    return plan


def add_metrics(root, plan, dataset, seed, accuracy, protocol="same", signature="active"):
    model = plan["training"].get("model", "itime")
    directory = root / model / dataset / f"seed_{seed}" / signature
    directory.mkdir(parents=True, exist_ok=True)
    row = dict(
        model=model,
        dataset=dataset,
        archive=resolve_dataset(dataset)[1],
        seed=seed,
        profile="benchmark",
        protocol_id=protocol,
        ensemble_size=5,
        **{metric: accuracy for metric in METRICS},
    )
    (directory / "metrics.json").write_text(json.dumps(row), encoding="utf-8")
    plan["runs"][f"{dataset}/seed_{seed}"] = dict(
        dataset=dataset, seed=seed, state="complete", output_dir=str(directory.resolve())
    )
    (root / "run_plan.json").write_text(json.dumps(plan), encoding="utf-8")
    return directory


def test_report_uses_only_committed_plan_runs_and_complete_dataset_averages(tmp_path):
    plan = save_plan(tmp_path, ["Coffee", "Beef", "BasicMotions"], seeds=(0, 1))
    add_metrics(tmp_path, plan, "Coffee", 0, 1.0)
    add_metrics(tmp_path, plan, "Coffee", 1, 0.6)
    add_metrics(tmp_path, plan, "Beef", 0, 0.2)
    obsolete = tmp_path / "itime" / "Coffee" / "seed_0" / "obsolete"
    obsolete.mkdir()
    (obsolete / "metrics.json").write_text("{}")
    make_report(tmp_path)
    runs = pd.read_csv(tmp_path / "runs_benchmark.csv")
    assert len(runs) == 3
    assert set(runs.dataset) == {"Coffee", "Beef"}
    coverage = pd.read_csv(tmp_path / "coverage_benchmark.csv").set_index("dataset")
    assert coverage.loc["Coffee", "status"] == "complete"
    assert coverage.loc["Beef", "completed_runs"] == 1
    assert coverage.loc["Beef", "status"] == "partial"
    assert coverage.loc["BasicMotions", "status"] == "pending"
    summary = pd.read_csv(tmp_path / "summary_benchmark.csv").set_index("archive")
    assert np.isclose(summary.loc["UCR", "accuracy_mean"], 0.8)
    assert summary.loc["UCR", "n_datasets"] == 1
    assert summary.loc["UCR", "expected_datasets"] == 2
    assert summary.loc["UEA", "n_datasets"] == 0
    assert not summary.complete.any()


def test_pending_40_dataset_plan_still_writes_coverage_and_archive_targets(tmp_path):
    save_plan(tmp_path, ANALYSIS10 + UCR85[:30])
    make_report(tmp_path)
    coverage = pd.read_csv(tmp_path / "coverage_benchmark.csv")
    assert len(coverage) == 40
    assert coverage.expected_runs.sum() == 40
    assert coverage.completed_runs.sum() == 0
    summary = pd.read_csv(tmp_path / "summary_benchmark.csv").set_index("archive")
    assert summary.loc["UEA", "expected_datasets"] == 10
    assert summary.loc["UCR", "expected_datasets"] == 30
    assert (summary.n_datasets == 0).all()
    assert summary.accuracy_mean.isna().all()
    assert pd.read_csv(tmp_path / "runs_benchmark.csv").empty


def test_wrong_seed_payload_and_wrong_dataset_directory_remain_incomplete(tmp_path):
    plan = save_plan(tmp_path, ["Coffee", "Beef"])
    directory = add_metrics(tmp_path, plan, "Coffee", 0, 0.8)
    path = directory / "metrics.json"
    wrong = json.loads(path.read_text())
    wrong["seed"] = 1
    path.write_text(json.dumps(wrong))
    plan["runs"]["Beef/seed_0"] = dict(
        dataset="Beef", seed=0, state="complete", output_dir=str(directory.resolve())
    )
    (tmp_path / "run_plan.json").write_text(json.dumps(plan))
    make_report(tmp_path)
    coverage = pd.read_csv(tmp_path / "coverage_benchmark.csv")
    assert set(coverage.status) == {"invalid_metrics"}
    assert coverage.completed_runs.sum() == 0
    assert pd.read_csv(tmp_path / "runs_benchmark.csv").empty


def test_repeats_with_different_protocols_are_never_averaged_as_a_complete_dataset(tmp_path):
    plan = save_plan(tmp_path, ["Coffee"], seeds=(0, 1))
    for seed in (0, 1):
        add_metrics(tmp_path, plan, "Coffee", seed, 0.9, protocol=f"protocol_{seed}")
    make_report(tmp_path)
    coverage = pd.read_csv(tmp_path / "coverage_benchmark.csv")
    assert coverage.status.iloc[0] == "inconsistent_protocol"
    assert not coverage.complete.iloc[0]
    summary = pd.read_csv(tmp_path / "summary_benchmark.csv")
    assert (summary.n_datasets == 0).all()


def test_single_experiment_dataset_and_archives_complete_together(tmp_path):
    plan = save_plan(tmp_path, ["Coffee", "BasicMotions"])
    add_metrics(tmp_path, plan, "Coffee", 0, 0.8)
    add_metrics(tmp_path, plan, "BasicMotions", 0, 0.6)
    make_report(tmp_path)
    summary = pd.read_csv(tmp_path / "summary_benchmark.csv").set_index("archive")
    assert summary.complete.all()
    assert summary.loc["UCR", "accuracy_mean"] == 0.8
    assert summary.loc["UEA", "accuracy_mean"] == 0.6
    assert (summary.n_datasets == summary.expected_datasets).all()


def test_trained_but_untested_run_has_coverage_without_invented_scores(tmp_path):
    plan = save_plan(tmp_path, ["Coffee", "Beef"])
    plan["runs"]["Coffee/seed_0"]["state"] = "trained"
    (tmp_path / "run_plan.json").write_text(json.dumps(plan), encoding="utf-8")
    make_report(tmp_path)
    coverage = pd.read_csv(tmp_path / "coverage_benchmark.csv").set_index("dataset")
    assert coverage.loc["Coffee", "status"] == "trained"
    assert coverage.loc["Beef", "status"] == "pending"
    assert coverage.completed_runs.sum() == 0
    assert coverage.accuracy_mean.isna().all()
    summary = pd.read_csv(tmp_path / "summary_benchmark.csv")
    assert (summary.n_datasets == 0).all()


def test_pending_fic_plan_reports_two_uea_six_ucr_without_invented_baseline_rows(tmp_path):
    datasets = [
        "UWaveGestureLibrary",
        "Heartbeat",
        "FaceAll",
        "MiddlePhalanxOutlineAgeGroup",
        "MiddlePhalanxTW",
        "DistalPhalanxOutlineAgeGroup",
        "DistalPhalanxTW",
        "ProximalPhalanxTW",
    ]
    save_plan(tmp_path, datasets, model="fic_tsc")
    make_report(tmp_path)
    coverage = pd.read_csv(tmp_path / "coverage_benchmark.csv")
    summary = pd.read_csv(tmp_path / "summary_benchmark.csv").set_index("archive")
    assert len(coverage) == 8 and set(coverage.model) == {"fic_tsc"}
    assert set(summary.model) == {"fic_tsc"}
    assert summary.loc["UEA", "expected_datasets"] == 2
    assert summary.loc["UCR", "expected_datasets"] == 6
    assert (summary.n_datasets == 0).all()


def test_completed_fic_results_are_aggregated_in_their_own_model_namespace(tmp_path):
    datasets = [
        "UWaveGestureLibrary",
        "Heartbeat",
        "FaceAll",
        "MiddlePhalanxOutlineAgeGroup",
        "MiddlePhalanxTW",
        "DistalPhalanxOutlineAgeGroup",
        "DistalPhalanxTW",
        "ProximalPhalanxTW",
    ]
    plan = save_plan(tmp_path, datasets, model="fic_tsc")
    for index, name in enumerate(datasets):
        add_metrics(tmp_path, plan, name, 0, 0.9 - index * 0.01)
    obsolete = tmp_path / "itime" / "UWaveGestureLibrary" / "seed_0" / "old_baseline"
    obsolete.mkdir(parents=True)
    (obsolete / "metrics.json").write_text("{}")
    make_report(tmp_path)
    runs = pd.read_csv(tmp_path / "runs_benchmark.csv")
    coverage = pd.read_csv(tmp_path / "coverage_benchmark.csv")
    summary = pd.read_csv(tmp_path / "summary_benchmark.csv").set_index("archive")
    assert len(runs) == 8 and set(runs.model) == {"fic_tsc"}
    assert coverage.complete.all() and summary.complete.all()
    assert summary.loc["UEA", "n_datasets"] == 2
    assert summary.loc["UCR", "n_datasets"] == 6
    assert np.isclose(summary.loc["UEA", "accuracy_mean"], (0.9 + 0.89) / 2)
    assert np.isclose(
        summary.loc["UCR", "accuracy_mean"], np.mean([0.88, 0.87, 0.86, 0.85, 0.84, 0.83])
    )


def test_fic_report_rejects_legacy_model_directory_and_wrong_model_payload(tmp_path):
    plan = save_plan(tmp_path, ["Coffee", "Beef"], model="fic_tsc")
    coffee = add_metrics(tmp_path, plan, "Coffee", 0, 0.9)
    beef = add_metrics(tmp_path, plan, "Beef", 0, 0.8)
    baseline = tmp_path / "itime" / "Coffee" / "seed_0" / "same_signature"
    baseline.mkdir(parents=True)
    (baseline / "metrics.json").write_bytes((coffee / "metrics.json").read_bytes())
    plan["runs"]["Coffee/seed_0"]["output_dir"] = str(baseline.resolve())
    wrong = json.loads((beef / "metrics.json").read_text())
    wrong["model"] = "itime"
    (beef / "metrics.json").write_text(json.dumps(wrong))
    (tmp_path / "run_plan.json").write_text(json.dumps(plan))
    make_report(tmp_path)
    coverage = pd.read_csv(tmp_path / "coverage_benchmark.csv")
    assert set(coverage.status) == {"invalid_metrics"}
    assert coverage.completed_runs.sum() == 0
    assert pd.read_csv(tmp_path / "runs_benchmark.csv").empty
