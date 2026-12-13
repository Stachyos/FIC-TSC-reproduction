"""Aggregate repeats first, then average complete datasets equally."""

import json
from pathlib import Path

import pandas as pd

from .progress import _plan_model, planned_folder

METRICS = ["accuracy", "balanced_accuracy", "f1_macro", "precision_macro", "recall_macro"]
KEYS = ["model", "archive", "profile", "protocol_id", "dataset"]


def _scalar_record(row):
    return {key: value for key, value in row.items() if not isinstance(value, (list, dict))}


def _dataset_archive(name):
    from .catalog import resolve_dataset

    return resolve_dataset(name)[1]


def _planned_records(root, plan, profile):
    """Use the committed output of each planned run, never a glob of old signatures."""
    records, coverage = [], []
    expected_seeds = list(dict.fromkeys(plan["seeds"]))
    plan_profile = plan.get("training", {}).get("profile", "benchmark")
    model = _plan_model(plan)
    for dataset in plan["datasets"]:
        valid, states, errors = [], [], []
        for seed in expected_seeds:
            run = plan["runs"].get(f"{dataset}/seed_{seed}", {})
            state = run.get("state", "pending")
            states.append(state)
            if state != "complete":
                if run.get("error"):
                    errors.append(f"seed {seed}: {run['error']}")
                continue
            try:
                if run.get("dataset") != dataset or run.get("seed") != seed:
                    raise ValueError("run identity does not match its plan entry")
                if not run.get("output_dir"):
                    raise ValueError("completed run has no output_dir")
                directory = planned_folder(root, run["output_dir"], model, dataset, seed, plan)
                if directory is None:
                    raise ValueError("output_dir is not this planned dataset/repeat")
                path = directory / "metrics.json"
                row = json.loads(path.read_text(encoding="utf-8"))
                if (
                    row.get("dataset") != dataset
                    or row.get("seed") != seed
                    or row.get("model") != model
                ):
                    raise ValueError("metrics do not match the planned dataset/repeat/model")
                if row.get("archive") != _dataset_archive(dataset):
                    raise ValueError("metrics archive does not match the planned dataset")
                if row.get("profile") != plan_profile:
                    raise ValueError("metrics profile does not match the plan")
                if "ensemble_size" in row and row["ensemble_size"] != plan["ensemble_size"]:
                    raise ValueError("metrics ensemble size does not match the plan")
                if not row.get("protocol_id") or any(metric not in row for metric in METRICS):
                    raise ValueError("metrics are missing protocol or scores")
                if profile != "all" and row["profile"] != profile:
                    states[-1] = "profile_mismatch"
                    continue
                valid.append(_scalar_record(row))
            except (OSError, ValueError, KeyError, TypeError) as exc:
                states[-1] = "invalid_metrics"
                errors.append(f"seed {seed}: {exc}")
        records.extend(valid)
        protocols = {row["protocol_id"] for row in valid}
        complete = len(valid) == len(expected_seeds) and len(protocols) == 1
        if complete:
            status = "complete"
        elif len(protocols) > 1:
            status = "inconsistent_protocol"
        elif valid:
            status = "partial"
        elif "invalid_metrics" in states:
            status = "invalid_metrics"
        elif "failed" in states:
            status = "failed"
        elif "running" in states:
            status = "running"
        elif "testing" in states:
            status = "testing"
        elif "interrupted" in states:
            status = "interrupted"
        elif "trained" in states:
            status = (
                "trained"
                if all(state in {"trained", "complete"} for state in states)
                else "partially_trained"
            )
        elif "profile_mismatch" in states:
            status = "profile_mismatch"
        else:
            status = "pending"
        row = dict(
            model=model,
            dataset=dataset,
            archive=_dataset_archive(dataset),
            profile=plan_profile,
            expected_runs=len(expected_seeds),
            completed_runs=len(valid),
            complete=complete,
            status=status,
            protocol_id=next(iter(protocols)) if len(protocols) == 1 else None,
            missing_seeds=" ".join(
                str(seed)
                for seed in expected_seeds
                if seed not in {record["seed"] for record in valid}
            ),
            error="; ".join(errors),
        )
        for metric in METRICS:
            row[f"{metric}_mean"] = (
                sum(record[metric] for record in valid) / len(valid) if valid else None
            )
        coverage.append(row)
    return records, pd.DataFrame(coverage)


def _aggregate(records):
    frame = pd.DataFrame(records)
    grouped = frame.groupby(KEYS, dropna=False)[METRICS].agg(["mean", "std", "count"])
    grouped.columns = ["_".join(column) for column in grouped.columns]
    return frame, grouped.reset_index()


def _plan_summary(grouped, coverage, plan):
    """An archive average uses only datasets with every requested repeat complete."""
    columns = [metric + "_mean" for metric in METRICS]
    complete = coverage[coverage["complete"]]
    protocols = sorted(set(grouped["protocol_id"])) if len(grouped) else [None]
    archive_counts = coverage.groupby("archive").size()
    records = []
    model = _plan_model(plan)
    for protocol in protocols:
        for archive, expected in archive_counts.items():
            selected = complete[(complete.archive == archive) & (complete.protocol_id == protocol)]
            count = len(selected)
            row = dict(
                model=model,
                archive=archive,
                profile=plan.get("training", {}).get("profile", "benchmark"),
                protocol_id=protocol,
                n_datasets=count,
                expected_datasets=int(expected),
                complete=count == expected,
                status="complete" if count == expected else "partial",
            )
            row.update({column: selected[column].mean() for column in columns})
            records.append(row)
    return pd.DataFrame(records)


def make_report(root, profile="benchmark"):
    root = Path(root)
    plan_path = root / "run_plan.json"
    plan = json.loads(plan_path.read_text(encoding="utf-8")) if plan_path.exists() else None
    if plan is not None:
        records, coverage = _planned_records(root, plan, profile)
        coverage.to_csv(root / f"coverage_{profile}.csv", index=False)
    else:
        records = []
        for path in root.glob("*/*/seed_*/*/metrics.json"):
            row = json.loads(path.read_text(encoding="utf-8"))
            if profile != "all" and row["profile"] != profile:
                continue
            records.append(_scalar_record(row))
        if not records:
            print(f"No completed {profile} runs under {root}")
            return
    if records:
        frame, grouped = _aggregate(records)
    else:
        frame = pd.DataFrame(columns=KEYS + ["seed"] + METRICS)
        grouped = pd.DataFrame(
            columns=KEYS
            + [f"{metric}_{stat}" for metric in METRICS for stat in ("mean", "std", "count")]
        )
    frame.to_csv(root / f"runs_{profile}.csv", index=False)
    if plan is not None:
        availability = coverage[
            ["model", "dataset", "protocol_id", "expected_runs", "completed_runs", "complete"]
        ]
        grouped = grouped.merge(availability, on=["model", "dataset", "protocol_id"], how="left")
        grouped["complete"] = grouped["complete"].eq(True)
        summary = _plan_summary(grouped, coverage, plan)
        summary.to_csv(root / f"summary_{profile}.csv", index=False)
        print(
            f"Planned datasets complete: {int(coverage['complete'].sum())}/{len(coverage)}; "
            f"completed dataset/repeat runs: {int(coverage['completed_runs'].sum())}/{int(coverage['expected_runs'].sum())}"
        )
        print(summary.to_string(index=False))
        print(
            "Partial archive averages include only datasets with all requested repeats complete. See coverage CSV for pending/failed datasets."
        )
    else:
        columns = [metric + "_mean" for metric in METRICS]
        summary = grouped.groupby(KEYS[:-1], dropna=False)[columns].mean()
        summary["n_datasets"] = grouped.groupby(KEYS[:-1]).size()
        summary.to_csv(root / f"summary_{profile}.csv")
        print(summary.to_string())
        print("n_datasets shows coverage; partial runs are not full-paper averages.")
    grouped.to_csv(root / f"per_dataset_{profile}.csv", index=False)
