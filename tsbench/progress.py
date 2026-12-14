"""Durable experiment plan and user-readable completion counts."""

import json
from datetime import datetime, timezone
from pathlib import Path

from .storage import record_path, save_json


def prepare_plan(output_dir, names, seeds, options):
    from .catalog import get_datasets

    names = get_datasets(list(names))
    seeds = list(seeds)
    if not names or not seeds:
        raise ValueError("An experiment plan needs at least one dataset and seed")
    single = options.get("single_run", False)
    if single and (len(names) != 1 or len(seeds) != 1):
        raise ValueError("--single-run requires exactly one dataset and one seed")
    runtime = {"single_run", "output_dir", "overwrite", "resume", "checkpoint_every", "log_every"}
    # Dataset selection does not change an individual dataset's training protocol.
    # A later command can request a subset or append datasets to the same plan.
    spec = dict(
        seeds=seeds,
        epochs=options["epochs"],
        ensemble_size=options["ensemble_size"],
        training={k: v for k, v in options.items() if k not in runtime},
    )
    if "data_dir" in options:
        spec["training"]["data_dir"] = record_path(options["data_dir"])
    path = Path(output_dir) / "run_plan.json"
    plan = dict(
        single_run=single,
        datasets=names,
        **spec,
        created_at=datetime.now(timezone.utc).isoformat(),
        runs={},
    )
    if path.exists():
        old = json.loads(path.read_text(encoding="utf-8"))
        compatible = (
            single == old.get("single_run", False)
            and (not single or names == old["datasets"])
            and old["seeds"] == seeds
            and all(
                old["training"].get(k) == v
                for k, v in spec["training"].items()
                if k not in {"device", "data_dir"}
            )
        )
        if compatible:
            plan.update(datasets=old["datasets"], runs=old["runs"], created_at=old["created_at"])
        elif not options.get("overwrite"):
            raise ValueError(
                "A different experiment plan exists. Use --overwrite or another --output-dir."
            )

    for name in names:
        if name not in plan["datasets"]:
            plan["datasets"].append(name)
        for seed in seeds:
            plan["runs"].setdefault(
                f"{name}/seed_{seed}", dict(dataset=name, seed=seed, state="pending")
            )
    save_json(path, plan)
    return plan


def update_plan(output_root, plan, name, seed, state, **details):
    if "output_dir" in details:
        folder = planned_folder(
            output_root, details["output_dir"], plan_model(plan), name, seed, plan
        )
        if folder is not None:
            details["output_dir"] = record_path(folder)
    plan["runs"][f"{name}/seed_{seed}"] = dict(
        dataset=name,
        seed=seed,
        state=state,
        updated_at=datetime.now(timezone.utc).isoformat(),
        **details,
    )
    save_json(Path(output_root) / "run_plan.json", plan)


def plan_model(plan, default="itime"):
    from .models import canonical_model

    return canonical_model(plan.get("training", {}).get("model", default))


def planned_folder(root, output, model, dataset, seed, plan):
    """Rebase the recorded run on the current plan directory, even after a move."""
    root = Path(root).resolve()
    saved = Path(str(output).replace("\\", "/"))
    if plan.get("single_run"):
        if plan["datasets"] != [dataset] or plan["seeds"] != [seed]:
            return None
        return root if (root / "config.json").is_file() or saved.resolve() == root else None

    # Retain the recorded configuration ID, never pick a sibling by timestamp.
    suffix = Path(model) / dataset / f"seed_{seed}"
    if saved.parent.parts[-3:] != suffix.parts:
        return None
    expected = root / suffix
    folder = (expected / saved.name).resolve()
    return folder if folder.is_relative_to(root) and folder.parent == expected else None


def _run_folder(root, row, model, plan):
    if not row.get("output_dir"):
        return None
    return planned_folder(root, row["output_dir"], model, row["dataset"], row["seed"], plan)


def show_status(output_dir):
    root = Path(output_dir)
    path = root / "run_plan.json"
    if not path.exists():
        print(f"No experiment plan in {root}; start python main.py train first.")
        return
    plan = json.loads(path.read_text(encoding="utf-8"))
    model = plan_model(plan)
    runs = list(plan["runs"].values())
    done = failed = members = trained = 0
    for row in runs:
        folder = _run_folder(root, row, model, plan)
        failed += row["state"] == "failed"
        if not folder:
            continue
        if (folder / "training_result.json").is_file():
            members += plan["ensemble_size"]
            trained += 1
            done += row["state"] == "complete" and (folder / "metrics.json").is_file()
        else:
            members += sum(
                (folder / f"member_{i}" / "training_complete.json").is_file()
                for i in range(plan["ensemble_size"])
            )
    expected = len(runs) * plan["ensemble_size"]
    print(
        f"Model: {model}; datasets: {len(plan['datasets'])}; repeats: {len(plan['seeds'])}; "
        f"ensemble: {plan['ensemble_size']}; epochs: {plan['epochs']}"
    )
    print(
        f"Completed dataset/repeat runs: {done}/{len(runs)}; failed: {failed}; "
        f"completed networks: {members}/{expected}"
    )
    print(f"Trained ensembles: {trained}/{len(runs)}; tested ensembles: {done}/{len(runs)}")
    for row in runs:
        if row["state"] not in {"running", "testing", "trained", "interrupted", "failed"}:
            continue
        print(f"{row['state'].upper()}: {row['dataset']} seed={row['seed']} {row.get('error', '')}")
        folder = _run_folder(root, row, model, plan)
        if not folder:
            continue
        for member in range(plan["ensemble_size"]):
            status = folder / f"member_{member}" / "training_status.json"
            if not status.exists():
                continue
            try:
                data = json.loads(status.read_text(encoding="utf-8"))
                print(
                    f"  {status.parent.name}: {data['state']}, saved epoch "
                    f"{data['epoch']}/{data['target_epochs']} (UTC {data['updated_at']})"
                )
            except (ValueError, OSError, KeyError):
                print(f"  {status.parent.name}: status file unavailable; retry status later")
