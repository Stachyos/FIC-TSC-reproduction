"""Durable experiment plan and user-readable completion counts."""

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path


def prepare_plan(output_dir, names, seeds, options):
    from .catalog import get_datasets
    from .runner import code_revision, save_json

    names = get_datasets(list(names))
    seeds = list(seeds)
    if not names or not seeds:
        raise ValueError("An experiment plan needs at least one dataset and seed")
    single = options.get("single_run", False)
    if single and (len(names) != 1 or seeds != [0]):
        raise ValueError("--single-run requires exactly one dataset and seed 0")
    runtime = {"single_run", "output_dir", "overwrite", "resume", "checkpoint_every", "log_every"}
    # Dataset selection does not change an individual dataset's training protocol.
    # A later command can request a subset or append datasets to the same plan.
    spec = dict(
        seeds=seeds,
        epochs=options["epochs"],
        ensemble_size=options["ensemble_size"],
        code_revision=code_revision(),
        training={k: v for k, v in options.items() if k not in runtime},
    )
    plan_id = hashlib.sha256(json.dumps(spec, sort_keys=True, default=str).encode()).hexdigest()[
        :16
    ]
    path = Path(output_dir) / "run_plan.json"
    if path.exists():
        old = json.loads(path.read_text(encoding="utf-8"))
        if single != old.get("single_run", False) or (single and names != old["datasets"]):
            raise ValueError("This output directory already has a different experiment plan")
        if any(old.get(key) != value for key, value in spec.items()):
            raise ValueError(
                "This output directory already has a different experiment plan. "
                "Keep training settings/code unchanged when resuming, or use a separate --output-dir."
            )
        changed = old.get("plan_id") != plan_id
        for name in names:
            if name not in old["datasets"]:
                old["datasets"].append(name)
                changed = True
            for seed in seeds:
                key = f"{name}/seed_{seed}"
                if key not in old["runs"]:
                    old["runs"][key] = dict(dataset=name, seed=seed, state="pending")
                    changed = True
        if changed:
            old["plan_id"] = plan_id
            old["updated_at"] = datetime.now(timezone.utc).isoformat()
            save_json(path, old)
        return old
    if single and path.parent.exists() and any(path.parent.iterdir()):
        raise ValueError("A new single run needs an empty directory")
    plan = dict(
        single_run=single,
        plan_id=plan_id,
        datasets=names,
        **spec,
        created_at=datetime.now(timezone.utc).isoformat(),
        runs={
            f"{name}/seed_{seed}": dict(dataset=name, seed=seed, state="pending")
            for name in names
            for seed in seeds
        },
    )
    save_json(path, plan)
    return plan


def update_plan(output_root, plan, name, seed, state, **details):
    from .runner import save_json

    plan["runs"][f"{name}/seed_{seed}"] = dict(
        dataset=name,
        seed=seed,
        state=state,
        updated_at=datetime.now(timezone.utc).isoformat(),
        **details,
    )
    save_json(Path(output_root) / "run_plan.json", plan)


def _plan_model(plan):
    model = plan.get("training", {}).get("model") or "itime"
    if model not in {"itime", "fic_tsc"}:
        raise ValueError(f"Unsupported model in the experiment plan: {model}")
    return model


def planned_folder(root, output, model, dataset, seed, plan):
    """Check a plan entry before reading metrics or weights from its directory."""
    folder = Path(output).resolve()
    root = Path(root).resolve()
    if plan.get("single_run"):
        valid = folder == root and plan["datasets"] == [dataset] and plan["seeds"] == [seed] == [0]
        return folder if valid else None
    expected = root / model / dataset / f"seed_{seed}"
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
    model = _plan_model(plan)
    runs = list(plan["runs"].values())
    done = failed = members = trained = 0
    for row in runs:
        folder = _run_folder(root, row, model, plan)
        if row["state"] == "complete" and folder and (folder / "metrics.json").is_file():
            done += 1
        failed += row["state"] == "failed"
        if not folder:
            continue
        row_members = 0
        for member in range(plan["ensemble_size"]):
            marker = folder / f"member_{member}" / "training_complete.json"
            if not marker.exists():
                continue
            try:
                payload = json.loads(marker.read_text(encoding="utf-8"))
                if payload.get("result", {}).get("epochs_trained", 0) > 0:
                    members += 1
                    row_members += 1
            except (ValueError, OSError):
                pass
        trained += row_members == plan["ensemble_size"]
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
