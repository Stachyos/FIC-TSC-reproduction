"""Plan missing work without changing existing weights or choosing by TEST score."""

import os
import subprocess
import sys
from dataclasses import dataclass
from importlib import import_module
from uuid import uuid4

from tsbench.storage import record_path

from . import layout
from .layout import (
    DATASETS,
    EPSILONS,
    MODELS,
    REPO,
    condition_root,
    main_runs,
    pair_root,
    read_json,
    timing_root,
)


@dataclass(frozen=True)
class Job:
    stage: str
    dataset: str
    label: str
    # Empty commands represent existing outputs.
    command: tuple = ()
    trains_pair: bool = False


def ensemble(stage, dataset, root, epsilon, *, sam=False):
    label = "SAM" if sam else ("baseline" if epsilon is None else f"eps{epsilon}")
    plan_file = root / "run_plan.json"
    if plan_file.exists():
        plan = read_json(plan_file)
        entry = plan["runs"].get(f"{dataset}/seed_0", {})
        state = entry.get("state")
        if state == "complete":
            files = ("metrics.json", "probabilities.npy", "test_predictions.csv")
            weights = (root / f"member_{i}/best.pt" for i in range(plan["ensemble_size"]))
            if all((root / name).is_file() for name in files) and all(p.is_file() for p in weights):
                return Job(stage, dataset, label)
        if state in {"complete", "trained", "testing"} or (root / "training_result.json").is_file():
            return Job(
                stage,
                dataset,
                label,
                (
                    sys.executable,
                    "main.py",
                    "test",
                    "--output-dir",
                    record_path(root),
                    "--datasets",
                    dataset,
                    "--fail-fast",
                ),
            )
    flags = ["--no-fic"] if epsilon is None else ["--fic-epsilon", str(epsilon)]
    if sam:
        flags.extend(["--sam-rho", "0.05"])
    return Job(
        stage,
        dataset,
        label,
        (
            sys.executable,
            "main.py",
            "run",
            "--config",
            "configs/study.json",
            "--single-run",
            "--datasets",
            dataset,
            *flags,
            "--output-dir",
            record_path(root),
            "--fail-fast",
        ),
        trains_pair=not sam and dataset in DATASETS.values() and epsilon in (None, 2),
    )


def ensemble_runs():
    main = main_runs()
    for dataset in main:
        yield "main", dataset, condition_root(dataset, 2), 2
    for dataset in DATASETS.values():
        for epsilon in (None, *EPSILONS):
            if epsilon == 2 and dataset in main:
                continue
            yield "ablation", dataset, condition_root(dataset, epsilon), epsilon
        yield "sam", dataset, condition_root(dataset, sam=True), None


def evaluate_saved(tslib_python=None):
    """Recompute all predictions with the supplied weights, keeping the measured timings."""
    import torch

    from tsbench.runner import test_experiment

    from .backbones.run_pair import evaluate_pair

    torch.set_num_threads(4)
    for _, _, folder, _ in ensemble_runs():
        test_experiment(folder)
    for model in MODELS:
        for dataset in DATASETS.values():
            print(f"Testing {model} / {dataset}", flush=True)
            evaluate_pair(pair_root(dataset, model), model, dataset, python=tslib_python)


def jobs(tslib_python=None):
    for stage, dataset, root, epsilon in ensemble_runs():
        yield ensemble(stage, dataset, root, epsilon, sam=stage == "sam")

    tslib_python = tslib_python or layout.backbone_python()
    for model in MODELS:
        for dataset in DATASETS.values():
            if layout.pair_ready(pair_root(dataset, model)):
                yield Job("backbones", dataset, model)
            else:
                yield Job(
                    "backbones",
                    dataset,
                    model,
                    (
                        tslib_python,
                        "-m",
                        "experiments.backbones.run_pair",
                        "--model",
                        model,
                        "--dataset",
                        dataset,
                        "--seed",
                        "0",
                        "--epsilon",
                        "2",
                    ),
                )

    for dataset in DATASETS.values():
        for method in ("fic", "sam"):
            if layout.timing_ready(timing_root(dataset, method)):
                yield Job("timing", dataset, method)
            else:
                source = (
                    condition_root(dataset, 2)
                    if method == "fic"
                    else condition_root(dataset, sam=True)
                )
                yield Job(
                    "timing",
                    dataset,
                    method,
                    (
                        sys.executable,
                        "-m",
                        "experiments.timing",
                        "--method",
                        method,
                        "--dataset",
                        dataset,
                        "--reuse-training",
                        record_path(source),
                    ),
                )


def full_plan(tslib_python=None):
    from .preliminary.config import OUTPUTS, output_ready

    core = list(jobs(tslib_python))
    plan = []
    for name, files in OUTPUTS.items():
        command = ()
        if not all(output_ready(path) for path in files):
            command = (sys.executable, "-m", f"experiments.preliminary.analysis.{name}")
            if name == "revin_effectiveness":
                command += ("--device", "cuda")
        plan.append(Job("preliminary", name, "", command))

    plan.extend(core)
    changed = [job for job in core if job.command]
    refresh_plots = {
        "fisher": any(
            job.stage in {"main", "ablation"} and job.dataset == "Heartbeat" for job in changed
        ),
        "paper": any(job.dataset == "revin_effectiveness" and job.command for job in plan),
        "backbones": any(job.stage == "backbones" for job in changed),
        "ablation": any(
            job.stage in {"main", "ablation"} and job.dataset in DATASETS.values()
            for job in changed
        ),
    }
    refresh_models = any(job.trains_pair for job in changed)
    for name, files in layout.FIGURE_OUTPUTS.items():
        refresh = refresh_plots.get(name, refresh_models)
        command = ()
        if refresh or any(not (layout.RESULTS / f).is_file() for f in files):
            command = (sys.executable, "-m", f"experiments.figures.{name}")
            if name in {"sharpness", "landscape"}:
                refresh_plots["paper"] = True
            if name == "flatness" and not refresh:
                command += ("--reuse",)
        if name == "flatness":
            plan.append(Job("flatness", "parameter search", "", command))
        elif name == "fisher":
            plan.append(Job("fisher", "Heartbeat", "", command))
        else:
            plan.append(Job("figures", name, "", command))
    return plan


def figures():
    for name in layout.FIGURE_OUTPUTS:
        import_module(f"experiments.figures.{name}").main()


def isolated_study(action, fresh, results_dir, tslib_python):
    """Start the CLI with one results root, without changing the parent process."""
    if fresh and action not in {"plan", "run"}:
        raise ValueError("--fresh is only valid for study plan or study run")
    if results_dir is None:
        results_dir = REPO / ".local/studies" / uuid4().hex[:12]
    root = results_dir.resolve()
    if fresh:
        if root.exists() and (not root.is_dir() or any(root.iterdir())):
            raise FileExistsError(f"Fresh studies need a new or empty directory: {root}")
        if action == "run":
            root.mkdir(parents=True, exist_ok=True)
    elif action not in {"plan", "run"} and not root.is_dir():
        raise FileNotFoundError(f"No study in {root}")

    # Import all path-dependent modules in the worker only after setting the root.
    command = [sys.executable, "-B", "main.py", "study", action]
    if tslib_python:
        command.extend(["--tslib-python", tslib_python])
    print(f"Study results: {record_path(root)}", flush=True)
    if action == "run":
        resume = f'python main.py study run --results-dir "{record_path(root)}"'
        if tslib_python:
            resume += f' --tslib-python "{tslib_python}"'
        print(f"Continue with: {resume}", flush=True)
    worker = subprocess.run(command, cwd=REPO, env=dict(os.environ, FIC_TSC_RESULTS=str(root)))
    return worker.returncode


def execute(action, tslib_python=None, *, fresh=False, results_dir=None):
    if fresh or results_dir is not None:
        return isolated_study(action, fresh, results_dir, tslib_python)
    if action in {"test", "report"}:
        from . import reports

        if action == "test":
            evaluate_saved(tslib_python)
        reports.build()
        return 0
    if action == "figures":
        figures()
        return 0

    plan = full_plan(tslib_python)
    pending = [job for job in plan if job.command]
    for stage in dict.fromkeys(j.stage for j in plan):
        group = [j for j in plan if j.stage == stage]
        print(f"{stage:12} {sum(not j.command for j in group):2}/{len(group):2} complete")
    print(f"{len(pending)} pending tasks")
    if action != "run":
        for job in plan if action == "plan" else pending:
            status = "pending" if job.command else "reuse"
            print(f"{status:8} {job.stage:12} {job.dataset:22} {job.label}")
        return 0

    from . import reports

    if not pending:
        print("Reusing existing results. Use study run --fresh to retrain.")
    if any(job.stage == "preliminary" for job in pending):
        from tsbench.data import download_dataset

        from .preliminary import config

        datasets = set(config.DATASETS.values())
        if any(job.dataset == "figure2" for job in pending):
            datasets.add("ArrowHead")
        for name in sorted(datasets):
            download_dataset(name, data_dir=REPO / "data")
    for job in pending:
        print(f"Running {job.stage} / {job.dataset} / {job.label}", flush=True)
        subprocess.run(job.command, cwd=REPO, check=True)
    reports.build()
    return 0
