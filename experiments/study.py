"""Plan missing work without changing existing weights or choosing by TEST score."""

import os
import subprocess
import sys
from dataclasses import dataclass
from uuid import uuid4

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


def ensemble(stage, dataset, root, epsilon, *, sam=False):
    label = "SAM" if sam else ("baseline" if epsilon is None else f"eps{epsilon}")
    plan_file = root / "run_plan.json"
    if plan_file.exists():
        entry = read_json(plan_file)["runs"].get(f"{dataset}/seed_0", {})
        state = entry.get("state")
        if state == "complete":
            files = ("metrics.json", "probabilities.npy", "test_predictions.csv")
            if all((root / name).is_file() for name in files):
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
                    str(root),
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
            str(root),
            "--fail-fast",
        ),
    )


def training_jobs():
    main = main_runs()
    for dataset in main:
        yield ensemble("main", dataset, condition_root(dataset, 2), 2)
    for dataset in DATASETS.values():
        for epsilon in (None, *EPSILONS):
            if epsilon == 2 and dataset in main:
                continue
            yield ensemble("ablation", dataset, condition_root(dataset, epsilon), epsilon)
        yield ensemble("sam", dataset, condition_root(dataset, sam=True), None, sam=True)


def jobs(tslib_python=None):
    yield from training_jobs()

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
                        str(source),
                    ),
                )


def full_plan(tslib_python=None):
    core = list(jobs(tslib_python))
    from .preliminary.config import FIGURES

    packaged = layout.RESULTS == REPO / "results"
    plan = []
    for name in () if packaged else FIGURES:
        command = ()
        if not all((layout.RESULTS / "preliminary/figures" / f).is_file() for f in FIGURES[name]):
            command = (sys.executable, "-m", f"experiments.preliminary.analysis.{name}")
            if name == "revin_effectiveness":
                command += ("--device", "cuda")
        plan.append(Job("preliminary", name, "", command))

    plan.extend(core)
    expected = [f"{plot}.{ext}" for plot in layout.PLOTS for ext in ("png", "svg")]
    expected += ["sharpness/sharpness.json", "landscape/landscape.json"]
    redraw = any(job.command for job in core) or any(
        not (layout.RESULTS / name).is_file() for name in expected
    )
    if not packaged or redraw:
        command = (sys.executable, "main.py", "study", "figures") if redraw else ()
        plan.append(Job("figures", "plots and diagnostics", "", command))
    return plan


def figures():
    from .figures import ablation, backbones, landscape, sharpness

    for plot in (ablation, backbones, sharpness, landscape):
        plot.main()


def isolated_study(action, fresh, results_dir, tslib_python, destination):
    """Start the CLI with one results root, without changing the parent process."""
    if fresh and action not in {"plan", "run"}:
        raise ValueError("--fresh is only valid for study plan or study run")
    if results_dir is None:
        results_dir = REPO / ".local/studies" / uuid4().hex[:12]
    root = results_dir.resolve()
    if root == REPO or any(
        root.is_relative_to(REPO / name) for name in ("results", "reports", "data", ".git")
    ):
        raise ValueError("Choose a separate study directory, e.g. .local/trial")
    if fresh:
        if root.exists() and (not root.is_dir() or any(root.iterdir())):
            raise FileExistsError(f"Fresh studies need a new or empty directory: {root}")
        if action == "run":
            root.mkdir(parents=True, exist_ok=True)
    elif not root.is_dir():
        raise FileNotFoundError(f"No study in {root}. Use --fresh to start one.")

    # Import all path-dependent modules in the worker only after setting the root.
    command = [sys.executable, "-B", "main.py", "study", action]
    if tslib_python:
        command.extend(["--tslib-python", tslib_python])
    if destination:
        command.extend(["--destination", str(destination.resolve())])
    print(f"Study results: {root}", flush=True)
    if action == "run":
        resume = f'python main.py study run --results-dir "{layout.record_path(root)}"'
        if tslib_python:
            resume += f' --tslib-python "{tslib_python}"'
        print(f"Continue with: {resume}", flush=True)
    worker = subprocess.run(command, cwd=REPO, env=dict(os.environ, FIC_TSC_RESULTS=str(root)))
    return worker.returncode


def execute(action, tslib_python=None, destination=None, *, fresh=False, results_dir=None):
    if destination is not None and action != "export":
        raise ValueError("--destination is only valid for study export")
    if fresh or results_dir is not None:
        return isolated_study(action, fresh, results_dir, tslib_python, destination)
    if action == "export":
        from .records import export

        if destination is None:
            raise ValueError("Use --destination with a new directory for study export")
        return export(destination.resolve())
    if action == "report":
        from . import reports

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
    if any(job.stage in {"preliminary", "figures"} for job in pending):
        from tsbench.data import download_dataset

        from .preliminary import config

        datasets = set(DATASETS.values())
        for job in pending:
            if job.stage == "preliminary":
                datasets.update(config.DATASETS.values())
                if job.dataset == "figure2":
                    datasets.add("ArrowHead")
        for name in sorted(datasets):
            download_dataset(name, data_dir=REPO / "data")
    for job in pending:
        print(f"Running {job.stage} / {job.dataset} / {job.label}", flush=True)
        subprocess.run(job.command, cwd=REPO, check=True)
    reports.build()
    return 0
