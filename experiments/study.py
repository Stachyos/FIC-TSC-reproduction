"""Plan missing work without changing existing weights or choosing by TEST score."""

import os
import subprocess
import sys
from dataclasses import dataclass
from uuid import uuid4

from . import reports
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
    # Empty commands represent verified existing results.
    command: tuple = ()


def ensemble(stage, dataset, root, epsilon, *, sam=False):
    label = "SAM" if sam else ("baseline" if epsilon is None else f"eps{epsilon}")
    plan_file = root / "run_plan.json"
    if plan_file.exists():
        entry = read_json(plan_file)["runs"].get(f"{dataset}/seed_0", {})
        if entry.get("state") == "complete":
            reports.score(root, dataset, epsilon, sam=sam)
            return Job(stage, dataset, label)
        # Older plans can mark an evaluation failure as a training failure.
        if entry.get("state") in {"trained", "testing"} or (
            entry.get("state") in {"failed", "interrupted", "running"}
            and (entry.get("stage") == "test" or (root / "training_result.json").is_file())
        ):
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
    pending_training = set()
    for job in training_jobs():
        if job.command:
            pending_training.add((job.dataset, job.label))
        yield job

    if not tslib_python:
        venv = REPO / ".local" / "tslib-env"
        binary = venv / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
        tslib_python = str(binary) if binary.is_file() else sys.executable
    for model in MODELS:
        for dataset in DATASETS.values():
            if (pair_root(dataset, model) / "comparison.csv").is_file():
                reports.pair_row(dataset, model)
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
        # SAM must be checked against the FIC measurement after its dependencies finish.
        pending_timing = False
        for method in ("fic", "sam"):
            label = "SAM" if method == "sam" else "eps2"
            if (dataset, label) in pending_training or not (
                timing_root(dataset, method) / "result.json"
            ).is_file():
                pending_timing = True
            if not pending_timing:
                reports.timing_row(dataset, method)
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


def figures():
    from .figures import ablation, backbones, landscape, sharpness

    for plot in (ablation, backbones, sharpness, landscape):
        plot.main()


def isolated_study(action, fresh, results_dir, tslib_python, destination):
    """Start the CLI with one results root, without changing the parent process."""
    if fresh and action not in {"plan", "run"}:
        raise ValueError("--fresh is only valid for study plan or study run")
    if action == "verify":
        raise ValueError(
            "study verify checks the published snapshot. Use study export for a new run."
        )
    if results_dir is None:
        results_dir = REPO / ".local/studies" / uuid4().hex[:12]
    root = results_dir.resolve()
    if (
        not root.is_relative_to(REPO)
        or root == REPO
        or any(root.is_relative_to(REPO / name) for name in ("results", "reports", "data", ".git"))
    ):
        raise ValueError("Choose a separate study directory inside the project, e.g. .local/trial")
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
        print(
            f'Continue with: python main.py study run --results-dir "{root.relative_to(REPO)}"',
            flush=True,
        )
    worker = subprocess.run(command, cwd=REPO, env=dict(os.environ, FIC_TSC_RESULTS=str(root)))
    return worker.returncode


def execute(action, tslib_python=None, destination=None, *, fresh=False, results_dir=None):
    if destination is not None and action != "export":
        raise ValueError("--destination is only valid for study export")
    if fresh or results_dir is not None:
        return isolated_study(action, fresh, results_dir, tslib_python, destination)
    if action == "export":
        from .records import export
        from .verify import verify

        if destination is None:
            raise ValueError("Use --destination with a new directory for study export")
        export(destination.resolve())
        return verify(destination.resolve())
    if action == "verify":
        from .verify import verify

        return verify()
    if action == "report":
        reports.build()
        return 0
    if action == "figures":
        figures()
        return 0

    plan = list(jobs(tslib_python))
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

    if not pending:
        print("All results verified. Rebuilding summaries. Use study run --fresh to retrain.")
    for job in pending:
        print(f"Running {job.stage} / {job.dataset} / {job.label}", flush=True)
        subprocess.run(job.command, cwd=REPO, check=True)
    reports.build()
    return 0
