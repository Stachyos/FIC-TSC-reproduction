"""Plan missing work without changing existing weights or choosing by TEST score."""

from dataclasses import dataclass
from datetime import datetime, timezone
import subprocess
import sys

from . import reports
from .layout import (
    CONFIGS,
    DATASETS,
    EPSILONS,
    MODELS,
    REPO,
    ROOT,
    condition_root,
    main_runs,
    pair_root,
    read_json,
    sam_root,
    timing_root,
)


@dataclass(frozen=True)
class Job:
    stage: str
    dataset: str
    label: str
    # Empty commands represent verified existing results.
    command: tuple = ()


def ensemble(stage, dataset, root, epsilon, config="fic_uni8", *, sam=False):
    label = "SAM" if sam else ("baseline" if epsilon is None else f"eps{epsilon}")
    plan_file = root / "run_plan.json"
    if plan_file.exists():
        entry = read_json(plan_file)["runs"].get(f"{dataset}/seed_0", {})
        if entry.get("state") == "complete":
            reports.score(root, dataset, epsilon, sam=sam)
            return Job(stage, dataset, label)
        if entry.get("state") == "trained":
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
            f"configs/{config}.json",
            "--datasets",
            dataset,
            *flags,
            "--output-dir",
            str(root),
            "--fail-fast",
        ),
    )


def jobs(tslib_python=None):
    for group, dataset in main_runs():
        yield ensemble("main", dataset, ROOT / group, 2, group)
    for code, dataset, sweep in DATASETS:
        for epsilon in (None, *EPSILONS):
            folder = condition_root(dataset, sweep, epsilon)
            if folder.parent == ROOT and folder.name in CONFIGS:
                continue  # The main study already covers this condition.
            yield ensemble("ablation", dataset, folder, epsilon)
        yield ensemble("sam", dataset, sam_root(code), None, sam=True)

    if not tslib_python:
        venv = REPO / ".local" / "tslib-env"
        binary = venv / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
        tslib_python = str(binary) if binary.is_file() else sys.executable
    for model in MODELS:
        for code, dataset, _ in DATASETS:
            if pair_root(code, model):
                reports.pair_row(code, dataset, model)
                yield Job("backbones", dataset, model)
            else:
                yield Job(
                    "backbones",
                    dataset,
                    model,
                    (
                        tslib_python,
                        "timesnet-patchtst/run_pair.py",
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

    today = datetime.now(timezone.utc).strftime("%Y%m%d")
    for code, dataset, sweep in DATASETS:
        fic = timing_root(code, "fic")
        date = fic.name.rsplit("_", 1)[1] if fic else today
        for method in ("fic", "sam"):
            if timing_root(code, method):
                reports.timing_row(code, dataset, sweep, method)
                yield Job("timing", dataset, method)
            else:
                source = sam_root(code) if method == "sam" else condition_root(dataset, sweep, 2)
                yield Job(
                    "timing",
                    dataset,
                    method,
                    (
                        sys.executable,
                        "benchmark_sam_fic.py",
                        "--method",
                        method,
                        "--dataset",
                        dataset,
                        "--run-date",
                        date,
                        "--reuse-training",
                        str(source),
                    ),
                )


def figures():
    from .figures import ablation, backbones, landscape, sharpness

    for plot in (ablation, backbones, sharpness, landscape):
        plot.main()


def execute(action, tslib_python=None):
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

    for job in pending:
        print(f"Running {job.stage} / {job.dataset} / {job.label}", flush=True)
        subprocess.run(job.command, cwd=REPO, check=True)
    reports.build()
    return 0
