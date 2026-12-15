"""Study paths and output locations."""

import json
import os
import sys
from functools import cache
from pathlib import Path
from uuid import uuid4

from tsbench.storage import REPO

# A study worker and its training, backbone and timing subprocesses share this root.
RESULTS = Path(os.environ.get("FIC_TSC_RESULTS", REPO / "results"))
MAIN = "main/summary.csv"
ABLATION = "ablation/summary.csv"
BACKBONES = "backbones/summary.csv"
SAM = "sam/summary.csv"
TIMINGS = "sam/timings.csv"
SHARPNESS = "sharpness/summary.csv"
FISHER = "fisher/heartbeat.csv"
FLATNESS = "flatness/summary.csv"
FLATNESS_RUN = "flatness/flatness.json"
FLATNESS_UW = "flatness/uw_48.json"


def _plots(*names):
    return tuple(f"{name}.{ext}" for name in names for ext in ("png", "svg"))


# The flatness comparison uses the gradient proxies computed by sharpness.
FIGURE_OUTPUTS = {
    "ablation": _plots("ablation/ablation"),
    "backbones": _plots("backbones/timesnet", "backbones/patchtst"),
    "sharpness": (*_plots("sharpness/sharpness"), "sharpness/sharpness.json"),
    "landscape": (*_plots("landscape/landscape"), "landscape/landscape.json"),
    "flatness": (*_plots("flatness/flatness"), FLATNESS_RUN, FLATNESS_UW, FLATNESS),
    "fisher": (FISHER,),
    "paper": ("paper/instance-normalization.pdf", "paper/sharpness.png", "paper/handwriting.png"),
}
EPSILONS = (2, 4, 10, 20)
MODELS = ("TimesNet", "PatchTST")
DATASETS = {
    "HW": "Handwriting",
    "HB": "Heartbeat",
    "JV": "JapaneseVowels",
    "UW": "UWaveGestureLibrary",
}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


@cache
def main_runs():
    return tuple(read_json(REPO / "configs/study.json")["datasets"])


def condition_root(dataset, epsilon=None, *, sam=False):
    """Resolve the unique training source, even when two reports share a run."""
    if sam:
        return RESULTS / "sam/runs" / dataset / "sam"
    if epsilon == 2 and dataset in main_runs():
        return RESULTS / "main/runs" / dataset
    label = "baseline" if epsilon is None else f"eps{epsilon:g}"
    return RESULTS / "ablation/runs" / dataset / label


def backbone_python():
    venv = REPO / ".local" / "tslib-env"
    binary = venv / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
    return str(binary) if binary.is_file() else sys.executable


def pair_root(dataset, model):
    return RESULTS / "backbones/runs" / model / dataset


def timing_root(dataset, method):
    return RESULTS / "sam/runs" / dataset / method / "timing"


PREDICTIONS = "test_results/run/test_predictions.npz"
CHECKPOINT = "checkpoints/run/checkpoint.pth"
GROUPS = ("baseline", "fic")


def pair_ready(folder):
    table = folder / "comparison.csv"
    return (
        table.is_file()
        and table.stat().st_size > 0
        and all(
            (folder / g / PREDICTIONS).is_file() and (folder / g / CHECKPOINT).is_file()
            for g in GROUPS
        )
    )


def cached_timing(folder, epsilon=2):
    path = folder / "result.json"
    if not path.is_file():
        return None
    record = read_json(path)
    group = folder.parent if folder.name == "timing" else folder
    if (
        record.get("dataset") != group.parent.name
        or record.get("method") != group.name
        or record.get("comparison_epsilon") != epsilon
        or record.get("fic_epsilon") != (epsilon if group.name == "fic" else None)
    ):
        return None
    return record


def timing_ready(folder):
    return cached_timing(folder) is not None


def publish_run(staged, output):
    """Keep an interrupted attempt until its replacement is ready."""
    if not output.exists():
        staged.rename(output)
        return
    if not output.is_dir() or output.is_symlink():
        raise FileExistsError(output)
    previous = output.with_name(f"{output.name}.incomplete-{uuid4().hex[:8]}")
    output.rename(previous)
    try:
        staged.rename(output)
    except BaseException:
        previous.rename(output)
        raise
    if any(previous.iterdir()):
        print(f"Previous incomplete output preserved at {previous}")
    else:
        previous.rmdir()
