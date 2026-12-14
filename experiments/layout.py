"""Shared study protocol, portable result discovery and checkpoint validation."""

import json
import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
# A study worker and its training, backbone and timing subprocesses share this root.
RESULTS = Path(os.environ.get("FIC_TSC_RESULTS", REPO / "results"))
ARCHIVE = REPO / "reports"
MAIN = "main/summary.csv"
ABLATION = "ablation/summary.csv"
BACKBONES = "backbones/summary.csv"
SAM = "sam/summary.csv"
TIMINGS = "sam/timings.csv"
SHARPNESS = "sharpness/summary.csv"
PLOTS = (
    "ablation/ablation",
    "backbones/timesnet",
    "backbones/patchtst",
    "sharpness/sharpness",
    "landscape/landscape",
)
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


def main_runs():
    return read_json(REPO / "configs/study.json")["datasets"]


def condition_root(dataset, epsilon=None, *, sam=False):
    """Resolve the unique training source, even when two reports share a run."""
    if sam:
        return RESULTS / "sam/runs" / dataset / "sam"
    if epsilon == 2 and dataset in main_runs():
        return RESULTS / "main/runs" / dataset
    label = "baseline" if epsilon is None else f"eps{epsilon:g}"
    return RESULTS / "ablation/runs" / dataset / label


def pair_root(dataset, model):
    return RESULTS / "backbones/runs" / model / dataset


def timing_root(dataset, method):
    return RESULTS / "sam/runs" / dataset / method / "timing"


def checked_run(root, dataset, epsilon, *, sam=False):
    plan = read_json(root / "run_plan.json")
    entry = plan["runs"][f"{dataset}/seed_0"]
    folder = (REPO / entry["output_dir"]).resolve()
    if entry["state"] != "complete" or folder != root.resolve():
        raise ValueError(f"Expected a complete local run for {dataset} in {root}")
    return folder, checked_training(folder, dataset, epsilon, sam=sam)


def checked_training(folder, dataset, epsilon, *, sam=False):
    """Check the same training protocol for reports and timing measurements."""
    cfg = read_json(folder / "config.json")
    expected = dict(
        dataset=dataset,
        seed=0,
        model="fic_tsc",
        epochs=1500,
        ensemble_size=5,
        checkpoint_metric="final_epoch",
        fic_epsilon=epsilon,
        fic_enabled=epsilon is not None,
        sam_rho=0.05 if sam else None,
        val_fraction=0,
        normalization="train",
        patience=0,
        optimizer="adamw",
        lr=0.005,
        weight_decay=0.0001,
        scheduler="none",
        batch_size=64 if cfg["archive"] == "UEA" else 16,
        profile="benchmark",
    )
    for key, value in expected.items():
        if cfg.get(key) != value:
            raise ValueError(f"{folder}: {key} should be {value}, got {cfg.get(key)}")
    cfg.setdefault("sam_rho", None)
    for index in range(5):
        member = folder / f"member_{index}"
        info = read_json(member / "training_complete.json")["result"]
        if (
            info["seed"] != index
            or info["selection_metric"] != "final_epoch"
            or info["final_epoch"] != 1500
            or not (member / "best.pt").is_file()
        ):
            raise ValueError(f"Missing or incompatible final checkpoint in {member}")
    return cfg
