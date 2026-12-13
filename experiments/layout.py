"""Shared study protocol, portable result discovery and checkpoint validation."""

import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
RESULTS = REPO / "results"
ROOT = RESULTS / "final_epoch"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"
CONFIGS = ("fic_uni8", "fic_extra16")
EPSILONS = (2, 4, 10, 20)
MODELS = ("TimesNet", "PatchTST")
DATASETS = (
    ("HW", "Handwriting", "handwriting_figure5"),
    ("HB", "Heartbeat", "heartbeat_figure5"),
    ("JV", "JapaneseVowels", "japanese_vowels_figure5"),
    ("UW", "UWaveGestureLibrary", "uwave_figure5"),
)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def main_runs():
    for group in CONFIGS:
        for name in read_json(REPO / "configs" / f"{group}.json")["datasets"]:
            yield group, name


def unique(candidates, label):
    choices = list(candidates)
    if len(choices) > 1:
        raise ValueError(f"Multiple results for {label}. Separate the runs before reporting: {choices}")
    return choices[0] if choices else None


def condition_root(dataset, sweep, epsilon):
    if epsilon == 2:
        for group, name in main_runs():
            if dataset == name:
                return ROOT / group
    return ROOT / sweep / ("baseline" if epsilon is None else f"eps{epsilon}")


def sam_root(code):
    return ROOT / "sam" / code.lower()


def pair_root(code, model):
    return unique(
        (
            f.parent
            for f in (RESULTS / "tslib").glob(
                f"{code.lower()}_{model.lower()}_e2_s0_final-epoch_*/comparison.csv"
            )
        ),
        f"{code}/{model}",
    )


def timing_root(code, method):
    kind = "ours" if method == "fic" else "sam_vs"
    return unique(
        (f.parent for f in ROOT.glob(f"{code.lower()}_{kind}_eps2_local_*/result.json")),
        f"{code}/{method}",
    )


def checked_run(root, dataset, epsilon, *, sam=False):
    plan = read_json(root / "run_plan.json")
    entry = plan["runs"][f"{dataset}/seed_0"]
    folder = (REPO / entry["output_dir"]).resolve()
    if entry["state"] != "complete" or not folder.is_relative_to(root.resolve()):
        raise ValueError(f"Expected a complete local run for {dataset} in {root}")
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
    return folder, cfg
