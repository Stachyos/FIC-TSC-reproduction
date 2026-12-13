"""Run a baseline and FIC pair using the pinned Time-Series-Library classifier."""

import argparse
import csv
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from tempfile import mkdtemp

import numpy as np

from ..layout import REPO, pair_root

MODULE = Path(__file__).resolve().parent
UPSTREAMS = {
    "TimesNet": (
        REPO / ".local/timesnet-patchtst-tslib",
        "4c2fae5cf876be2da36f1ae3288877ad169662c2",
        MODULE / "tslib-fic.patch",
    ),
    "PatchTST": (
        REPO / ".local/patchtst-tslib",
        "4e938a1767106324dd753b2a44832bf870a0252e",
        MODULE / "patchtst-fic.patch",
    ),
}

DATASETS = {
    "Handwriting": 850,
    "Heartbeat": 205,
    "JapaneseVowels": 370,
    "UWaveGestureLibrary": 320,
}
SETTINGS = {
    ("TimesNet", "Handwriting"): dict(e_layers=2, d_model=32, d_ff=64, top_k=3, train_epochs=30),
    ("TimesNet", "Heartbeat"): dict(e_layers=3, d_model=16, d_ff=32, top_k=1, train_epochs=30),
    ("TimesNet", "JapaneseVowels"): dict(e_layers=2, d_model=16, d_ff=32, top_k=3, train_epochs=60),
    ("TimesNet", "UWaveGestureLibrary"): dict(
        e_layers=2, d_model=32, d_ff=64, top_k=3, train_epochs=30
    ),
    **{
        ("PatchTST", name): dict(e_layers=3, d_model=128, d_ff=256, top_k=3, train_epochs=100)
        for name in DATASETS
    },
}


def ensure_upstream(model="TimesNet"):
    upstream, revision, patch = UPSTREAMS[model]
    if not (upstream / "run.py").is_file():
        raise ValueError(f"Missing Time-Series-Library checkout at {upstream}. See the README.")
    git = ["git", "-C", str(upstream)]
    if subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip() != revision:
        raise ValueError(f"Time-Series-Library must be checked out at {revision}")
    if subprocess.run(
        [*git, "apply", "--reverse", "--check", str(patch)], capture_output=True
    ).returncode:
        raise ValueError(f"Apply {patch.name} to the pinned checkout before running")


def read_group(directory, group, epsilon, test_samples):
    (path,) = (directory / "test_results").glob("*/test_predictions.npz")
    with np.load(path, allow_pickle=False) as scores:
        truth, predicted = scores["actual"], scores["predicted"]
    if truth.shape != (test_samples,) or predicted.shape != truth.shape:
        raise ValueError(f"{directory}: unexpected prediction shape")

    logs = (directory / "run.log").read_text(encoding="utf-8", errors="replace")
    correct = int(np.count_nonzero(truth == predicted))
    accuracy = correct / test_samples
    (reported_accuracy,) = re.findall(r"^accuracy:([0-9.]+)$", logs, flags=re.MULTILINE)
    if abs(float(reported_accuracy) - accuracy) > 1e-12:
        raise ValueError(f"{directory}: accuracy disagrees with saved predictions")
    epochs = len(re.findall(r"^Epoch: \d+, Steps:", logs, flags=re.MULTILINE))
    clips = re.findall(r"^FIC epoch \d+: scaled (\d+)/(\d+) batches$", logs, flags=re.MULTILINE)
    if not epochs or (epsilon is not None and len(clips) != epochs):
        raise ValueError(f"{directory}: incomplete training log")
    return dict(
        group=group,
        epsilon=epsilon,
        accuracy=accuracy,
        correct=correct,
        test_samples=test_samples,
        epochs_trained=epochs,
        fic_scaled_batches=sum(int(clipped) for clipped, _ in clips),
        predictions=path.relative_to(directory.parent).as_posix(),
    ), truth


def run_group(output, group, epsilon, command, environment, test_samples):
    directory = output / group
    directory.mkdir()
    args = command if epsilon is None else [*command, "--fic_epsilon", str(epsilon)]
    (directory / "command.json").write_text(json.dumps(args, indent=2), encoding="utf-8")
    print(f"Training {group}. Log: {directory / 'run.log'}", flush=True)
    with (directory / "run.log").open("w", encoding="utf-8") as log:
        subprocess.run(
            args, cwd=directory, env=environment, stdout=log, stderr=subprocess.STDOUT, check=True
        )
    return read_group(directory, group, epsilon, test_samples)


def run_pair(model, dataset, seed, epsilon):
    if seed != 0:
        raise ValueError("Single-model experiments require seed 0")
    upstream, revision, patch = UPSTREAMS[model]
    settings = SETTINGS[model, dataset]
    test_samples = DATASETS[dataset]
    data = REPO / "data" / "UEA" / dataset
    if not all((data / f"{dataset}_{split}.ts").is_file() for split in ("TRAIN", "TEST")):
        raise ValueError(
            f"Download the official UEA splits first: python main.py download --datasets {dataset}"
        )
    inputs = [
        patch,
        Path(__file__),
        REPO / "tsbench" / "fic.py",
        *(data / f"{dataset}_{split}.ts" for split in ("TRAIN", "TEST")),
    ]
    digests = {}
    for path in inputs:
        with path.open("rb") as stream:
            digests[path.relative_to(REPO).as_posix()] = hashlib.file_digest(
                stream, "sha256"
            ).hexdigest()

    upstream_changes = subprocess.check_output(
        ["git", "-C", str(upstream), "diff", "HEAD", "--binary"]
    )
    protocol = dict(
        upstream_diff_sha256=hashlib.sha256(upstream_changes).hexdigest(),
        model=model,
        dataset=dataset,
        seed=seed,
        fic_epsilon=epsilon,
        test_samples=test_samples,
        upstream_revision=revision,
        optimizer="RAdam",
        learning_rate=0.001,
        batch_size=16,
        baseline_grad_clip_l2=4.0,
        model_selection="final-epoch",
        input_sha256=digests,
        normalization="TRAIN statistics",
        **settings,
    )
    output = pair_root(dataset, model)
    if (output / "comparison.csv").is_file():
        saved = json.loads((output / "protocol.json").read_text(encoding="utf-8"))
        if saved != protocol:
            raise ValueError(f"Existing run has different settings: {output}")
        baseline, _ = read_group(output / "baseline", "baseline", None, test_samples)
        fic, _ = read_group(output / "fic", "fic", epsilon, test_samples)
        return baseline, fic

    command = [
        sys.executable,
        "-B",
        "-u",
        str(upstream / "run.py"),
        "--task_name",
        "classification",
        "--is_training",
        "1",
        "--root_path",
        str(data),
        "--model_id",
        dataset,
        "--model",
        model,
        "--data",
        "UEA",
        "--batch_size",
        "16",
        "--des",
        "Exp",
        "--itr",
        "1",
        "--learning_rate",
        "0.001",
        "--num_workers",
        "0",
        "--gpu",
        "0",
        "--experiment_seed",
        str(seed),
    ]
    for name, value in settings.items():
        command.extend([f"--{name}", str(value)])

    environment = dict(os.environ, PYTHONUTF8="1", OMP_NUM_THREADS="4", MKL_NUM_THREADS="4")
    python_paths = [str(REPO)]
    if environment.get("PYTHONPATH"):
        python_paths.append(environment["PYTHONPATH"])
    environment["PYTHONPATH"] = os.pathsep.join(python_paths)

    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(mkdtemp(prefix="run-", dir=output.parent))
    (staging / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    baseline, baseline_truth = run_group(
        staging, "baseline", None, command, environment, test_samples
    )
    fic, fic_truth = run_group(staging, "fic", epsilon, command, environment, test_samples)
    if not np.array_equal(baseline_truth, fic_truth):
        raise ValueError(f"Test labels or ordering differ between conditions in {staging}")

    rows = [
        dict(row, change_pp=100 * (row["correct"] - baseline["correct"]) / test_samples)
        for row in (baseline, fic)
    ]
    with (staging / "comparison.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    staging.rename(output)
    return baseline, fic


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("TimesNet", "PatchTST"), required=True)
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--seed", type=int, choices=[0], default=0)
    parser.add_argument("--epsilon", type=int, default=2)
    args = parser.parse_args(argv)
    if args.epsilon != 2:
        parser.error("The paired backbone study uses epsilon 2")
    ensure_upstream(args.model)
    baseline, fic = run_pair(args.model, args.dataset, args.seed, args.epsilon)
    print(f"Baseline {baseline['accuracy']:.2%}, +FIC {fic['accuracy']:.2%}")


if __name__ == "__main__":
    main()
