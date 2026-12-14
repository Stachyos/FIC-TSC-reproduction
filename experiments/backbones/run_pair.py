"""Run a baseline and FIC pair using the pinned Time-Series-Library classifier."""

import argparse
import csv
import hashlib
import json
import os
import re
import subprocess
import sys
from math import isclose
from pathlib import Path
from tempfile import mkdtemp

import numpy as np

from ..layout import ARCHIVE, REPO, pair_root, read_json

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
    checkpoint = directory / "checkpoints" / path.parent.name / "checkpoint.pth"
    if not checkpoint.is_file() or not checkpoint.stat().st_size:
        raise ValueError(f"Missing final checkpoint in {directory}")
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
    steps = re.findall(r"^Epoch: (\d+), Steps: (\d+)", logs, flags=re.MULTILINE)
    epochs = len(steps)
    clips = re.findall(r"^FIC epoch (\d+): scaled (\d+)/(\d+) batches$", logs, flags=re.MULTILINE)
    if (
        not steps
        or any(int(epoch) != i for i, (epoch, _) in enumerate(steps, 1))
        or [(epoch, total) for epoch, _, total in clips] != (steps if epsilon is not None else [])
        or any(int(count) > int(total) for _, count, total in clips)
    ):
        raise ValueError(f"{directory}: incomplete training log")
    return dict(
        group=group,
        epsilon=epsilon,
        accuracy=accuracy,
        correct=correct,
        test_samples=test_samples,
        epochs_trained=epochs,
        fic_scaled_batches=sum(int(clipped) for _, clipped, _ in clips),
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
    # The upstream run ID can exceed the Windows path limit on checkout.
    for category in ("checkpoints", "results", "test_results"):
        (generated,) = (directory / category).glob("classification_*")
        generated.rename(generated.parent / "run")
    return read_group(directory, group, epsilon, test_samples)


def protocol_settings(model, dataset, seed, epsilon):
    if seed != 0 or epsilon != 2:
        raise ValueError("Backbone comparisons require seed 0 and epsilon 2")
    return dict(
        model=model,
        dataset=dataset,
        seed=seed,
        fic_epsilon=epsilon,
        test_samples=DATASETS[dataset],
        upstream_revision=UPSTREAMS[model][1],
        optimizer="RAdam",
        learning_rate=0.001,
        batch_size=16,
        baseline_grad_clip_l2=4.0,
        model_selection="final-epoch",
        normalization="TRAIN statistics",
        **SETTINGS[model, dataset],
    )


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_pair(output, model, dataset, seed=0, epsilon=2):
    """Verify the recorded experiment without importing the training environment."""
    expected = protocol_settings(model, dataset, seed, epsilon)
    path = output / "protocol.json"
    saved = read_json(path)
    inputs = saved.pop("input_sha256")
    changes = saved.pop("upstream_diff_sha256")
    patch = UPSTREAMS[model][2]
    if saved != expected or changes != digest(patch):
        raise ValueError(f"Existing run has different settings or patch: {output}")

    # Only the exact protocol in the published manifest can use historical code hashes.
    archive_key = f"backbones/runs/{model}/{dataset}/protocol.json"
    manifest = ARCHIVE / "sha256.json"
    published = manifest.is_file() and read_json(manifest).get(archive_key) == digest(path)
    if not published:
        for source in (patch, Path(__file__), REPO / "tsbench/fic.py"):
            if inputs.get(source.relative_to(REPO).as_posix()) != digest(source):
                raise ValueError(f"Training source changed: {source}. Use a new --output-dir.")
    for split in ("TRAIN", "TEST"):
        name = f"data/UEA/{dataset}/{dataset}_{split}.ts"
        if name not in inputs or ((REPO / name).is_file() and digest(REPO / name) != inputs[name]):
            raise ValueError(f"Dataset input changed: {name}")

    with (output / "comparison.csv").open(encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if [r["group"] for r in rows] != ["baseline", "fic"]:
        raise ValueError(f"Incomplete comparison in {output}")
    pairs = []
    truth = None
    for row in rows:
        group = row["group"]
        bound = epsilon if group == "fic" else None
        info, labels = read_group(output / group, group, bound, expected["test_samples"])
        if truth is not None and not np.array_equal(truth, labels):
            raise ValueError(f"Mismatched labels in {output}")
        truth = labels
        if info["epochs_trained"] != expected["train_epochs"] or any(
            row[key] != ("" if value is None else str(value)) for key, value in info.items()
        ):
            raise ValueError(f"Comparison disagrees with the {group} run in {output}")
        baseline = pairs[0] if pairs else info
        gain = 100 * (info["correct"] - baseline["correct"]) / info["test_samples"]
        if not isclose(float(row["change_pp"]), gain):
            raise ValueError(f"Invalid accuracy change for {group} in {output}")
        pairs.append(info)
    return tuple(pairs)


def run_pair(model, dataset, seed, epsilon, output_dir=None):
    output = (
        pair_root(dataset, model)
        if output_dir is None
        else Path(output_dir).resolve() / model / dataset
    )
    if (output / "comparison.csv").is_file():
        pair = read_pair(output, model, dataset, seed, epsilon)
        print(f"Reusing verified pair: {output}")
        return pair
    if output.exists():
        raise FileExistsError(f"Incomplete comparison at {output}. Use a new --output-dir.")
    protocol = protocol_settings(model, dataset, seed, epsilon)
    ensure_upstream(model)
    upstream, _, patch = UPSTREAMS[model]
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
    protocol["input_sha256"] = {p.relative_to(REPO).as_posix(): digest(p) for p in inputs}
    # Match the pinned patch regardless of the user's Git diff formatting defaults.
    changes = subprocess.check_output(
        [
            "git",
            "-C",
            str(upstream),
            "diff",
            "--binary",
            "--no-color",
            "--no-ext-diff",
            "--no-textconv",
            "--abbrev=7",
            "--src-prefix=a/",
            "--dst-prefix=b/",
            "--unified=3",
            "--diff-algorithm=myers",
            "HEAD",
        ]
    )
    protocol["upstream_diff_sha256"] = hashlib.sha256(changes).hexdigest()
    if protocol["upstream_diff_sha256"] != digest(patch):
        raise ValueError(f"Unexpected local modifications in {upstream}")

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
    read_pair(staging, model, dataset, seed, epsilon)
    staging.rename(output)
    return baseline, fic


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("TimesNet", "PatchTST"), required=True)
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--seed", type=int, choices=[0], default=0)
    parser.add_argument("--epsilon", type=int, default=2)
    parser.add_argument("--output-dir", type=Path, help="Separate root for fresh comparisons")
    args = parser.parse_args(argv)
    if args.epsilon != 2:
        parser.error("The paired backbone study uses epsilon 2")
    baseline, fic = run_pair(args.model, args.dataset, args.seed, args.epsilon, args.output_dir)
    print(f"Baseline {baseline['accuracy']:.2%}, +FIC {fic['accuracy']:.2%}")


if __name__ == "__main__":
    main()
