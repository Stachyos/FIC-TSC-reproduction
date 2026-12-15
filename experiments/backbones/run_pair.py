"""Run a baseline and FIC pair using the pinned Time-Series-Library classifier."""

import argparse
import csv
import os
import re
import shutil
import subprocess
import sys
from importlib.util import find_spec
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp

import numpy as np

from tsbench.data import find_splits
from tsbench.storage import record_path, save_json

from ..layout import (
    CHECKPOINT,
    GROUPS,
    PREDICTIONS,
    REPO,
    backbone_python,
    pair_ready,
    pair_root,
    publish_run,
    read_json,
)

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


def read_group(directory, group, epsilon, epochs, *, predictions=None):
    path = directory / PREDICTIONS
    with np.load(predictions or path, allow_pickle=False) as scores:
        truth, predicted = scores["actual"], scores["predicted"]
    correct = int(np.count_nonzero(truth == predicted))
    log = directory / "run.log"
    text = log.read_text(encoding="utf-8", errors="replace") if log.is_file() else ""
    return dict(
        group=group,
        epsilon=epsilon,
        accuracy=correct / len(truth),
        correct=correct,
        test_samples=len(truth),
        epochs_trained=epochs,
        fic_scaled_batches=sum(map(int, re.findall(r"scaled ([0-9]+)/", text))),
        predictions=path.relative_to(directory.parent).as_posix(),
    )


def portable_command(args):
    """Record the invocation relative to the project root."""
    flags = args[args.index("--task_name") :]
    model = flags[flags.index("--model") + 1]
    dataset = flags[flags.index("--model_id") + 1]
    flags[flags.index("--root_path") + 1] = f"data/UEA/{dataset}"
    return ["python", "-B", "-u", record_path(UPSTREAMS[model][0] / "run.py"), *flags]


def run_group(output, group, epsilon, command, environment, epochs):
    directory = output / group
    directory.mkdir()
    args = command if epsilon is None else [*command, "--fic_epsilon", str(epsilon)]
    save_json(directory / "command.json", portable_command(args))
    print(f"Training {group}. Log: {directory / 'run.log'}", flush=True)
    with (directory / "run.log").open("w", encoding="utf-8") as log:
        subprocess.run(
            args, cwd=directory, env=environment, stdout=log, stderr=subprocess.STDOUT, check=True
        )
    # The upstream run ID can exceed the Windows path limit on checkout.
    for category in ("checkpoints", "test_results"):
        (generated,) = (directory / category).glob("classification_*")
        generated.rename(generated.parent / "run")
    # The pair table already records the accuracy from the predictions.
    for summary in (directory / "results").glob("classification_*/result_classification.txt"):
        summary.unlink()
        summary.parent.rmdir()
    if (directory / "results").is_dir():
        (directory / "results").rmdir()
    return read_group(directory, group, epsilon, epochs)


def protocol_settings(model, dataset, seed, epsilon):
    if seed != 0 or not isfinite(epsilon) or epsilon <= 0:
        raise ValueError("The pinned backbone scripts require seed 0 and a positive epsilon")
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


def write_comparison(output, pairs):
    baseline, fic = pairs
    rows = [
        dict(row, change_pp=100 * (row["correct"] - baseline["correct"]) / row["test_samples"])
        for row in (baseline, fic)
    ]
    temp = output / "comparison.csv.tmp"
    with temp.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(output / "comparison.csv")


def read_pair(output, model, dataset, *, epsilon=2, rebuild=False):
    if rebuild:
        epochs = saved_epochs(output, model, dataset, epsilon)
        pairs = (
            read_group(output / "baseline", "baseline", None, epochs),
            read_group(output / "fic", "fic", epsilon, epochs),
        )
        write_comparison(output, pairs)
        return pairs
    with (output / "comparison.csv").open(encoding="utf-8-sig") as stream:
        baseline, fic = csv.DictReader(stream)
    if float(fic["epsilon"]) != epsilon:
        raise ValueError(f"Different epsilon in {output}. Use a separate --output-dir.")
    for row in (baseline, fic):
        row.pop("change_pp", None)
        row["epsilon"] = epsilon if row["group"] == "fic" else None
        row["accuracy"] = float(row["accuracy"])
        for key in ("correct", "test_samples", "epochs_trained", "fic_scaled_batches"):
            row[key] = int(row[key])
    return baseline, fic


def saved_epochs(output, model, dataset, epsilon):
    if not (output / "protocol.json").is_file():
        return SETTINGS[model, dataset]["train_epochs"]
    protocol = read_json(output / "protocol.json")
    if protocol["fic_epsilon"] != epsilon:
        raise ValueError(f"Different epsilon in {output}. Use a separate --output-dir.")
    return protocol["train_epochs"]


def data_directory(dataset, temp):
    files = find_splits(REPO / "data", dataset, "UEA")
    if not files:
        raise FileNotFoundError(
            f"Download the splits first: python main.py download --datasets {dataset}"
        )
    data = files[0].parent
    # Upstream scans every .ts file in the selected directory.
    names = [f"{dataset}_{split}.ts" for split in ("TRAIN", "TEST")]
    if (
        data.name == dataset
        and len(list(data.glob("*.ts"))) == 2
        and [p.name for p in files] == names
    ):
        return data
    isolated = Path(temp) / dataset
    isolated.mkdir()
    for path, name in zip(files, names):
        shutil.copyfile(path, isolated / name)
    return isolated


def backbone_environment(model):
    if not (UPSTREAMS[model][0] / "run.py").is_file():
        raise FileNotFoundError("Run python -m experiments.backbones.setup first")
    env = dict(os.environ, PYTHONUTF8="1", OMP_NUM_THREADS="4", MKL_NUM_THREADS="4")
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(REPO), env.get("PYTHONPATH")]))
    return env


def require_weights(output, groups):
    for group in groups:
        path = output / group / CHECKPOINT
        if not path.is_file():
            raise FileNotFoundError(f"Missing saved weights: {path}")


def evaluate_pair(
    output, model, dataset, epsilon=2, groups=GROUPS, *, read_only=False, python=None
):
    """Stage inference separately so an error never starts training or touches weights."""
    environment = backbone_environment(model)
    if python and Path(python).is_file():
        python = str(Path(python).resolve())
    epochs = saved_epochs(output, model, dataset, epsilon)
    require_weights(output, groups)
    with TemporaryDirectory(dir=None if read_only else output.parent) as temp:
        work = Path(temp)
        data = data_directory(dataset, work)
        subprocess.run(
            [
                python or (sys.executable if find_spec("sktime") else backbone_python()),
                "-B",
                "-m",
                "experiments.backbones.evaluate",
                model,
                dataset,
                str(data),
                str(output),
                *groups,
            ],
            cwd=work,
            env=environment,
            check=True,
        )
        fresh = {g: work / "test_results" / g / "test_predictions.npz" for g in groups}
        pairs = tuple(
            read_group(
                output / g, g, epsilon if g == "fic" else None, epochs, predictions=fresh.get(g)
            )
            for g in GROUPS
        )
        if not read_only:
            for group, path in fresh.items():
                target = output / group / PREDICTIONS
                target.parent.mkdir(parents=True, exist_ok=True)
                path.replace(target)
            write_comparison(output, pairs)
        return pairs


def run_pair(model, dataset, seed, epsilon, output_dir=None, *, evaluate_only=False):
    output = (
        pair_root(dataset, model)
        if output_dir is None
        else Path(output_dir).resolve() / model / dataset
    )
    if not evaluate_only and pair_ready(output):
        pair = read_pair(output, model, dataset, epsilon=epsilon)
        print(f"Reusing pair: {output}")
        return pair
    missing = [g for g in GROUPS if not (output / g / PREDICTIONS).is_file()]
    if not evaluate_only and ((output / "comparison.csv").is_file() or not missing):
        require_weights(output, GROUPS)
    if not evaluate_only and not missing:
        return read_pair(output, model, dataset, epsilon=epsilon, rebuild=True)
    if evaluate_only or any((output / g / CHECKPOINT).is_file() for g in GROUPS):
        return evaluate_pair(
            output,
            model,
            dataset,
            epsilon,
            GROUPS if evaluate_only else missing,
            read_only=evaluate_only,
        )

    protocol = protocol_settings(model, dataset, seed, epsilon)
    environment = backbone_environment(model)
    upstream = UPSTREAMS[model][0]
    settings = SETTINGS[model, dataset]
    epochs = settings["train_epochs"]
    command = [
        sys.executable,
        "-B",
        "-u",
        str(upstream / "run.py"),
        "--task_name",
        "classification",
        "--is_training",
        "1",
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

    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(mkdtemp(prefix="run-", dir=output.parent))
    save_json(staging / "protocol.json", protocol)
    with TemporaryDirectory(dir=staging) as temp:
        data = data_directory(dataset, temp)
        command.extend(["--root_path", os.path.join("..", os.path.relpath(data, staging))])
        baseline = run_group(staging, "baseline", None, command, environment, epochs)
        fic = run_group(staging, "fic", epsilon, command, environment, epochs)
    write_comparison(staging, (baseline, fic))
    publish_run(staging, output)
    return baseline, fic


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("TimesNet", "PatchTST"), required=True)
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--seed", type=int, choices=[0], default=0)
    parser.add_argument("--epsilon", type=int, default=2)
    parser.add_argument("--output-dir", type=Path, help="Pair root containing <model>/<dataset>/")
    parser.add_argument(
        "--evaluate-only",
        action="store_true",
        help="Test both saved checkpoints without training or changing any files",
    )
    args = parser.parse_args(argv)
    if args.epsilon != 2 and args.output_dir is None:
        parser.error("Use --output-dir for a custom threshold")
    baseline, fic = run_pair(
        args.model,
        args.dataset,
        args.seed,
        args.epsilon,
        args.output_dir,
        evaluate_only=args.evaluate_only,
    )
    print(f"Baseline {baseline['accuracy']:.2%}, +FIC {fic['accuracy']:.2%}")


if __name__ == "__main__":
    main()
