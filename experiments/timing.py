"""Benchmark FIC and SAM using new training or existing final checkpoints."""

import argparse
import csv
import hashlib
import json
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from tsbench.data import load_dataset
from tsbench.fic import apply_fisher_constraint
from tsbench.identity import dataset_identity, same_dataset
from tsbench.models import build_torch_model
from tsbench.protocols import resolve_training_options
from tsbench.sam import sam_second_backward
from tsbench.training import fit_normalizer, predict_probabilities, seed_everything

from .layout import DATASETS as COMPARISONS
from .layout import REPO as PROJECT
from .layout import checked_training, condition_root, timing_root
from .reports import check_pair, read_timing
from .study import ensemble

DATASETS = tuple(COMPARISONS.values())
EPOCHS = 1500
DEFAULT_EPSILON = resolve_training_options("fic_tsc", "UEA", {})["fic_epsilon"]


def training_folder(training_root, dataset_name):
    root = Path(training_root).resolve()
    plan = json.loads((root / "run_plan.json").read_text(encoding="utf-8"))
    entry = plan["runs"][f"{dataset_name}/seed_0"]
    folder = (PROJECT / entry["output_dir"]).resolve()
    if entry["state"] != "complete" or not folder.is_relative_to(root):
        raise ValueError(f"Expected a completed run inside {root} for {dataset_name}")
    return folder


def main(method, dataset_name, epsilon, reuse_training=None, output_dir=None):
    if method not in ("fic", "sam") or epsilon != DEFAULT_EPSILON or dataset_name not in DATASETS:
        raise ValueError("Expected a study dataset, FIC or SAM, and epsilon 2")

    def destination(name):
        if output_dir is None:
            return timing_root(dataset_name, name)
        return Path(output_dir).resolve() / dataset_name / name

    fic_output = destination("fic")
    output = destination(method)
    sam = method == "sam"
    bound = None if sam else epsilon
    root = reuse_training or condition_root(dataset_name, bound, sam=sam)
    if (output / "result.json").is_file():
        folder = training_folder(root, dataset_name)
        record = read_timing(output, dataset_name, method, folder)
        if sam:
            check_pair(fic_output, output)
            fic = json.loads((fic_output / "result.json").read_text(encoding="utf-8"))
            read_timing(fic_output, dataset_name, "fic", PROJECT / fic["output_dir"])
        print(f"Reusing verified {method} timing: {output}")
        print(json.dumps({k: v for k, v in record.items() if k != "members"}, indent=2))
        return record
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise FileExistsError(f"Incomplete timing at {output}. Use a new --output-dir.")

    torch.set_num_threads(4)
    if not torch.cuda.is_available():
        raise RuntimeError("New timing measurements require CUDA")
    sources = {
        p.relative_to(PROJECT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in [Path(__file__).resolve(), *sorted((PROJECT / "tsbench").rglob("*.py"))]
    }
    fic_folder = None
    if sam:
        fic_result = fic_output / "result.json"
        if not fic_result.is_file():
            raise FileNotFoundError(f"Measure FIC first in the same output directory: {fic_result}")
        fic_folder = PROJECT / json.loads(fic_result.read_text(encoding="utf-8"))["output_dir"]
        ours = read_timing(fic_output, dataset_name, "fic", fic_folder)
        launch = json.loads((fic_output / "launch.json").read_text(encoding="utf-8"))
        if (
            ours["gpu"] != torch.cuda.get_device_name(0)
            or ours["torch_version"] != torch.__version__
            or launch["source_sha256"] != sources
        ):
            raise ValueError(
                "FIC timing used different hardware or code. Measure both methods in a new --output-dir."
            )

    command = ()
    if reuse_training is None:
        # Direct and scheduled timing use the very same training plan.
        command = ensemble("timing", dataset_name, root, bound, sam=sam).command
        if command:
            subprocess.run(command, cwd=PROJECT, check=True)
    folder = training_folder(root, dataset_name)
    reused = not command or command[2] == "test"
    cfg = checked_training(folder, dataset_name, bound, sam=sam)
    if cfg["archive"] != "UEA":
        raise ValueError("Timing requires the study's UEA training protocol")
    if sam:
        ours_cfg = json.loads((fic_folder / "config.json").read_text(encoding="utf-8"))
        if cfg["model_config"] != ours_cfg["model_config"] or not same_dataset(
            cfg["dataset_identity"], ours_cfg["dataset_identity"]
        ):
            raise ValueError("FIC and SAM use different data or model settings")
    started = datetime.now(timezone.utc).isoformat()
    result = measure(method, dataset_name, epsilon, folder, cfg, reused, sources)
    if folder.is_relative_to(PROJECT):
        result["output_dir"] = folder.relative_to(PROJECT).as_posix()
    # Publish only complete measurements. A failed check leaves no blocking directory.
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        staged = Path(temp) / "measurement"
        staged.mkdir()

        def save(name, value):
            (staged / name).write_text(
                json.dumps(value, indent=2, allow_nan=False), encoding="utf-8"
            )

        save(
            "launch.json",
            dict(
                command=command or None,
                reused_training=result["output_dir"] if reused else None,
                project=".",
                started_at=started,
                gpu=torch.cuda.get_device_name(0),
                source_sha256=sources,
            ),
        )
        save("state.json", dict(phase="complete", validated=True))
        save("result.json", result)
        read_timing(staged, dataset_name, method, folder)
        if sam:
            check_pair(fic_output, staged)
        if output.exists():
            output.rmdir()  # Only an empty destination can be replaced.
        staged.rename(output)
    print(json.dumps({k: v for k, v in result.items() if k != "members"}, indent=2))
    return result


def measure(method, dataset_name, epsilon, folder, cfg, reused, sources):
    metrics = json.loads((folder / "metrics.json").read_text())
    training = json.loads((folder / "training_result.json").read_text())
    for name, digest in training["file_sha256"].items():
        if hashlib.sha256((folder / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Training artifact changed: {folder / name}")
    data = load_dataset(
        dataset_name, data_dir=PROJECT / "data", download=False, normalization="none"
    )
    if not same_dataset(dataset_identity(data), cfg["dataset_identity"]):
        raise ValueError("Dataset changed since training")
    if (metrics["n_fit"], metrics["n_val"], metrics["n_test"]) != (
        len(data.y_train),
        0,
        len(data.y_test),
    ):
        raise ValueError("Training and test sample counts changed")
    mean, std = fit_normalizer(data.X_train)
    with np.load(folder / "normalizer.npz") as saved:
        np.testing.assert_array_equal(mean, saved["mean"])
        np.testing.assert_array_equal(std, saved["std"])
    X = np.ascontiguousarray((data.X_train - mean) / std)
    X_test = np.ascontiguousarray((data.X_test - mean) / std)
    probabilities, members = [], []
    for member in range(5):
        seed_everything(member)
        complete = json.loads((folder / f"member_{member}/training_complete.json").read_text())[
            "result"
        ]
        if (
            complete["seed"] != member
            or complete["epochs_trained"] != EPOCHS
            or complete["selection_metric"] != "final_epoch"
            or (
                not reused and (complete["resume_from_epoch"] != 0 or complete["skipped_completed"])
            )
        ):
            raise ValueError(f"Invalid member training record: {member}")
        with (folder / f"member_{member}/history.csv").open() as stream:
            history = list(csv.DictReader(stream))
        if (
            len(history) != EPOCHS
            or complete["final_epoch"] != EPOCHS
            or int(history[-1]["epoch"]) != EPOCHS
            or any(float(row["lr"]) != 0.005 for row in history)
        ):
            raise ValueError(f"Invalid training history: {member}")
        if method == "fic" and not all(
            float(row["fic_max_norm_after"]) <= epsilon**0.5 + 0.00001 for row in history
        ):
            raise ValueError(f"FIC bound exceeded for member {member}")
        checkpoint = torch.load(
            folder / f"member_{member}/best.pt", map_location="cpu", weights_only=True
        )
        if (
            checkpoint["epoch"] != EPOCHS
            or checkpoint["selection_metric"] != "final_epoch"
            or checkpoint["config"]["seed"] != member
        ):
            raise ValueError(f"Wrong checkpoint for member {member}")
        model = build_torch_model(
            "fic_tsc", X.shape[1], data.n_classes, X.shape[2], cfg["model_config"]
        )
        if len(model.blocks) != 6 or model.head[0].in_features != 128:
            raise ValueError("Unexpected InceptionTime architecture")
        model.load_state_dict(checkpoint["model"])
        model.to("cuda").eval()
        probability = predict_probabilities(model, X_test, "cuda", 64)
        probabilities.append(probability)
        model.train()
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.005, weight_decay=0.0001)
        criterion = torch.nn.CrossEntropyLoss()
        xb = torch.as_tensor(X[:64], device="cuda")
        yb = torch.as_tensor(data.y_train[:64], device="cuda")
        durations = []
        for step in range(120):
            torch.cuda.synchronize()
            begin = time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(xb), yb)
            loss.backward()
            if method == "sam":
                sam_second_backward(model, optimizer, xb, yb, criterion, 0.05)
            else:
                apply_fisher_constraint(model.parameters(), epsilon)
            optimizer.step()
            torch.cuda.synchronize()
            if step >= 20:
                durations.append(time.perf_counter() - begin)
        members.append(
            dict(
                seed=member,
                accuracy=float(np.mean(probability.argmax(1) == data.y_test)),
                final_epoch=complete["final_epoch"],
                training_seconds=complete["training_seconds"],
                warmup=20,
                iterations=100,
                mean_iteration_seconds=float(np.mean(durations)),
                median_iteration_seconds=float(np.median(durations)),
                measured_seconds=durations,
            )
        )
        del model, optimizer
        torch.cuda.empty_cache()
    combined = np.mean(probabilities, axis=0)
    np.testing.assert_allclose(
        combined, np.load(folder / "probabilities.npy"), rtol=1e-5, atol=1e-6
    )
    accuracy = float(np.mean(combined.argmax(1) == data.y_test))
    if accuracy != metrics["accuracy"]:
        raise ValueError("Accuracy differs from the saved evaluation")
    with (folder / "test_predictions.csv").open() as stream:
        predictions = list(csv.DictReader(stream))
    np.testing.assert_array_equal(
        [int(r["predicted_label"]) for r in predictions], combined.argmax(1)
    )
    np.testing.assert_array_equal([int(r["true_label"]) for r in predictions], data.y_test)
    for name, digest in training["file_sha256"].items():
        if hashlib.sha256((folder / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Training artifact changed: {folder / name}")
    for name, digest in sources.items():
        if hashlib.sha256((PROJECT / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Source changed during measurement: {name}")
    result = dict(
        validated=True,
        dataset=dataset_name,
        method=method,
        comparison_epsilon=epsilon,
        fic_epsilon=None if method == "sam" else epsilon,
        sam_rho=0.05 if method == "sam" else None,
        accuracy=accuracy,
        correct=int(np.sum(combined.argmax(1) == data.y_test)),
        test_samples=len(data.y_test),
        mean_iteration_seconds=float(np.mean([r["mean_iteration_seconds"] for r in members])),
        training_wall_seconds=metrics["training_wall_seconds"],
        gpu=torch.cuda.get_device_name(0),
        torch_version=torch.__version__,
        member_seeds=list(range(5)),
        members=members,
        timing_protocol=f"FP32, GPU-resident batch64, full {method}/AdamW update; CUDA-synchronized wall time; 20 warmup + 100 measured iterations per member",
        evaluation="mean probabilities of five final-epoch models",
        reused_training=reused,
        training_revision=cfg["code_revision"],
        sam_repeated=method == "sam",
        output_dir=str(folder),
    )
    return result


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=["fic", "sam"], default="fic")
    parser.add_argument("--dataset", choices=DATASETS, default="Heartbeat")
    parser.add_argument(
        "--epsilon",
        type=float,
        default=DEFAULT_EPSILON,
        help="FIC bound shared across all four datasets (default: %(default)s)",
    )
    parser.add_argument(
        "--reuse-training",
        type=Path,
        metavar="DIR",
        help="Validate and time an existing final-epoch run in DIR containing run_plan.json",
    )
    parser.add_argument("--output-dir", type=Path, help="Separate root for a new FIC/SAM pair")
    args = parser.parse_args(argv)
    if args.epsilon != DEFAULT_EPSILON:
        parser.error("The paired timing study uses epsilon 2")
    return args


if __name__ == "__main__":
    args = parse_args()
    main(args.method, args.dataset, args.epsilon, args.reuse_training, args.output_dir)
