"""Benchmark FIC and SAM using new training or existing final checkpoints."""

import argparse
import csv
import hashlib
import json
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from tsbench.data import load_dataset
from tsbench.fic import apply_fisher_constraint
from tsbench.models import build_torch_model
from tsbench.protocols import resolve_training_options
from tsbench.sam import sam_second_backward
from tsbench.training import fit_normalizer, predict_probabilities, seed_everything

from .layout import DATASETS as COMPARISONS
from .layout import REPO as PROJECT
from .layout import condition_root, timing_root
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


def main(method, dataset_name, epsilon, reuse_training=None):
    fic_output = timing_root(dataset_name, "fic")
    output = timing_root(dataset_name, method)

    def save(name, value):
        (output / name).write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")

    torch.set_num_threads(4)
    if not torch.cuda.is_available():
        raise RuntimeError("This benchmark requires a CUDA-enabled PyTorch installation and GPU")
    sources = {
        str(p.relative_to(PROJECT)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in [Path(__file__).resolve(), *sorted((PROJECT / "tsbench").rglob("*.py"))]
    }
    if method == "sam":
        fic_result = fic_output / "result.json"
        if not fic_result.is_file():
            raise FileNotFoundError(
                f"Run FIC with the same dataset and epsilon first: {fic_result}"
            )
        ours = json.loads(fic_result.read_text())
        assert ours["dataset"] == dataset_name and ours["fic_epsilon"] == epsilon
        assert ours["validated"] and ours["gpu"] == torch.cuda.get_device_name(0)
        assert ours["torch_version"] == torch.__version__
        assert sources == json.loads((fic_output / "launch.json").read_text())["source_sha256"]
    if output.exists():
        raise FileExistsError(f"Timing directory already exists: {output}")
    sam = method == "sam"
    bound = None if sam else epsilon
    command = ()
    if reuse_training is None:
        # Direct and scheduled timing use the very same training plan.
        root = condition_root(dataset_name, bound, sam=sam)
        command = ensemble("timing", dataset_name, root, bound, sam=sam).command
        if command:
            subprocess.run(command, cwd=PROJECT, check=True)
    else:
        root = reuse_training
    folder = training_folder(root, dataset_name)
    reused = not command or command[2] == "test"
    cfg = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    if (
        cfg["dataset"] != dataset_name
        or cfg["fic_epsilon"] != bound
        or cfg.get("sam_rho") != (0.05 if sam else None)
    ):
        raise ValueError(f"Training does not match the requested comparison: {folder}")
    output.mkdir(parents=True, exist_ok=False)
    save(
        "launch.json",
        dict(
            command=command or None,
            reused_training=str(folder) if reused else None,
            project=str(PROJECT),
            started_at=datetime.now(timezone.utc).isoformat(),
            gpu=torch.cuda.get_device_name(0),
            source_sha256=sources,
        ),
    )
    save("state.json", dict(phase="validating_and_timing"))
    expected = dict(
        model="fic_tsc",
        dataset=dataset_name,
        seed=0,
        fic_enabled=(method == "fic"),
        epochs=EPOCHS,
        ensemble_size=5,
        batch_size=64,
        optimizer="adamw",
        lr=0.005,
        weight_decay=0.0001,
        scheduler="none",
        fic_epsilon=None if method == "sam" else epsilon,
        patience=0,
        val_fraction=0.0,
        normalization="train",
        checkpoint_metric="final_epoch",
    )
    for key, value in expected.items():
        assert cfg[key] == value, key
    assert cfg.get("sam_rho") == (0.05 if method == "sam" else None)
    if method == "sam":
        ours_cfg = json.loads((Path(ours["output_dir"]) / "config.json").read_text())
        common = [
            "model",
            "dataset",
            "seed",
            "ensemble_size",
            "epochs",
            "batch_size",
            "optimizer",
            "lr",
            "weight_decay",
            "scheduler",
            "patience",
            "val_fraction",
            "normalization",
            "model_config",
            "checkpoint_metric",
            "dataset_identity",
        ]
        for key in common:
            assert cfg[key] == ours_cfg[key], key
    metrics = json.loads((folder / "metrics.json").read_text())
    training = json.loads((folder / "training_result.json").read_text())
    for name, digest in training["file_sha256"].items():
        assert hashlib.sha256((folder / name).read_bytes()).hexdigest() == digest, name
    data = load_dataset(
        dataset_name, data_dir=PROJECT / "data", download=False, normalization="none"
    )
    assert (metrics["n_fit"], metrics["n_val"], metrics["n_test"]) == (
        len(data.y_train),
        0,
        len(data.y_test),
    )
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
        assert complete["seed"] == member and complete["epochs_trained"] == EPOCHS
        assert complete["selection_metric"] == "final_epoch"
        if not reused:
            assert complete["resume_from_epoch"] == 0 and not complete["skipped_completed"]
        with (folder / f"member_{member}/history.csv").open() as stream:
            history = list(csv.DictReader(stream))
        assert len(history) == EPOCHS
        assert all(float(r["lr"]) == 0.005 for r in history)
        assert complete["final_epoch"] == int(history[-1]["epoch"]) == EPOCHS
        if method == "fic":
            assert all(float(r["fic_max_norm_after"]) <= epsilon**0.5 + 0.00001 for r in history)
        checkpoint = torch.load(
            folder / f"member_{member}/best.pt", map_location="cpu", weights_only=True
        )
        assert checkpoint["epoch"] == EPOCHS and checkpoint["selection_metric"] == "final_epoch"
        assert checkpoint["config"]["seed"] == member
        model = build_torch_model(
            "fic_tsc", X.shape[1], data.n_classes, X.shape[2], cfg["model_config"]
        )
        assert len(model.blocks) == 6 and model.head[0].in_features == 128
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
    assert accuracy == metrics["accuracy"]
    with (folder / "test_predictions.csv").open() as stream:
        predictions = list(csv.DictReader(stream))
    np.testing.assert_array_equal(
        [int(r["predicted_label"]) for r in predictions], combined.argmax(1)
    )
    np.testing.assert_array_equal([int(r["true_label"]) for r in predictions], data.y_test)
    for name, digest in training["file_sha256"].items():
        assert hashlib.sha256((folder / name).read_bytes()).hexdigest() == digest, name
    for name, digest in sources.items():
        assert hashlib.sha256((PROJECT / name).read_bytes()).hexdigest() == digest, name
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
    save("result.json", result)
    save("state.json", dict(phase="complete", validated=True))
    print(json.dumps({k: v for k, v in result.items() if k != "members"}, indent=2), flush=True)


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
    args = parser.parse_args(argv)
    if args.epsilon != DEFAULT_EPSILON:
        parser.error("The paired timing study uses epsilon 2")
    return args


if __name__ == "__main__":
    args = parse_args()
    main(args.method, args.dataset, args.epsilon, args.reuse_training)
