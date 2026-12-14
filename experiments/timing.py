"""Time FIC and SAM updates on a TRAIN batch using saved final checkpoints."""

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from tsbench.data import _to_dense, find_splits, read_ts
from tsbench.fic import apply_fisher_constraint
from tsbench.models import build_torch_model
from tsbench.protocols import resolve_training_options
from tsbench.progress import planned_folder
from tsbench.sam import sam_second_backward
from tsbench.training import seed_everything

from .layout import DATASETS as COMPARISONS
from .layout import REPO as PROJECT
from .layout import cached_timing, condition_root, publish_run, read_json, record_path, timing_root

DATASETS = tuple(COMPARISONS.values())
DEFAULT_EPSILON = resolve_training_options("fic_tsc", "UEA", {})["fic_epsilon"]


def training_folder(training_root, dataset_name):
    root = Path(training_root).resolve()
    if (root / "config.json").is_file():
        return root
    plan = read_json(root / "run_plan.json")
    entry = plan["runs"][f"{dataset_name}/seed_0"]
    folder = (PROJECT / entry["output_dir"]).resolve()
    if not folder.is_relative_to(root):
        folder = planned_folder(
            root,
            entry["output_dir"],
            plan.get("training", {}).get("model", "fic_tsc"),
            dataset_name,
            0,
            plan,
        )
    if entry["state"] not in {"complete", "trained"} or folder is None:
        raise ValueError(f"Expected a completed run inside {root} for {dataset_name}")
    return folder


def main(method, dataset_name, epsilon, reuse_training=None, output_dir=None):
    output = (
        timing_root(dataset_name, method)
        if output_dir is None
        else Path(output_dir).resolve() / dataset_name / method
    )
    result = cached_timing(output, epsilon)
    if (
        output_dir is not None
        and result is None
        and (epsilon != DEFAULT_EPSILON or (output / "result.json").exists())
    ):
        key = str(float(epsilon)).removesuffix(".0")
        output = Path(output_dir).resolve() / f"eps{key}" / dataset_name / method
        result = cached_timing(output, epsilon)
    if result is not None:
        print(f"Reusing {method} timing: {1000 * result['mean_iteration_seconds']:.3f} ms/update")
        return result

    if (output / "result.json").exists():
        raise ValueError(f"Different epsilon in {output}. Use a separate --output-dir.")
    sam = method == "sam"
    root = reuse_training or condition_root(dataset_name, epsilon, sam=sam)
    folder = training_folder(root, dataset_name)
    cfg = read_json(folder / "config.json")
    if (cfg["dataset"], cfg["fic_epsilon"], cfg.get("sam_rho")) != (
        dataset_name,
        None if sam else epsilon,
        0.05 if sam else None,
    ):
        raise ValueError(f"Wrong dataset or method in {folder}")
    if not torch.cuda.is_available():
        raise RuntimeError("New timing measurements require CUDA")

    torch.set_num_threads(4)
    started = datetime.now(timezone.utc).isoformat()
    result = measure(method, dataset_name, epsilon, folder, cfg)
    result.update(started_at=started, output_dir=record_path(folder))
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        staged = Path(temp) / "measurement"
        staged.mkdir()
        (staged / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        publish_run(staged, output)
    print(f"{method}: {1000 * result['mean_iteration_seconds']:.3f} ms/update")
    return result


def training_batch(folder, cfg):
    """Use the same first batch and saved scaling as training, without opening TEST."""
    name = cfg["dataset"]
    root = PROJECT / "data"
    paths = find_splits(root, name, cfg["archive"], ("TRAIN",))
    if not paths:
        raise FileNotFoundError(f"Missing {name}_TRAIN.ts under {root}")
    samples, labels, _ = read_ts(paths[0])
    identity = cfg["dataset_identity"]
    size = cfg["batch_size"]
    _, channels, length = identity["train_shape"]
    raw = _to_dense(samples[:size], length, np.zeros(channels), np.ones(channels))
    classes = {label: i for i, label in enumerate(identity["classes"])}
    y = np.array([classes[label] for label in labels[:size]], dtype=np.int64)
    with np.load(folder / "normalizer.npz") as normalizer:
        x = (raw - normalizer["mean"]) / normalizer["std"]
    return x, y


def measure(method, dataset_name, epsilon, folder, cfg):
    x, y = training_batch(folder, cfg)
    xb = torch.as_tensor(x, device="cuda")
    yb = torch.as_tensor(y, device="cuda")
    n_classes = len(cfg["dataset_identity"]["classes"])
    members = []
    for member in range(cfg["ensemble_size"]):
        seed = cfg["seed"] * cfg["ensemble_size"] + member
        seed_everything(seed)
        checkpoint = torch.load(
            folder / f"member_{member}/best.pt", map_location="cpu", weights_only=True
        )
        model = build_torch_model("fic_tsc", x.shape[1], n_classes, x.shape[2], cfg["model_config"])
        model.load_state_dict(checkpoint["model"])
        model.to("cuda").train()
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.005, weight_decay=0.0001)
        criterion = torch.nn.CrossEntropyLoss()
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
                seed=seed,
                final_epoch=checkpoint["epoch"],
                warmup=20,
                iterations=100,
                mean_iteration_seconds=float(np.mean(durations)),
                median_iteration_seconds=float(np.median(durations)),
                measured_seconds=durations,
            )
        )
        del model, optimizer
        torch.cuda.empty_cache()
    return dict(
        dataset=dataset_name,
        method=method,
        comparison_epsilon=epsilon,
        fic_epsilon=None if method == "sam" else epsilon,
        sam_rho=0.05 if method == "sam" else None,
        mean_iteration_seconds=float(np.mean([r["mean_iteration_seconds"] for r in members])),
        gpu=torch.cuda.get_device_name(0),
        torch_version=torch.__version__,
        member_seeds=[entry["seed"] for entry in members],
        members=members,
        timing_protocol=f"FP32, GPU-resident batch{len(y)}, full {method}/AdamW update; CUDA-synchronized wall time; 20 warmup + 100 measured iterations per member",
        reused_training=True,
        sam_repeated=method == "sam",
        output_dir=str(folder),
    )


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
        help="Time saved weights in a run or plan directory",
    )
    parser.add_argument("--output-dir", type=Path, help="Separate root for a new FIC/SAM pair")
    args = parser.parse_args(argv)
    if args.epsilon != DEFAULT_EPSILON and args.output_dir is None:
        parser.error("Use --output-dir for a custom threshold")
    return args


if __name__ == "__main__":
    args = parse_args()
    main(args.method, args.dataset, args.epsilon, args.reuse_training, args.output_dir)
