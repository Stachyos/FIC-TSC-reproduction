"""FIC-TSC/InceptionTime ensembles, evaluation and reproducible artifacts."""

import csv
import gc
import hashlib
import importlib.metadata
import json
import platform
import shutil
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from .metrics import classification_metrics
from .models import build_torch_model, canonical_model
from .protocols import resolve_training_options
from .storage import replace_file
from .training import (
    _load_local_checkpoint,
    fit_normalizer,
    fit_torch,
    predict_probabilities,
    seed_everything,
    subset_indices,
    validation_indices,
)


def save_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(obj, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )
    replace_file(temporary, path)


def environment():
    packages = {}
    for name in ["torch", "numpy", "scipy", "scikit-learn", "pandas", "requests"]:
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    return dict(
        python=platform.python_version(),
        platform=platform.platform(),
        packages=packages,
        cuda_available=torch.cuda.is_available(),
        gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    )


def code_revision():
    digest = hashlib.sha256()
    for file in sorted(Path(__file__).parent.rglob("*.py")):
        digest.update(str(file.relative_to(Path(__file__).parent)).encode())
        digest.update(file.read_bytes())
    return digest.hexdigest()[:16]


def _array_digest(*arrays):
    digest = hashlib.sha256()
    for array in arrays:
        array = np.ascontiguousarray(array)
        digest.update(json.dumps([list(array.shape), str(array.dtype)]).encode())
        digest.update(memoryview(array).cast("B"))
    return digest.hexdigest()


def _dataset_identity(dataset):
    return dict(
        train_shape=list(dataset.X_train.shape),
        test_shape=list(dataset.X_test.shape),
        classes=dataset.metadata["classes"],
        zip_sha256=dataset.metadata.get("source", {}).get("zip_sha256"),
        train_sha256=_array_digest(dataset.X_train, dataset.y_train),
        test_sha256=_array_digest(dataset.X_test, dataset.y_test),
    )


def _file_digest(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_evaluation(
    out, base, probabilities, y_test, test_selection, prediction_seconds, **evaluation
):
    predictions = probabilities.argmax(-1)
    np.save(out / "probabilities.npy", probabilities)
    result = classification_metrics(y_test, predictions, probabilities.shape[1])
    result.update(
        {
            key: value
            for key, value in base.items()
            if key not in {"training_only", "file_sha256", "data_dir"}
        }
    )
    result.update(prediction_seconds=prediction_seconds, **evaluation)
    with (out / "test_predictions.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["sample_index", "true_label", "predicted_label"])
        writer.writerows(
            (int(i), int(a), int(b)) for i, a, b in zip(test_selection, y_test, predictions)
        )
    # Commit last: a metrics file means every member has been evaluated.
    save_json(out / "metrics.json", result)
    return result


def _announce_evaluation(result):
    print(
        f"DONE {result['model']} / {result['dataset']} seed={result['seed']}: "
        f"accuracy={result['accuracy']:.4f} macro-F1={result['f1_macro']:.4f} -> {result['output_dir']}",
        flush=True,
    )
    return result


def run_experiment(dataset, model_name, seed, options, on_start=None, stage="run"):
    if stage not in {"run", "train"}:
        raise ValueError("stage must be run or train")
    model_name = canonical_model(model_name)
    if seed != 0:
        raise ValueError("Use seed 0 for the single five-member experiment")
    cfg = resolve_training_options(model_name, dataset.archive, options)
    single_run = cfg.pop("single_run", False)
    cfg.update(
        code_revision=code_revision(),
        model=model_name,
        dataset=dataset.name,
        archive=dataset.archive,
        seed=int(seed),
    )
    cfg.setdefault("model_config", {})
    cfg["dataset_identity"] = _dataset_identity(dataset)
    device = torch.device(
        "cuda"
        if cfg["device"] == "auto" and torch.cuda.is_available()
        else "cpu"
        if cfg["device"] == "auto"
        else cfg["device"]
    )
    train_selection = subset_indices(dataset.y_train, cfg.get("max_train"), seed, 2)
    test_selection = subset_indices(dataset.y_test, cfg.get("max_test"), seed)
    X = (
        dataset.X_train
        if len(train_selection) == len(dataset.y_train)
        else dataset.X_train[train_selection]
    )
    y = dataset.y_train[train_selection]
    X_test = (
        dataset.X_test
        if len(test_selection) == len(dataset.y_test)
        else dataset.X_test[test_selection]
    )
    y_test = dataset.y_test[test_selection]
    if cfg["val_fraction"] == 0:
        train_idx, val_idx = np.arange(len(y)), np.empty(0, dtype=np.int64)
    else:
        train_idx, val_idx = validation_indices(y, cfg["val_fraction"], seed)
    if model_name == "fic_tsc":
        specified_uni = (
            cfg["optimizer"] == "adamw"
            and cfg["lr"] == 0.005
            and cfg["weight_decay"] == 0.0001
            and cfg.get("fic_epsilon") == 2
            and cfg["batch_size"] == (64 if dataset.archive == "UEA" else 16)
            and cfg["model_config"].get("depth", 6) == 6
            and cfg["model_config"].get("filters", 32) == 32
        )
        cfg["protocol_variant"] = "uni" if specified_uni else "custom"
    else:
        cfg["protocol_variant"] = "baseline"
    batch_plan = None
    if cfg.get("auto_batch", False):
        if model_name == "fic_tsc":
            raise ValueError(
                "FIC-TSC uses the specified Uni batch sizes; auto-batch is available only for the itime baseline"
            )
        from .resources import plan_batch_size

        plan_spec = dict(
            code_revision=cfg["code_revision"],
            dataset=dataset.name,
            shape=list(X.shape[1:]),
            n_classes=dataset.n_classes,
            n_fit=len(train_idx),
            requested=cfg["batch_size"],
            device=str(device),
            gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        )
        plan_key = hashlib.sha256(json.dumps(plan_spec, sort_keys=True).encode()).hexdigest()[:16]
        plan_path = Path(cfg["output_dir"]) / "batch_plans" / f"{dataset.name}_{plan_key}.json"
        if plan_path.exists():
            batch_plan = json.loads(plan_path.read_text(encoding="utf-8"))
            selected = batch_plan["physical_batch_size"]
        else:
            selected, batch_plan = plan_batch_size(
                int(X.shape[1]),
                int(X.shape[2]),
                int(dataset.n_classes),
                int(cfg["batch_size"]),
                device,
                max_samples=len(train_idx),
            )
            batch_plan["plan_spec"] = plan_spec
            save_json(plan_path, batch_plan)
        cfg["batch_size"] = int(selected)
        print(
            f"  physical batch={cfg['batch_size']} (requested {cfg['requested_batch_size']}; cached per-dataset plan)",
            flush=True,
        )
    ignored = {"overwrite", "output_dir", "resume", "checkpoint_every", "log_every"}
    stable = {k: v for k, v in cfg.items() if k not in ignored}
    signature = hashlib.sha256(
        json.dumps(stable, sort_keys=True, default=str).encode()
    ).hexdigest()[:12]
    protocol = {
        k: v
        for k, v in stable.items()
        if k not in {"seed", "dataset", "archive", "dataset_identity"}
    }
    if cfg.get("auto_batch"):
        protocol.pop("batch_size", None)
    if cfg.get("batch_size_policy") == "fic_uni_by_archive":
        # UEA=64/UCR=16 are one published policy, not separate experiment protocols.
        protocol.pop("batch_size", None)
        protocol.pop("requested_batch_size", None)
    protocol_id = hashlib.sha256(
        json.dumps(protocol, sort_keys=True, default=str).encode()
    ).hexdigest()[:12]
    out = Path(cfg["output_dir"])
    if not single_run:
        out = out / model_name / dataset.name / f"seed_{seed}" / signature
    elif (out / "config.json").exists():
        saved = json.loads((out / "config.json").read_text(encoding="utf-8"))
        if any(saved.get(k) != v for k, v in stable.items()):
            raise ValueError(f"Single-run settings or data changed in {out}")
    out.mkdir(parents=True, exist_ok=True)
    if on_start is not None:
        on_start(out.resolve())
    if (out / "metrics.json").exists() and not cfg.get("overwrite", False):
        print(f"Already completed: {out}", flush=True)
        return json.loads((out / "metrics.json").read_text(encoding="utf-8"))
    if cfg.get("overwrite", False):
        for filename in [
            "metrics.json",
            "training_result.json",
            "probabilities.npy",
            "test_predictions.csv",
            "test_environment.json",
        ]:
            (out / filename).unlink(missing_ok=True)
    save_json(out / "config.json", cfg)
    save_json(out / "environment.json", environment())
    save_json(out / "dataset.json", dataset.metadata)
    if batch_plan is not None:
        save_json(out / "batch_plan.json", batch_plan)
    seed_everything(seed)
    np.savez_compressed(out / "subset_indices.npz", train=train_selection, test=test_selection)
    mean, std = (
        fit_normalizer(X[train_idx])
        if cfg["normalization"] == "train"
        else (np.zeros((1, X.shape[1], 1), np.float32), np.ones((1, X.shape[1], 1), np.float32))
    )
    X = np.ascontiguousarray((X - mean) / std)
    if stage == "run":
        X_test = np.ascontiguousarray((X_test - mean) / std)
    np.savez_compressed(out / "normalizer.npz", mean=mean, std=std)
    np.savez_compressed(out / "split_indices.npz", train=train_idx, validation=val_idx)
    members = cfg["ensemble_size"]
    probabilities = []
    train_seconds = prediction_seconds = 0.0
    train_details = []
    for member in range(members):
        member_seed = member
        seed_everything(member_seed)
        model = build_torch_model(
            model_name, X.shape[1], dataset.n_classes, X.shape[2], cfg["model_config"]
        )
        member_cfg = dict(cfg, seed=member_seed)
        start = time.perf_counter()
        detail = fit_torch(
            model,
            X[train_idx],
            y[train_idx],
            X[val_idx],
            y[val_idx],
            out / f"member_{member}",
            member_cfg,
            device,
        )
        train_details.append(detail)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        train_seconds += detail.get("training_seconds", time.perf_counter() - start)
        if stage == "run":
            start = time.perf_counter()
            probabilities.append(predict_probabilities(model, X_test, device, cfg["batch_size"]))
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            prediction_seconds += time.perf_counter() - start
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    result = dict(
        model=model_name,
        dataset=dataset.name,
        archive=dataset.archive,
        seed=seed,
        profile=cfg["profile"],
        signature=signature,
        protocol_id=protocol_id,
        protocol_variant=cfg["protocol_variant"],
        n_train=len(y),
        n_fit=len(train_idx),
        n_val=len(val_idx),
        n_test=len(y_test),
        n_channels=X.shape[1],
        seq_len=X.shape[2],
        n_classes=dataset.n_classes,
        ensemble_size=members,
        physical_batch_size=min(cfg["batch_size"], len(train_idx)),
        requested_batch_size=cfg["requested_batch_size"],
        batch_size_policy=cfg["batch_size_policy"],
        optimizer=cfg["optimizer"],
        lr=cfg["lr"],
        weight_decay=cfg["weight_decay"],
        fic_epsilon=cfg.get("fic_epsilon"),
        checkpoint_metric=cfg["checkpoint_metric"],
        scheduler=cfg["scheduler"],
        auto_batch=cfg.get("auto_batch", False),
        training_wall_seconds=train_seconds,
        training=train_details,
        output_dir=str(out.resolve()),
        training_only=True,
        data_dir=str(Path(cfg.get("data_dir", "data")).resolve()),
    )
    if cfg.get("sam_rho") is not None:
        result["sam_rho"] = cfg["sam_rho"]
    artifacts = [
        "config.json",
        "dataset.json",
        "normalizer.npz",
        "subset_indices.npz",
        "split_indices.npz",
    ]
    artifacts.extend(
        f"member_{member}/{filename}"
        for member in range(members)
        for filename in ["best.pt", "training_complete.json"]
    )
    result["file_sha256"] = {filename: _file_digest(out / filename) for filename in artifacts}
    save_json(out / "training_result.json", result)
    if stage == "train":
        print(
            f"TRAINED {model_name} / {dataset.name} seed={seed}: {members} members -> {out}",
            flush=True,
        )
        return result
    result = _write_evaluation(
        out, result, np.mean(probabilities, axis=0), y_test, test_selection, prediction_seconds
    )
    return _announce_evaluation(result)


def test_experiment(run_dir, data_dir=None, device="auto", batch_size=None):
    """Evaluate the saved final weights and preprocessing without training."""
    from .data import load_dataset

    out = Path(run_dir).resolve()
    project_root = Path(__file__).resolve().parents[1]
    if not out.is_relative_to(project_root):
        raise ValueError("Saved experiments must be inside this project directory")
    cfg = json.loads((out / "config.json").read_text(encoding="utf-8"))
    if cfg.get("checkpoint_metric") != "final_epoch" or cfg.get("seed") != 0:
        raise ValueError("Expected a final-epoch ensemble with experiment seed 0")
    record = out / "training_result.json"
    if not record.is_file():
        raise FileNotFoundError(f"No completed training record in {out}; finish training first")
    base = json.loads(record.read_text(encoding="utf-8"))
    for filename, expected in base["file_sha256"].items():
        path = (out / filename).resolve()
        if not path.is_relative_to(out) or _file_digest(path) != expected:
            raise ValueError(f"Saved training artifact changed: {filename}")
    model_name = canonical_model(cfg["model"])
    if (
        base["dataset"] != cfg["dataset"]
        or base["seed"] != cfg["seed"]
        or base["model"] != model_name
    ):
        raise ValueError("Training record does not match the saved configuration")
    dataset = load_dataset(
        cfg["dataset"],
        archive=cfg["archive"],
        data_dir=data_dir or base["data_dir"],
        download=False,
        normalization="none",
    )
    if _dataset_identity(dataset) != cfg["dataset_identity"]:
        raise ValueError("Dataset contents, class mapping or shape changed since training")
    device = torch.device(
        "cuda"
        if device == "auto" and torch.cuda.is_available()
        else "cpu"
        if device == "auto"
        else device
    )
    effective_batch = int(cfg["batch_size"] if batch_size is None else batch_size)
    if effective_batch < 1:
        raise ValueError("Inference batch size must be positive")
    with np.load(out / "normalizer.npz", allow_pickle=False) as statistics:
        mean, std = statistics["mean"].copy(), statistics["std"].copy()
    shape = (1, dataset.X_test.shape[1], 1)
    if (
        mean.shape != shape
        or std.shape != shape
        or not np.isfinite(mean).all()
        or not np.isfinite(std).all()
        or (std <= 0).any()
    ):
        raise ValueError("Saved normalizer has invalid shape or values")
    with np.load(out / "subset_indices.npz", allow_pickle=False) as subsets:
        selection = subsets["test"].copy()
    if (
        selection.ndim != 1
        or selection.dtype.kind not in "iu"
        or len(selection) < 1
        or len(np.unique(selection)) != len(selection)
        or (selection < 0).any()
        or (selection >= len(dataset.y_test)).any()
    ):
        raise ValueError("Saved test indices are invalid")
    if cfg.get("max_test") is None and not np.array_equal(
        selection, np.arange(len(dataset.y_test))
    ):
        raise ValueError("Full-dataset testing requires all official TEST samples")
    X_test = np.ascontiguousarray((dataset.X_test[selection] - mean) / std)
    y_test = dataset.y_test[selection]
    members = int(base["ensemble_size"])
    if members != cfg["ensemble_size"] or members != 5:
        raise ValueError("Saved ensemble size does not match the configuration")
    saved_members = []
    for member in range(members):
        folder = out / f"member_{member}"
        complete = json.loads((folder / "training_complete.json").read_text(encoding="utf-8"))
        saved = _load_local_checkpoint(folder / "best.pt")
        expected_seed = member
        if (
            not complete.get("fingerprint")
            or complete.get("fingerprint") != saved.get("fingerprint")
            or complete.get("format_version") != saved.get("format_version")
            or complete.get("result", {}).get("seed") != expected_seed
            or saved.get("config", {}).get("seed") != expected_seed
        ):
            raise ValueError(f"Member {member} completion and best checkpoint do not match")
        member_cfg = dict(cfg, seed=expected_seed)
        ignored = {"output_dir", "overwrite", "resume", "checkpoint_every", "log_every"}
        if {key: value for key, value in saved["config"].items() if key not in ignored} != {
            key: value for key, value in member_cfg.items() if key not in ignored
        }:
            raise ValueError(f"Member {member} was trained with a different configuration")
        epochs = complete["result"].get("epochs_trained", 0)
        if epochs != cfg["epochs"]:
            raise ValueError(f"Member {member} has not completed the requested training")
        if saved.get("epoch") != cfg["epochs"]:
            raise ValueError(f"Member {member} checkpoint is not from the final epoch")
        saved_members.append(saved)
    probabilities = []
    seconds = 0.0
    for saved in saved_members:
        model = build_torch_model(
            model_name, base["n_channels"], base["n_classes"], base["seq_len"], cfg["model_config"]
        )
        model.load_state_dict(saved["model"])
        model.to(device)
        model.eval()
        begin = time.perf_counter()
        probabilities.append(predict_probabilities(model, X_test, device, effective_batch))
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        seconds += time.perf_counter() - begin
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    evaluation = dict(
        evaluation_device=str(device),
        evaluation_batch_size=effective_batch,
        evaluation_code_revision=code_revision(),
        test_source="saved_final_checkpoints",
    )
    # The training record can predate a move to a new checkout.
    if Path(base["output_dir"]).resolve() != out:
        base["output_dir"] = str(out)
    with TemporaryDirectory(dir=out) as temp:
        staged = Path(temp)
        save_json(staged / "test_environment.json", dict(environment(), **evaluation))
        result = _write_evaluation(
            staged, base, np.mean(probabilities, axis=0), y_test, selection, seconds, **evaluation
        )
        _publish_evaluation(staged, out)
    return _announce_evaluation(result)


def _publish_evaluation(staged, out):
    """Replace the metrics last and restore prior files on a failed publish."""
    names = ("test_environment.json", "probabilities.npy", "test_predictions.csv", "metrics.json")
    previous = staged / "previous"
    previous.mkdir()
    for name in names:
        if (out / name).is_file():
            shutil.copyfile(out / name, previous / name)
    published = []
    try:
        for name in names:
            replace_file(staged / name, out / name)
            published.append(name)
    except (Exception, KeyboardInterrupt):
        for name in reversed(published):
            if (previous / name).exists():
                replace_file(previous / name, out / name)
            else:
                (out / name).unlink(missing_ok=True)
        raise
