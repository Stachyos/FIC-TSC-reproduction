"""InceptionTime training with validation checkpoint selection."""

import csv
import hashlib
import json
import math
import os
import random
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset

from .fic import apply_fisher_constraint
from .sam import sam_second_backward
from .storage import replace_file


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def validation_indices(y, fraction, seed):
    if not 0 < fraction < 1:
        raise ValueError("validation fraction must be between 0 and 1")
    indices = np.arange(len(y))
    classes, counts = np.unique(y, return_counts=True)
    n_val = max(len(classes), int(np.ceil(len(y) * fraction)))
    if counts.min() >= 2 and len(y) - n_val >= len(classes):
        return train_test_split(indices, test_size=n_val, stratify=y, random_state=seed)
    rng = np.random.default_rng(seed)
    val = []
    for c in classes:
        members = indices[y == c].copy()
        rng.shuffle(members)
        if len(members) >= 2:
            val.extend(
                members[: max(1, min(len(members) - 1, int(round(len(members) * fraction))))]
            )
    if not val:
        raise ValueError("Too few training samples for a leakage-free validation split")
    return np.setdiff1d(indices, val), np.asarray(val, dtype=int)


def fit_normalizer(X):
    # Per-channel statistics, fitted only on the actual fitting subset.
    mean = X.mean(axis=(0, 2), keepdims=True, dtype=np.float64).astype(np.float32)
    std = X.std(axis=(0, 2), keepdims=True, dtype=np.float64).astype(np.float32)
    return mean, np.maximum(std, 1e-6)


def subset_indices(y, limit, seed, minimum_per_class=1):
    """Small execution checks retain class coverage instead of slicing label-sorted data."""
    if limit is None or limit >= len(y):
        return np.arange(len(y))
    rng = np.random.default_rng(seed)
    chosen = []
    for label in np.unique(y):
        members = np.flatnonzero(y == label)
        rng.shuffle(members)
        chosen.extend(members[:minimum_per_class].tolist())
    if len(chosen) > limit:
        raise ValueError(
            f"Subset limit {limit} is too small to retain class coverage (need {len(chosen)})"
        )
    remaining = np.setdiff1d(np.arange(len(y)), chosen)
    rng.shuffle(remaining)
    chosen.extend(remaining[: limit - len(chosen)].tolist())
    rng.shuffle(chosen)
    return np.asarray(chosen, dtype=int)


def make_loader(X, y, batch_size, shuffle=False, seed=0):
    generator = torch.Generator().manual_seed(seed)
    batch_size = min(batch_size, len(y))
    if shuffle and batch_size < 2:
        raise ValueError("Training requires at least two samples")
    return DataLoader(
        TensorDataset(torch.from_numpy(np.ascontiguousarray(X)), torch.from_numpy(y)),
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        drop_last=shuffle and len(y) % batch_size == 1,
        generator=generator,
    )


@torch.no_grad()
def predict_probabilities(model, X, device, batch_size=64):
    model.eval()
    outputs = []
    for start in range(0, len(X), batch_size):
        x = torch.as_tensor(np.ascontiguousarray(X[start : start + batch_size]), device=device)
        logits = model(x)
        outputs.append(logits.softmax(-1).cpu().numpy())
    return np.concatenate(outputs)


_CHECKPOINT_VERSION = 2
_PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _atomic_torch_save(payload, path):
    """Replace only after a complete, flushed write; interrupted writes stay .tmp."""
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as stream:
        torch.save(payload, stream)
        stream.flush()
        os.fsync(stream.fileno())
    replace_file(temporary, path)


def _atomic_json(payload, path):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    replace_file(temporary, path)


def _write_history(rows, path):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
        stream.flush()
        os.fsync(stream.fileno())
    replace_file(temporary, path)


def _fingerprint(model, arrays, config, device):
    # Runtime controls do not change training, so checkpoint frequency may change
    # when restarting. Epoch budget, seed, preprocessing and architecture do.
    ignored = {"output_dir", "overwrite", "resume", "checkpoint_every", "log_every"}
    stable = {key: value for key, value in config.items() if key not in ignored}
    specification = {
        "format_version": _CHECKPOINT_VERSION,
        "config": stable,
        "effective_device": str(device),
        "model_class": f"{type(model).__module__}.{type(model).__qualname__}",
        "modules": [
            (name, type(module).__module__, type(module).__qualname__, module.extra_repr())
            for name, module in model.named_modules()
        ],
        "state_spec": [
            (key, list(value.shape), str(value.dtype)) for key, value in model.state_dict().items()
        ],
    }
    digest = hashlib.sha256(json.dumps(specification, sort_keys=True, default=str).encode())
    for array in arrays:
        array = np.asarray(array)
        if array.dtype.hasobject:
            raise TypeError("Training arrays must be numeric")
        digest.update(json.dumps([list(array.shape), str(array.dtype)]).encode())
        if array.size:
            digest.update(memoryview(np.ascontiguousarray(array)).cast("B"))
    return digest.hexdigest()


def _capture_rng(loader):
    numpy_state = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": {
            "name": numpy_state[0],
            "keys": numpy_state[1].tolist(),
            "position": int(numpy_state[2]),
            "has_gauss": int(numpy_state[3]),
            "cached_gaussian": float(numpy_state[4]),
        },
        "torch_cpu": torch.get_rng_state().cpu(),
        "torch_cuda": [state.cpu() for state in torch.cuda.get_rng_state_all()]
        if torch.cuda.is_initialized()
        else [],
        "loader": loader.generator.get_state().cpu(),
    }


def _restore_rng(state, loader):
    random.setstate(state["python"])
    n = state["numpy"]
    np.random.set_state(
        (
            n["name"],
            np.asarray(n["keys"], dtype=np.uint32),
            n["position"],
            n["has_gauss"],
            n["cached_gaussian"],
        )
    )
    torch.set_rng_state(state["torch_cpu"].cpu())
    if state["torch_cuda"]:
        if not torch.cuda.is_available() or len(state["torch_cuda"]) != torch.cuda.device_count():
            raise RuntimeError(
                "Saved CUDA RNG device count differs; exact resume requires the original device setup"
            )
        torch.cuda.set_rng_state_all([value.cpu() for value in state["torch_cuda"]])
    loader.generator.set_state(state["loader"].cpu())


def _check_saved(saved, fingerprint, path):
    if (
        saved.get("format_version") != _CHECKPOINT_VERSION
        or saved.get("fingerprint") != fingerprint
    ):
        raise ValueError(
            f"Checkpoint fingerprint mismatch at {path}: model, data or training settings changed; use a separate output directory or overwrite explicitly"
        )


def _load_local_checkpoint(path):
    # There is deliberately no remote/arbitrary checkpoint-file argument. Only
    # fixed names in project output directories are accepted, including symlinks.
    path = Path(path).resolve()
    if not path.is_relative_to(_PROJECT_ROOT):
        raise ValueError("Checkpoint loading is restricted to this project directory")
    return torch.load(path, map_location="cpu", weights_only=True)


def fit_torch(model, X, y, X_val, y_val, out_dir, config, device):
    """Train or resume a member at its last committed epoch boundary.

    latest.pt stores the last committed training state including optimizer and RNGs.
    The existing best.pt filename holds only the final epoch for new runs.
    Validation metrics are diagnostic and never select weights.
    """
    if config.get("patience", 0) != 0:
        raise ValueError("Fixed final-epoch training requires patience=0")
    session_started = time.perf_counter()
    out_dir = Path(out_dir).resolve()
    if not out_dir.is_relative_to(_PROJECT_ROOT):
        raise ValueError("Training checkpoints must be stored inside this project directory")
    out_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_every = int(config.get("checkpoint_every", 10))
    if checkpoint_every < 1:
        raise ValueError("checkpoint_every must be positive")
    if int(config["epochs"]) < 1:
        raise ValueError("epochs must be positive")
    if len(X_val) != len(y_val):
        raise ValueError("Validation values and labels must have equal lengths")
    has_validation = len(y_val) > 0
    selection_metric = "final_epoch"
    saved_config = json.loads(json.dumps(config, default=str))
    fingerprint = _fingerprint(model, (X, y, X_val, y_val), config, device)
    complete_path = out_dir / "training_complete.json"
    latest_path = out_dir / "latest.pt"
    best_path = out_dir / "best.pt"
    status_path = out_dir / "training_status.json"
    resume = bool(config.get("resume", True)) and not bool(config.get("overwrite", False))
    model.to(device)
    if not resume:
        for path in (complete_path, latest_path, best_path, status_path, out_dir / "history.csv"):
            path.unlink(missing_ok=True)
    if resume and complete_path.exists():
        complete = json.loads(complete_path.read_text(encoding="utf-8"))
        _check_saved(complete, fingerprint, complete_path)
        best_saved = _load_local_checkpoint(best_path)
        _check_saved(best_saved, fingerprint, best_path)
        if (
            best_saved["epoch"] != config["epochs"]
            or complete["result"]["epochs_trained"] != config["epochs"]
        ):
            raise ValueError("Completed checkpoint does not match the configured final epoch")
        model.load_state_dict(best_saved["model"])
        model.eval()
        print(
            f"  already trained: {complete['result']['epochs_trained']} epochs -> {out_dir.name}",
            flush=True,
        )
        return dict(
            complete["result"],
            skipped_completed=True,
            resume_from_epoch=complete["result"]["epochs_trained"],
        )
    loader = make_loader(X, y, config["batch_size"], True, config["seed"])
    optimizer_name = config.get("optimizer", "adam").lower()
    if optimizer_name not in {"adam", "adamw"}:
        raise ValueError("optimizer must be adam or adamw")
    optimizer_class = torch.optim.AdamW if optimizer_name == "adamw" else torch.optim.Adam
    optimizer = optimizer_class(
        model.parameters(), lr=config["lr"], weight_decay=config["weight_decay"]
    )
    scheduler_name = config.get("scheduler", "plateau").lower()
    if scheduler_name not in {"none", "plateau"}:
        raise ValueError("scheduler must be none or plateau")
    scheduler = (
        torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.5, patience=50, min_lr=1e-4
        )
        if scheduler_name == "plateau"
        else None
    )
    fic_epsilon = config.get("fic_epsilon")
    if fic_epsilon is not None:
        fic_epsilon = float(fic_epsilon)
        if not np.isfinite(fic_epsilon) or fic_epsilon <= 0:
            raise ValueError("FIC epsilon must be finite and positive")
    sam_rho = config.get("sam_rho")
    if sam_rho is not None and (
        not math.isfinite(sam_rho) or sam_rho < 0 or fic_epsilon is not None
    ):
        raise ValueError("SAM requires nonnegative finite rho and FIC disabled")
    criterion = torch.nn.CrossEntropyLoss()
    resume_epoch = 0
    previous_seconds = 0.0
    rows = []
    if resume and latest_path.exists():
        latest = _load_local_checkpoint(latest_path)
        _check_saved(latest, fingerprint, latest_path)
        model.load_state_dict(latest["model"])
        optimizer.load_state_dict(latest["optimizer"])
        if scheduler is not None:
            if latest["scheduler"] is None:
                raise ValueError("Saved scheduler does not match the requested scheduler")
            scheduler.load_state_dict(latest["scheduler"])
        elif latest["scheduler"] is not None:
            raise ValueError("Saved scheduler does not match the requested scheduler")
        resume_epoch = latest["epoch"]
        previous_seconds = latest["training_seconds"]
        rows = latest["history"]
        _restore_rng(latest["rng"], loader)
        print(f"  resuming after epoch {resume_epoch}/{config['epochs']}", flush=True)

    def status(state, epoch):
        return dict(
            format_version=_CHECKPOINT_VERSION,
            fingerprint=fingerprint,
            state=state,
            epoch=epoch,
            target_epochs=int(config["epochs"]),
            selection_metric=selection_metric,
            seed=int(config["seed"]),
            updated_at=datetime.now(timezone.utc).isoformat(),
        )

    def commit(epoch):
        snapshot = dict(
            format_version=_CHECKPOINT_VERSION,
            fingerprint=fingerprint,
            epoch=epoch,
            next_epoch=epoch + 1,
            model=model.state_dict(),
            optimizer=optimizer.state_dict(),
            scheduler=scheduler.state_dict() if scheduler else None,
            rng=_capture_rng(loader),
            selection_metric=selection_metric,
            history=rows,
            training_seconds=previous_seconds + time.perf_counter() - session_started,
            config=saved_config,
        )
        _atomic_torch_save(snapshot, latest_path)
        _write_history(rows, out_dir / "history.csv")
        _atomic_json(status("running", epoch), status_path)

    _atomic_json(status("running", resume_epoch), status_path)
    for epoch in range(resume_epoch + 1, int(config["epochs"]) + 1):
        begin = time.perf_counter()
        model.train()
        total = 0.0
        seen = 0
        fic_steps = fic_clipped_steps = 0
        fic_before = fic_after = fic_max_norm_after = 0.0
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = criterion(logits, yb)
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite training loss")
            loss.backward()
            if sam_rho is not None:
                sam_second_backward(model, optimizer, xb, yb, criterion, sam_rho)
            if fic_epsilon is not None:
                diagnostic = apply_fisher_constraint(model.parameters(), fic_epsilon)
                fic_steps += 1
                fic_clipped_steps += int(diagnostic["clipped"])
                fic_before += diagnostic["squared_norm_before"]
                fic_after += diagnostic["squared_norm_after"]
                fic_max_norm_after = max(fic_max_norm_after, diagnostic["norm_after"])
            optimizer.step()
            total += loss.item() * len(yb)
            seen += len(yb)
        model.eval()
        val_loss = val_accuracy = None
        if has_validation:
            val_loss = 0.0
            correct = 0
            with torch.no_grad():
                for xv, yv in make_loader(X_val, y_val, config["batch_size"]):
                    xv, yv = xv.to(device), yv.to(device)
                    z = model(xv)
                    val_loss += criterion(z, yv).item() * len(yv)
                    correct += (z.argmax(-1) == yv).sum().item()
            val_loss /= len(y_val)
            val_accuracy = correct / len(y_val)
            if not np.isfinite(val_loss):
                raise FloatingPointError("Non-finite validation loss")
        train_loss = total / max(1, seen)
        if scheduler is not None:
            scheduler.step(train_loss)
        row = dict(
            epoch=epoch,
            train_loss=train_loss,
            val_loss=val_loss,
            val_accuracy=val_accuracy,
            lr=optimizer.param_groups[0]["lr"],
            seconds=time.perf_counter() - begin,
        )
        if fic_epsilon is not None:
            # Averages and fraction are per optimizer update, not per example.
            row.update(
                fic_squared_norm_before=fic_before / max(1, fic_steps),
                fic_squared_norm_after=fic_after / max(1, fic_steps),
                fic_clip_fraction=fic_clipped_steps / max(1, fic_steps),
                fic_max_norm_after=fic_max_norm_after,
            )
        rows.append(row)
        log_every = max(1, int(config.get("log_every", 1)))
        if epoch % log_every == 0 or epoch == 1 or epoch == int(config["epochs"]):
            fic_log = (
                f" fic_clip={fic_clipped_steps}/{fic_steps}" if fic_epsilon is not None else ""
            )
            validation_log = (
                f" val_loss={val_loss:.4f} val_acc={val_accuracy:.3f}" if has_validation else ""
            )
            print(
                f"  epoch {epoch}/{config['epochs']}: loss={train_loss:.4f}{validation_log}{fic_log}",
                flush=True,
            )
        if epoch % checkpoint_every == 0 or epoch == config["epochs"]:
            commit(epoch)

    # Recreate the inference file even if interrupted after the final latest.pt.
    if len(rows) != config["epochs"] or rows[-1]["epoch"] != config["epochs"]:
        raise RuntimeError("Missing final training epoch")
    model.eval()
    final = rows[-1]
    checkpoint = dict(
        format_version=_CHECKPOINT_VERSION,
        fingerprint=fingerprint,
        model=model.state_dict(),
        epoch=final["epoch"],
        val_loss=final["val_loss"],
        selection_metric=selection_metric,
        config=saved_config,
    )
    _atomic_torch_save(checkpoint, best_path)
    _write_history(rows, out_dir / "history.csv")
    result = dict(
        seed=int(config["seed"]),
        final_epoch=final["epoch"],
        final_train_loss=final["train_loss"],
        final_val_loss=final["val_loss"],
        selection_metric=selection_metric,
        epochs_trained=len(rows),
        training_seconds=previous_seconds + time.perf_counter() - session_started,
        resume_from_epoch=resume_epoch,
        skipped_completed=False,
    )
    _atomic_json(
        dict(format_version=_CHECKPOINT_VERSION, fingerprint=fingerprint, result=result),
        complete_path,
    )
    _atomic_json(status("completed", len(rows)), status_path)
    return result
