"""FIC-TSC ensemble integration on tiny synthetic arrays, never real datasets."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn

from tsbench import data, runner
from tsbench.data import DatasetSplit
from tsbench.models import FICTSC, build_torch_model


@pytest.fixture(autouse=True)
def deterministic_cpu(monkeypatch):
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    monkeypatch.setattr(runner.torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(runner, "environment", lambda: {"synthetic_cpu_fixture": True})
    monkeypatch.setattr(runner, "code_revision", lambda: "fic-runner-fixture")
    yield
    torch.set_num_threads(previous)


def synthetic_dataset(name="UWaveGestureLibrary", archive="UEA", count=16, channels=2):
    rng = np.random.default_rng(53)
    X = rng.normal(3, 2, size=(count, channels, 12)).astype(np.float32)
    y = np.tile([0, 1], (count + 1) // 2)[:count].astype(np.int64)
    X_test = rng.normal(100, 1, size=(4, channels, 12)).astype(np.float32)
    return DatasetSplit(
        X,
        y,
        X_test,
        np.array([0, 1, 0, 1], np.int64),
        name,
        archive,
        {"classes": ["a", "b"], "source": {"zip_sha256": "synthetic-no-network"}},
    )


def options(output, **overrides):
    values = dict(
        output_dir=str(output),
        data_dir="synthetic-cache",
        device="cpu",
        profile="benchmark",
        epochs=2,
        ensemble_size=5,
        patience=0,
        normalization="train",
        model_config={"depth": 3, "filters": 4},
        checkpoint_every=1,
        log_every=100,
    )
    values.update(overrides)
    return values


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def test_full_train_saved_fic_ensemble_reconstructs_without_fitting_at_test(tmp_path, monkeypatch):
    """A bounded two-epoch CPU unit check exercises the real FIC model and AdamW."""
    dataset = synthetic_dataset()
    trained = runner.run_experiment(
        dataset, "fic_tsc", 0, options(tmp_path / "separate"), stage="train"
    )
    folder = Path(trained["output_dir"])
    assert trained["model"] == "fic_tsc" and trained["training_only"] is True
    assert trained["n_fit"] == len(dataset.y_train) and trained["n_val"] == 0
    assert trained["optimizer"] == "adamw" and trained["lr"] == 0.005
    assert trained["weight_decay"] == 0.0001 and trained["fic_epsilon"] == 2.0
    assert trained["scheduler"] == "none" and trained["checkpoint_metric"] == "final_epoch"
    assert trained["requested_batch_size"] == 64
    assert "/fic_tsc/" in folder.as_posix()
    assert not (folder / "metrics.json").exists()
    split = np.load(folder / "split_indices.npz")
    assert np.array_equal(split["train"], np.arange(len(dataset.y_train)))
    assert split["validation"].size == 0
    with np.load(folder / "normalizer.npz") as normalizer:
        mean, std = normalizer["mean"].copy(), normalizer["std"].copy()
    assert np.allclose(mean, dataset.X_train.mean(axis=(0, 2), keepdims=True))
    assert np.max(mean) < 10  # TEST values around 100 never influence the statistics.
    saved_config = read_json(folder / "config.json")
    probabilities = []
    for member in range(5):
        checkpoint = torch.load(folder / f"member_{member}" / "best.pt", weights_only=True)
        assert checkpoint["config"]["seed"] == member
        assert checkpoint["config"]["model"] == "fic_tsc"
        assert checkpoint["selection_metric"] == "final_epoch" and checkpoint["val_loss"] is None
        latest = torch.load(folder / f"member_{member}" / "latest.pt", weights_only=True)
        assert latest["scheduler"] is None
        assert latest["optimizer"]["param_groups"][0]["lr"] == 0.005
        assert latest["optimizer"]["param_groups"][0]["weight_decay"] == 0.0001
        history = pd.read_csv(folder / f"member_{member}" / "history.csv")
        assert history.val_loss.isna().all()
        assert history.fic_max_norm_after.le(np.sqrt(2.0) + 1e-6).all()
        model = build_torch_model("fic_tsc", 2, 2, 12, saved_config["model_config"])
        assert isinstance(model, FICTSC) and len(model.head) == 3
        model.load_state_dict(checkpoint["model"])
        model.eval()
        with torch.no_grad():
            probabilities.append(
                model(torch.from_numpy((dataset.X_test - mean) / std)).softmax(-1).numpy()
            )
    expected_probabilities = np.mean(probabilities, axis=0)
    preserved = {path: path.read_bytes() for path in folder.rglob("*") if path.is_file()}

    def forbidden(*args, **kwargs):
        raise AssertionError("Test-only execution must not fit a model or refit preprocessing")

    def load(name, **kwargs):
        assert name == dataset.name and kwargs["normalization"] == "none"
        assert kwargs["download"] is False
        return dataset

    with monkeypatch.context() as testing:
        testing.setattr(data, "load_dataset", load)
        testing.setattr(runner, "fit_torch", forbidden)
        testing.setattr(runner, "fit_normalizer", forbidden)
        testing.setattr(runner, "validation_indices", forbidden)
        tested = runner.test_experiment(folder, device="cpu", batch_size=2)
    assert tested["model"] == "fic_tsc" and tested["ensemble_size"] == 5
    assert tested["protocol_id"] == trained["protocol_id"]
    assert tested["n_test"] == len(dataset.y_test)
    assert np.allclose(np.load(folder / "probabilities.npy"), expected_probabilities, atol=1e-6)
    assert all(path.read_bytes() == previous for path, previous in preserved.items())
    # Combined train+test follows the same initialization and probability average.
    combined = runner.run_experiment(dataset, "FIC-TSC", 0, options(tmp_path / "combined"))
    assert combined["protocol_id"] == trained["protocol_id"]
    assert np.allclose(
        np.load(Path(combined["output_dir"]) / "probabilities.npy"),
        expected_probabilities,
        atol=1e-6,
    )


class FixedLogits(nn.Module):
    def __init__(self, classes):
        super().__init__()
        self.logits = nn.Parameter(torch.zeros(classes))

    def forward(self, values):
        return self.logits.expand(len(values), -1)


def test_uni_archive_batches_share_one_protocol_and_average_five_members(tmp_path, monkeypatch):
    fits, predictions = [], []

    def build(name, channels, classes, length, config):
        assert name == "fic_tsc"
        return FixedLogits(classes)

    def no_split(*args, **kwargs):
        raise AssertionError("val_fraction=0 must preserve all official TRAIN samples")

    def fit(model, X, y, X_val, y_val, directory, config, device):
        # A synthetic checkpoint fixture: no optimization or backward pass.
        assert len(X) == len(y) == 70 and len(X_val) == len(y_val) == 0
        fits.append(dict(config))
        with torch.no_grad():
            model.logits.copy_(torch.tensor([float(config["seed"]) ** 2, -1.0]))
        model.eval()
        directory.mkdir(parents=True, exist_ok=True)
        fingerprint = f"fixture-{config['dataset']}-{config['seed']}"
        torch.save(
            dict(
                format_version=1,
                fingerprint=fingerprint,
                model=model.state_dict(),
                config=config,
                epoch=config["epochs"],
                val_loss=None,
                selection_metric="final_epoch",
            ),
            directory / "best.pt",
        )
        detail = dict(
            seed=config["seed"],
            epochs_trained=config["epochs"],
            final_epoch=config["epochs"],
            final_val_loss=None,
            selection_metric="final_epoch",
            training_seconds=0.0,
        )
        runner.save_json(
            directory / "training_complete.json",
            dict(format_version=1, fingerprint=fingerprint, result=detail),
        )
        return detail

    def predict(model, X, device, batch_size):
        assert not model.training
        probabilities = model.logits.detach().softmax(-1).numpy()
        predictions.append(probabilities.copy())
        return np.tile(probabilities, (len(X), 1))

    monkeypatch.setattr(runner, "build_torch_model", build)
    monkeypatch.setattr(runner, "fit_torch", fit)
    monkeypatch.setattr(runner, "predict_probabilities", predict)
    monkeypatch.setattr(runner, "validation_indices", no_split)
    settings = options(tmp_path / "policy", ensemble_size=5, model_config={}, normalization="none")
    uea = runner.run_experiment(synthetic_dataset(count=70), "fic_tsc", 0, settings)
    ucr = runner.run_experiment(synthetic_dataset("FaceAll", "UCR", 70, 1), "fic_tsc", 0, settings)
    assert len(fits) == len(predictions) == 10
    assert [fit["seed"] for fit in fits[:5]] == [0, 1, 2, 3, 4]
    assert [fit["seed"] for fit in fits[5:]] == [0, 1, 2, 3, 4]
    assert all(fit["batch_size"] == 64 for fit in fits[:5])
    assert all(fit["batch_size"] == 16 for fit in fits[5:])
    assert all(
        fit["optimizer"] == "adamw"
        and fit["fic_epsilon"] == 2.0
        and fit["scheduler"] == "none"
        and fit["lr"] == 0.005
        and fit["weight_decay"] == 0.0001
        for fit in fits
    )
    assert uea["protocol_id"] == ucr["protocol_id"]
    assert uea["protocol_variant"] == ucr["protocol_variant"] == "uni"
    assert uea["physical_batch_size"] == 64 and ucr["physical_batch_size"] == 16
    expected = np.mean(predictions[:5], axis=0)
    for result in (uea, ucr):
        assert result["ensemble_size"] == 5 and result["seed"] == 0
        assert result["n_fit"] == 70 and result["n_val"] == 0
        actual = np.load(Path(result["output_dir"]) / "probabilities.npy")
        assert np.allclose(actual, np.tile(expected, (4, 1)))
