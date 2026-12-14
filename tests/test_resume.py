"""Exact interruption/resume, not merely 'can load a state dictionary'."""

import json
import random

import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn

import tsbench.training as training


class StochasticTiny(nn.Module):
    """Exercise model buffers and all three training RNGs using a tiny test net."""

    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Flatten(),
            nn.Linear(12, 16),
            nn.BatchNorm1d(16),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(16, 2),
        )

    def forward(self, x):
        if self.training:
            x = x + random.random() * 0.05 + float(np.random.normal(0, 0.02))
        return self.layers(x)


@pytest.fixture(autouse=True)
def single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def samples():
    rng = np.random.default_rng(3)
    X = rng.normal(size=(20, 1, 12)).astype(np.float32)
    y = np.tile(np.arange(2), 10).astype(np.int64)
    return X[:16], y[:16], X[16:], y[16:]


def config(**overrides):
    result = dict(
        seed=77,
        epochs=8,
        batch_size=4,
        lr=0.005,
        weight_decay=0.0,
        patience=0,
        checkpoint_every=3,
        log_every=100,
        code_revision="resume-test",
    )
    result.update(overrides)
    return result


def fresh_model(seed=77):
    training.seed_everything(seed)
    return StochasticTiny()


def read_checkpoint(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def assert_equal_state(a, b):
    assert a.keys() == b.keys()
    for key in a:
        assert torch.equal(a[key], b[key]), key


@pytest.mark.parametrize("sam_rho", [None, 0.05])
def test_interrupted_training_replays_exactly_and_restores_all_rngs(tmp_path, monkeypatch, sam_rho):
    reference_dir = tmp_path / "reference"
    resumed_dir = tmp_path / "resumed"
    original_save = training._atomic_torch_save
    training.fit_torch(fresh_model(), *samples(), reference_dir, config(sam_rho=sam_rho), "cpu")

    class SimulatedInterruption(Exception):
        pass

    def interrupt_after_commit(payload, path):
        original_save(payload, path)
        if path.name == "latest.pt" and payload["epoch"] == 3:
            raise SimulatedInterruption

    monkeypatch.setattr(training, "_atomic_torch_save", interrupt_after_commit)
    with pytest.raises(SimulatedInterruption):
        training.fit_torch(fresh_model(), *samples(), resumed_dir, config(sam_rho=sam_rho), "cpu")
    partial = read_checkpoint(resumed_dir / "latest.pt")
    assert partial["epoch"] == 3 and partial["next_epoch"] == 4
    assert not (resumed_dir / "training_complete.json").exists()

    # Partial checkpoints must never be exported as the final weights.
    assert not (resumed_dir / "best.pt").exists()
    bad_best = dict(partial)
    bad_best["epoch"] = 999
    bad_best["model"] = {key: torch.zeros_like(value) for key, value in bad_best["model"].items()}
    original_save(bad_best, resumed_dir / "best.pt")
    monkeypatch.setattr(training, "_atomic_torch_save", original_save)
    result = training.fit_torch(
        fresh_model(seed=999),
        *samples(),
        resumed_dir,
        config(checkpoint_every=2, sam_rho=sam_rho),
        "cpu",
    )
    assert result["resume_from_epoch"] == 3
    assert result["epochs_trained"] == 8
    assert result["skipped_completed"] is False
    assert_equal_state(
        read_checkpoint(reference_dir / "latest.pt")["model"],
        read_checkpoint(resumed_dir / "latest.pt")["model"],
    )
    assert_equal_state(
        read_checkpoint(reference_dir / "best.pt")["model"],
        read_checkpoint(resumed_dir / "best.pt")["model"],
    )
    a = pd.read_csv(reference_dir / "history.csv").drop(columns="seconds")
    b = pd.read_csv(resumed_dir / "history.csv").drop(columns="seconds")
    pd.testing.assert_frame_equal(a, b, check_exact=True)
    assert json.loads((resumed_dir / "training_status.json").read_text())["state"] == "completed"


def test_completed_member_is_skipped_without_retraining(tmp_path, monkeypatch):
    directory = tmp_path / "complete"
    args = samples()
    result = training.fit_torch(fresh_model(), *args, directory, config(epochs=2), "cpu")
    completed_model = fresh_model(seed=5)
    expected = read_checkpoint(directory / "best.pt")["model"]

    def forbidden_training(*_args, **_kwargs):
        raise AssertionError("A completed member was trained again")

    monkeypatch.setattr(completed_model, "forward", forbidden_training)
    skipped = training.fit_torch(completed_model, *args, directory, config(epochs=2), "cpu")
    assert skipped["skipped_completed"] is True
    assert skipped["final_epoch"] == result["final_epoch"]
    assert_equal_state(expected, completed_model.state_dict())
    with pytest.raises(ValueError, match="final epoch"):
        training.fit_torch(fresh_model(), *args, directory, config(epochs=3), "cpu")


def test_crash_after_final_checkpoint_only_finishes_completion_marker(tmp_path, monkeypatch):
    directory = tmp_path / "final_commit"
    training.fit_torch(fresh_model(), *samples(), directory, config(epochs=2), "cpu")
    expected = read_checkpoint(directory / "best.pt")["model"]
    (directory / "training_complete.json").unlink()
    model = fresh_model(seed=3)

    def forbidden_training(*_args, **_kwargs):
        raise AssertionError("The final committed epoch was replayed")

    monkeypatch.setattr(model, "forward", forbidden_training)
    result = training.fit_torch(model, *samples(), directory, config(epochs=2), "cpu")
    assert result["resume_from_epoch"] == 2
    assert result["epochs_trained"] == 2
    assert_equal_state(expected, model.state_dict())
    assert (directory / "training_complete.json").is_file()


def test_overwrite_restarts_instead_of_loading_complete_member(tmp_path):
    directory = tmp_path / "overwrite"
    training.fit_torch(fresh_model(), *samples(), directory, config(epochs=2), "cpu")
    result = training.fit_torch(
        fresh_model(), *samples(), directory, config(epochs=2, overwrite=True), "cpu"
    )
    assert result["resume_from_epoch"] == 0
    assert result["skipped_completed"] is False


def test_checkpoint_loader_uses_safe_torch_options(tmp_path, monkeypatch):
    seen = {}
    monkeypatch.setattr(torch, "load", lambda path, **kw: seen.update(kw))
    training._load_local_checkpoint(tmp_path / "best.pt")
    assert seen == {"weights_only": True, "map_location": "cpu"}


def test_early_stop_and_resume_use_last_actual_epoch(tmp_path):
    X = np.ones((8, 1, 2), dtype=np.float32)
    y = np.zeros(8, dtype=np.int64)

    def run(revision):
        model = nn.Sequential(nn.Flatten(), nn.Linear(2, 2))
        return training.fit_torch(
            model,
            X,
            y,
            X,
            1 - y,
            tmp_path,
            config(epochs=10, patience=2, code_revision=revision, checkpoint_every=10),
            "cpu",
        )

    assert run("original")["epochs_trained"] == 3
    assert read_checkpoint(tmp_path / "latest.pt")["epoch"] == 3
    assert run("edited")["skipped_completed"]
    (tmp_path / "training_complete.json").unlink()
    assert run("edited")["epochs_trained"] == 3


def test_final_epoch_export_even_when_validation_loss_rises(tmp_path):
    X = np.ones((8, 1, 2), dtype=np.float32)
    y = np.zeros(8, dtype=np.int64)
    model = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(2, 2))
    result = training.fit_torch(model, X, y, X, 1 - y, tmp_path, config(epochs=3), "cpu")
    history = pd.read_csv(tmp_path / "history.csv")
    assert history.val_loss.iloc[-1] > history.val_loss.iloc[0]
    exported = read_checkpoint(tmp_path / "best.pt")
    assert exported["epoch"] == result["final_epoch"] == 3
    assert_equal_state(exported["model"], read_checkpoint(tmp_path / "latest.pt")["model"])
