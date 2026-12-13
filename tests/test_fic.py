"""FIC equations and integration checked with tiny synthetic CPU networks."""

import math

import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn

import tsbench.training as training
from tsbench.fic import apply_fisher_constraint


def parameter_with_gradient(values):
    parameter = nn.Parameter(torch.zeros(len(values)))
    parameter.grad = torch.tensor(values, dtype=parameter.dtype)
    return parameter


def test_fic_scales_one_global_gradient_and_uses_sqrt_epsilon_bound():
    first = parameter_with_gradient([3.0])
    second = parameter_with_gradient([4.0])
    diagnostic = apply_fisher_constraint(iter([first, second]), epsilon=2.0)
    expected_scale = math.sqrt(2.0 / 25.0)
    assert diagnostic["squared_norm_before"] == 25.0
    assert diagnostic["clipped"] is True
    assert diagnostic["scale"] == expected_scale
    assert torch.allclose(first.grad, torch.tensor([3.0 * expected_scale]))
    assert torch.allclose(second.grad, torch.tensor([4.0 * expected_scale]))
    assert diagnostic["norm_after"] == pytest.approx(math.sqrt(2.0), rel=1e-6)
    assert diagnostic["squared_norm_after"] == pytest.approx(2.0, rel=1e-6)
    # Independent tensor clipping would change the 3:4 direction and violate
    # the single global squared-norm budget after concatenation.
    assert (first.grad / second.grad).item() == pytest.approx(3.0 / 4.0)


def test_fic_leaves_small_zero_missing_and_frozen_gradients_unchanged():
    small = parameter_with_gradient([0.1, -0.2])
    zero = parameter_with_gradient([0.0])
    missing = nn.Parameter(torch.ones(2))
    frozen = nn.Parameter(torch.zeros(1), requires_grad=False)
    frozen.grad = torch.tensor([100.0])
    before = small.grad.clone()
    diagnostic = apply_fisher_constraint([small, zero, missing, frozen], epsilon=2.0)
    assert not diagnostic["clipped"] and diagnostic["scale"] == 1.0
    assert torch.equal(small.grad, before)
    assert torch.equal(zero.grad, torch.zeros(1))
    assert missing.grad is None and frozen.grad.item() == 100.0
    assert diagnostic["squared_norm_before"] == pytest.approx(0.05)
    assert apply_fisher_constraint([], 2.0)["squared_norm_after"] == 0.0


def test_fic_threshold_equality_does_not_change_the_gradient():
    parameter = parameter_with_gradient([1.0, 1.0])
    diagnostic = apply_fisher_constraint([parameter], 2.0)
    assert diagnostic["clipped"] and diagnostic["scale"] == 1.0
    assert torch.equal(parameter.grad, torch.ones(2))


@pytest.mark.parametrize("epsilon", [0.0, -1.0, float("nan"), float("inf")])
def test_fic_rejects_invalid_bounds(epsilon):
    with pytest.raises(ValueError, match="finite and positive"):
        apply_fisher_constraint([parameter_with_gradient([1.0])], epsilon)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
def test_fic_rejects_nonfinite_gradients_before_modifying_any(value):
    valid = parameter_with_gradient([3.0])
    invalid = parameter_with_gradient([value])
    with pytest.raises(FloatingPointError, match="Non-finite"):
        apply_fisher_constraint([valid, invalid], 2.0)
    assert valid.grad.item() == 3.0


def test_fic_norm_accumulation_does_not_overflow_for_finite_float32_gradient():
    parameter = parameter_with_gradient([1e20])
    diagnostic = apply_fisher_constraint([parameter], 2.0)
    assert math.isfinite(diagnostic["squared_norm_before"])
    assert torch.isfinite(parameter.grad).all()
    assert diagnostic["squared_norm_after"] == pytest.approx(2.0, rel=1e-6)


def config(**overrides):
    result = dict(
        seed=7,
        epochs=4,
        batch_size=8,
        lr=0.005,
        weight_decay=0.0001,
        patience=0,
        checkpoint_every=1,
        log_every=100,
        optimizer="adamw",
        scheduler="none",
        fic_epsilon=2.0,
    )
    result.update(overrides)
    return result


def samples():
    labels = np.tile([0, 1], 4).astype(np.int64)
    values = np.repeat(np.where(labels == 0, 10.0, -10.0)[:, None, None], 4, axis=2)
    values = values.astype(np.float32)
    return values, labels, values[:4].copy(), labels[:4].copy()


def fresh_model(seed=7):
    training.seed_everything(seed)
    model = nn.Sequential(nn.Flatten(), nn.Linear(4, 2))
    with torch.no_grad():
        model[1].weight.zero_()
        model[1].bias.zero_()
    return model


@pytest.fixture
def cpu_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def test_optimizer_receives_constrained_gradient_and_adamw_settings(
    tmp_path, monkeypatch, cpu_thread
):
    original_adamw = torch.optim.AdamW
    observed = []

    class InspectAdamW(original_adamw):
        def step(self, *args, **kwargs):
            observed.append(
                dict(
                    gradients=[
                        parameter.grad.clone()
                        for group in self.param_groups
                        for parameter in group["params"]
                    ],
                    lr=self.param_groups[0]["lr"],
                    weight_decay=self.param_groups[0]["weight_decay"],
                )
            )
            return super().step(*args, **kwargs)

    def forbidden_scheduler(*args, **kwargs):
        raise AssertionError("Uni scheduler=none must not construct ReduceLROnPlateau")

    expected_model = fresh_model()
    X, y, _, _ = samples()
    nn.CrossEntropyLoss()(expected_model(torch.from_numpy(X)), torch.from_numpy(y)).backward()
    raw = [parameter.grad.clone() for parameter in expected_model.parameters()]
    squared_norm = sum(gradient.double().square().sum().item() for gradient in raw)
    expected = [gradient * math.sqrt(2.0 / squared_norm) for gradient in raw]
    monkeypatch.setattr(training.torch.optim, "AdamW", InspectAdamW)
    monkeypatch.setattr(training.torch.optim.lr_scheduler, "ReduceLROnPlateau", forbidden_scheduler)
    training.fit_torch(fresh_model(), *samples(), tmp_path / "one_update", config(epochs=1), "cpu")
    assert len(observed) == 1
    assert observed[0]["lr"] == 0.005 and observed[0]["weight_decay"] == 0.0001
    for actual, reference in zip(observed[0]["gradients"], expected):
        assert torch.equal(actual, reference)
    assert sum(
        value.double().square().sum().item() for value in observed[0]["gradients"]
    ) == pytest.approx(2.0, rel=1e-6)
    saved = torch.load(tmp_path / "one_update" / "latest.pt", weights_only=True)
    assert saved["scheduler"] is None
    assert saved["optimizer"]["param_groups"][0]["weight_decay"] == 0.0001
    history = pd.read_csv(tmp_path / "one_update" / "history.csv")
    assert history.fic_clip_fraction.iloc[0] == 1.0
    assert history.fic_max_norm_after.iloc[0] == pytest.approx(math.sqrt(2.0), rel=1e-6)


def test_fic_adamw_without_scheduler_resumes_identically(tmp_path, monkeypatch, cpu_thread):
    reference = tmp_path / "reference"
    interrupted = tmp_path / "interrupted"
    training.fit_torch(fresh_model(), *samples(), reference, config(), "cpu")
    atomic_save = training._atomic_torch_save

    class Interruption(Exception):
        pass

    def interrupt_after_second_checkpoint(payload, path):
        atomic_save(payload, path)
        if path.name == "latest.pt" and payload["epoch"] == 2:
            raise Interruption

    monkeypatch.setattr(training, "_atomic_torch_save", interrupt_after_second_checkpoint)
    with pytest.raises(Interruption):
        training.fit_torch(fresh_model(), *samples(), interrupted, config(), "cpu")
    monkeypatch.setattr(training, "_atomic_torch_save", atomic_save)
    resumed = training.fit_torch(
        fresh_model(seed=9), *samples(), interrupted, config(checkpoint_every=2), "cpu"
    )
    assert resumed["resume_from_epoch"] == 2 and resumed["epochs_trained"] == 4
    expected = torch.load(reference / "latest.pt", weights_only=True)
    actual = torch.load(interrupted / "latest.pt", weights_only=True)
    assert expected["scheduler"] is actual["scheduler"] is None
    for key in expected["model"]:
        assert torch.equal(expected["model"][key], actual["model"][key])
    a = pd.read_csv(reference / "history.csv").drop(columns="seconds")
    b = pd.read_csv(interrupted / "history.csv").drop(columns="seconds")
    pd.testing.assert_frame_equal(a, b, check_exact=True)
    assert a.lr.eq(0.005).all()
    assert a.fic_squared_norm_after.le(2.0 + 1e-6).all()


def test_fic_configuration_changes_cannot_reuse_saved_member(tmp_path, cpu_thread):
    directory = tmp_path / "fingerprint"
    training.fit_torch(fresh_model(), *samples(), directory, config(epochs=1), "cpu")
    with pytest.raises(ValueError, match="fingerprint mismatch"):
        training.fit_torch(
            fresh_model(), *samples(), directory, config(epochs=1, fic_epsilon=4.0), "cpu"
        )


def test_disabling_fic_preserves_legacy_history_schema(tmp_path, cpu_thread):
    directory = tmp_path / "unconstrained"
    training.fit_torch(
        fresh_model(), *samples(), directory, config(epochs=1, fic_epsilon=None), "cpu"
    )
    history = pd.read_csv(directory / "history.csv")
    assert not any(column.startswith("fic_") for column in history.columns)


class TrainOnlyTiny(nn.Sequential):
    def forward(self, values):
        if not self.training:
            raise AssertionError("An empty validation split must never cause evaluation")
        return super().forward(values)


def test_full_train_without_validation_uses_final_epoch_and_resumes_exactly(
    tmp_path, monkeypatch, cpu_thread
):
    rng = np.random.default_rng(13)
    X = (rng.normal(size=(20, 1, 4)) * 10).astype(np.float32)
    y = np.tile([0, 1], 10).astype(np.int64)
    empty_X = np.empty((0, 1, 4), dtype=np.float32)
    empty_y = np.empty((0,), dtype=np.int64)
    arguments = (X, y, empty_X, empty_y)
    settings = config(batch_size=4)

    def build(seed=7):
        training.seed_everything(seed)
        return TrainOnlyTiny(
            nn.Flatten(), nn.Linear(4, 8), nn.ReLU(), nn.Dropout(0.3), nn.Linear(8, 2)
        )

    reference = tmp_path / "full_reference"
    interrupted = tmp_path / "full_resume"
    result = training.fit_torch(build(), *arguments, reference, settings, "cpu")
    assert result["selection_metric"] == "final_epoch" and result["final_val_loss"] is None
    atomic_save = training._atomic_torch_save

    class Interruption(Exception):
        pass

    def stop_after_commit(payload, path):
        atomic_save(payload, path)
        if path.name == "latest.pt" and payload["epoch"] == 2:
            raise Interruption

    monkeypatch.setattr(training, "_atomic_torch_save", stop_after_commit)
    with pytest.raises(Interruption):
        training.fit_torch(build(), *arguments, interrupted, settings, "cpu")
    monkeypatch.setattr(training, "_atomic_torch_save", atomic_save)
    resumed = training.fit_torch(build(seed=999), *arguments, interrupted, settings, "cpu")
    assert resumed["resume_from_epoch"] == 2 and resumed["final_val_loss"] is None
    for filename in ("latest.pt", "best.pt"):
        expected = torch.load(reference / filename, weights_only=True)
        actual = torch.load(interrupted / filename, weights_only=True)
        assert expected["selection_metric"] == actual["selection_metric"] == "final_epoch"
        for key in expected["model"]:
            assert torch.equal(expected["model"][key], actual["model"][key])
    history = pd.read_csv(reference / "history.csv").drop(columns="seconds")
    restored = pd.read_csv(interrupted / "history.csv").drop(columns="seconds")
    pd.testing.assert_frame_equal(history, restored, check_exact=True)
    assert history.val_loss.isna().all() and history.val_accuracy.isna().all()
    assert history.fic_clip_fraction.gt(0).any()
    assert history.fic_max_norm_after.le(math.sqrt(2.0) + 1e-6).all()
    assert result["final_train_loss"] == pytest.approx(history.train_loss.iloc[-1])
    best = torch.load(reference / "best.pt", weights_only=True)
    assert best["val_loss"] is None
    assert best["epoch"] == result["final_epoch"] == settings["epochs"]
