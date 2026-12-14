"""SAM Algorithm 1: global perturbation, second gradient and restored weights."""

from copy import deepcopy

import numpy as np
import pytest
import torch
from torch import nn

from experiments.timing import DATASETS, parse_args, training_folder
from tsbench import cli, training
from tsbench.sam import sam_second_backward


@pytest.mark.parametrize("dataset", DATASETS)
@pytest.mark.parametrize("method", ["fic", "sam"])
def test_benchmark_compares_against_epsilon_two(dataset, method):
    opts = parse_args(["--dataset", dataset, "--method", method])
    assert opts.epsilon == 2.0


def test_benchmark_reuse_requires_complete_local_run(tmp_path):
    import json

    folder = tmp_path / "weights"
    folder.mkdir()
    entry = {"state": "complete", "output_dir": str(folder)}
    plan = {"runs": {"Heartbeat/seed_0": entry}}
    path = tmp_path / "run_plan.json"
    path.write_text(json.dumps(plan), encoding="utf-8")
    assert training_folder(tmp_path, "Heartbeat") == folder
    for state, source in [("running", folder), ("complete", tmp_path.parent)]:
        entry.update(state=state, output_dir=str(source))
        path.write_text(json.dumps(plan), encoding="utf-8")
        with pytest.raises(ValueError):
            training_folder(tmp_path, "Heartbeat")


class Quadratic(nn.Module):
    def __init__(self):
        super().__init__()
        self.a = nn.Parameter(torch.tensor(3.0))
        self.b = nn.Parameter(torch.tensor(4.0))
        self.inputs = []

    def forward(self, x):
        self.inputs.append(x)
        return torch.stack([self.a.expand(len(x)), self.b.expand(len(x))], dim=1)


def quadratic_loss(prediction, target):
    return 0.5 * (prediction - target).square().sum(1).mean()


@pytest.mark.parametrize("rho", [0.0, 1.0])
def test_algorithm_one_global_norm_second_gradient_and_one_base_update(rho):
    model = Quadratic()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1, weight_decay=0.2)
    X, y = torch.zeros(2, 1), torch.zeros(2, 2)
    quadratic_loss(model(X), y).backward()
    sam_second_backward(model, optimizer, X, y, quadratic_loss, rho)
    # ||(3,4)||=5. Both parameter tensors share this one perturbation radius.
    gradients = [3.0 + rho * 3.0 / 5.0, 4.0 + rho * 4.0 / 5.0]
    assert model.a.item() == 3.0 and model.b.item() == 4.0
    assert [model.a.grad.item(), model.b.grad.item()] == pytest.approx(gradients)
    assert len(model.inputs) == 2 and all(value is X for value in model.inputs)
    optimizer.step()
    assert model.a.item() == pytest.approx(3.0 - 0.1 * (gradients[0] + 0.2 * 3.0))
    assert model.b.item() == pytest.approx(4.0 - 0.1 * (gradients[1] + 0.2 * 4.0))


def test_bn_keeps_exactly_first_pass_state_like_official_implementation():
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(2, 3), nn.BatchNorm1d(3), nn.Linear(3, 2))
    X, y = (
        torch.tensor([[1.0, 2.0], [3.0, 1.0], [-2.0, 4.0], [2.0, -1.0]]),
        torch.tensor([0, 1, 0, 1]),
    )
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    criterion = nn.CrossEntropyLoss()
    criterion(model(X), y).backward()
    first_buffers = {name: value.clone() for name, value in model.named_buffers()}
    sam_second_backward(model, optimizer, X, y, criterion, 0.1)
    assert all(torch.equal(first_buffers[name], value) for name, value in model.named_buffers())
    assert model[1].num_batches_tracked.item() == 1 and model[1].training


def test_failed_second_pass_restores_weights_and_bn_buffers():
    model = nn.Sequential(nn.BatchNorm1d(2), nn.Linear(2, 2))
    X, y = torch.tensor([[1.0, 3.0], [2.0, 5.0]]), torch.tensor([0, 1])
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    nn.CrossEntropyLoss()(model(X), y).backward()
    before = deepcopy(model.state_dict())

    def broken(prediction, target):
        raise RuntimeError("second loss failed")

    with pytest.raises(RuntimeError, match="second loss failed"):
        sam_second_backward(model, optimizer, X, y, broken, 0.1)
    assert all(torch.equal(before[name], value) for name, value in model.state_dict().items())


def test_training_passes_only_second_gradient_to_adamw(tmp_path, monkeypatch):
    X = np.array([[[1.0, 2.0]], [[-1.0, 3.0]]], np.float32)
    y = np.array([0, 1], np.int64)
    torch.manual_seed(0)
    model = nn.Sequential(nn.Flatten(), nn.Linear(2, 2))
    reference = deepcopy(model)
    parameters = list(reference.parameters())
    first = torch.autograd.grad(
        nn.CrossEntropyLoss()(reference(torch.from_numpy(X)), torch.from_numpy(y)), parameters
    )
    norm = torch.cat([gradient.flatten() for gradient in first]).norm()
    with torch.no_grad():
        for p, gradient in zip(parameters, first):
            p.add_(0.1 * gradient / norm)
    expected = torch.autograd.grad(
        nn.CrossEntropyLoss()(reference(torch.from_numpy(X)), torch.from_numpy(y)), parameters
    )
    observed = []
    original = torch.optim.AdamW

    class InspectAdamW(original):
        def step(self, *args, **kwargs):
            observed.append(
                [p.grad.clone() for group in self.param_groups for p in group["params"]]
            )
            return super().step(*args, **kwargs)

    monkeypatch.setattr(torch.optim, "AdamW", InspectAdamW)
    config = dict(
        seed=0,
        epochs=1,
        batch_size=2,
        lr=0.005,
        weight_decay=0.0001,
        patience=0,
        optimizer="adamw",
        scheduler="none",
        fic_epsilon=None,
        sam_rho=0.1,
    )
    training.fit_torch(model, X, y, X[:0], y[:0], tmp_path, config, "cpu")
    assert len(observed) == 1
    assert all(
        torch.allclose(actual, wanted, atol=1e-7) for actual, wanted in zip(observed[0], expected)
    )


def test_cli_requires_explicit_sam_radius_and_disables_fic(tmp_path, monkeypatch):
    assert cli.parse_args(["run"]).sam_rho is None
    calls = []
    from tsbench import data

    monkeypatch.setattr(data, "load_dataset", lambda *args, **kwargs: calls.append(args))
    for flags in (
        ["--sam-rho", ".05"],
        ["--no-fic", "--sam-rho", "-1"],
        ["--no-fic", "--sam-rho", "nan"],
    ):
        with pytest.raises(ValueError, match="sam-rho"):
            cli.main(["run", "--output-dir", str(tmp_path), *flags])
    assert calls == []
    parsed = cli.parse_args(
        ["run", "--no-fic", "--sam-rho", ".05", "--seeds", "0", "--ensemble-size", "5"]
    )
    assert parsed.fic_epsilon is None and parsed.sam_rho == 0.05
    assert parsed.seeds == [0] and parsed.ensemble_size == 5


def test_timing_batch_only_needs_train_split(tmp_path, monkeypatch):
    from experiments import timing

    monkeypatch.setattr(timing, "PROJECT", tmp_path)
    data = tmp_path / "data/UEA/Heartbeat"
    data.mkdir(parents=True)
    (data / "Heartbeat_TRAIN.ts").write_text(
        "@problemName Heartbeat\n@timestamps false\n@univariate true\n"
        "@classLabel true a b\n@data\n1,3:b\n5,7:a\n"
    )
    np.savez(tmp_path / "normalizer.npz", mean=np.float32(1), std=np.float32(2))
    cfg = dict(
        dataset="Heartbeat",
        archive="UEA",
        batch_size=2,
        dataset_identity=dict(train_shape=[2, 1, 2], classes=["a", "b"]),
    )
    x, y = timing.training_batch(tmp_path, cfg)
    np.testing.assert_array_equal(x, [[[0, 1]], [[2, 3]]])
    np.testing.assert_array_equal(y, [1, 0])
