"""Separate train/test checks using mocked fitting and prediction only."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from tsbench import data, resources, runner
from tsbench.data import DatasetSplit


class StoredLogits(nn.Module):
    """A saved parameter makes best/latest selection observable without training."""

    def __init__(self, classes=2):
        super().__init__()
        self.logits = nn.Parameter(torch.zeros(classes))

    def forward(self, values):
        return self.logits.expand(len(values), -1)


@pytest.fixture
def staged(tmp_path, monkeypatch):
    rng = np.random.default_rng(12)
    dataset = DatasetSplit(
        rng.normal(3, 2, size=(20, 1, 12)).astype(np.float32),
        np.tile([0, 1], 10).astype(np.int64),
        rng.normal(100, 2, size=(4, 1, 12)).astype(np.float32),
        np.array([0, 1, 0, 1], dtype=np.int64),
        "Coffee",
        "UCR",
        {"classes": ["a", "b"], "source": {"zip_sha256": "synthetic-fixture"}},
    )
    config = dict(
        output_dir=str(tmp_path / "results"),
        data_dir="mock-data",
        epochs=3,
        ensemble_size=5,
        batch_size=4,
        lr=0.001,
        weight_decay=0.0,
        patience=0,
        val_fraction=0.2,
        normalization="train",
        device="cpu",
        profile="benchmark",
        model_config={},
        auto_batch=False,
        resume=True,
    )
    state = SimpleNamespace(dataset=dataset, config=config, fitted=[], predicted=[], loaded=[])

    def build(name, channels, classes, length, model_config):
        assert name == "itime" and channels == 1 and length == 12
        return StoredLogits(classes)

    def fit(model, X, y, X_val, y_val, out_dir, cfg, device):
        # No optimizer or backward pass is used in any test in this module.
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        state.fitted.append(dict(seed=cfg["seed"], X=X.copy(), X_val=X_val.copy()))
        logits = [2.0, -1.0] if cfg["seed"] % 2 == 0 else [-1.0, 3.0]
        with torch.no_grad():
            model.logits.copy_(torch.tensor(logits))
        fingerprint = f"mock-member-{cfg['seed']}"
        torch.save(
            dict(
                format_version=1,
                fingerprint=fingerprint,
                config=cfg,
                model=model.state_dict(),
                epoch=cfg["epochs"],
                val_loss=0.25,
            ),
            out_dir / "best.pt",
        )
        # Use a decoy recovery file to verify that inference loads the exported weights.
        torch.save(dict(model={"logits": torch.tensor([-20.0, 20.0])}), out_dir / "latest.pt")
        result = dict(
            seed=cfg["seed"],
            final_epoch=cfg["epochs"],
            final_val_loss=0.25,
            epochs_trained=cfg["epochs"],
            training_seconds=0.01,
            resume_from_epoch=0,
            skipped_completed=False,
        )
        runner.save_json(
            out_dir / "training_complete.json",
            dict(format_version=1, fingerprint=fingerprint, result=result),
        )
        model.eval()
        return result

    def predict(model, X, device, batch_size=64):
        assert not model.training
        state.predicted.append(
            dict(
                X=X.copy(),
                device=str(device),
                batch_size=batch_size,
                logits=model.logits.detach().cpu().clone(),
            )
        )
        probabilities = model.logits.detach().softmax(-1).cpu().numpy()
        return np.tile(probabilities, (len(X), 1))

    def load(name, **kwargs):
        assert name == dataset.name
        assert kwargs.get("normalization") == "none"
        state.loaded.append(dict(kwargs))
        return state.dataset

    monkeypatch.setattr(runner, "build_torch_model", build)
    monkeypatch.setattr(runner, "fit_torch", fit)
    monkeypatch.setattr(runner, "predict_probabilities", predict)
    monkeypatch.setattr(runner, "environment", lambda: {"test_fixture": True})
    monkeypatch.setattr(runner.torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(data, "load_dataset", load)
    return state


def train_fixture(staged):
    result = runner.run_experiment(staged.dataset, "itime", 0, staged.config, stage="train")
    return result, Path(result["output_dir"])


def forbid_training(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("Test-only evaluation attempted training or preprocessing fitting")

    for name in ("fit_torch", "fit_normalizer", "validation_indices", "seed_everything"):
        monkeypatch.setattr(runner, name, forbidden)
    monkeypatch.setattr(resources, "plan_batch_size", forbidden)


def test_train_only_saves_all_members_and_never_predicts_test_data(staged, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("Train-only execution must not predict the test set")

    monkeypatch.setattr(runner, "predict_probabilities", forbidden)
    result, folder = train_fixture(staged)
    assert result["training_only"] is True
    assert result["n_fit"] == 16 and result["n_val"] == 4
    assert [row["seed"] for row in staged.fitted] == [0, 1, 2, 3, 4]
    assert (folder / "training_result.json").is_file()
    assert all(
        (folder / f"member_{member}" / "training_complete.json").is_file() for member in range(5)
    )
    assert not any(
        (folder / filename).exists()
        for filename in ("metrics.json", "probabilities.npy", "test_predictions.csv")
    )
    assert max(abs(row["X"].mean()) for row in staged.fitted) < 1e-5


def test_test_only_loads_best_members_and_saved_scaling_without_training(staged, monkeypatch):
    trained, folder = train_fixture(staged)
    preserved = {path: path.read_bytes() for path in folder.rglob("*") if path.is_file()}
    with np.load(folder / "normalizer.npz") as saved:
        expected_values = (staged.dataset.X_test - saved["mean"]) / saved["std"]
    forbid_training(monkeypatch)
    # Testing can use current code/device settings while retaining training identity.
    result = runner.test_experiment(folder, device="cpu", batch_size=1)
    assert len(staged.fitted) == 5 and len(staged.predicted) == 5
    assert result["signature"] == trained["signature"]
    assert result["protocol_id"] == trained["protocol_id"]
    assert result["n_test"] == len(staged.dataset.y_test)
    assert staged.loaded and all(row.get("normalization") == "none" for row in staged.loaded)
    assert all(call["batch_size"] == 1 and call["device"] == "cpu" for call in staged.predicted)
    assert all(np.allclose(call["X"], expected_values) for call in staged.predicted)
    expected_logits = [torch.tensor([2.0, -1.0]), torch.tensor([-1.0, 3.0])] * 2 + [
        torch.tensor([2.0, -1.0])
    ]
    assert all(
        torch.equal(call["logits"], logits)
        for call, logits in zip(staged.predicted, expected_logits)
    )
    probabilities = np.mean([values.softmax(-1).numpy() for values in expected_logits], axis=0)
    assert np.allclose(np.load(folder / "probabilities.npy"), np.tile(probabilities, (4, 1)))
    assert json.loads((folder / "metrics.json").read_text(encoding="utf-8"))["n_test"] == 4
    assert all(path.read_bytes() == original for path, original in preserved.items())


def test_missing_weights_never_publish_partial_predictions(staged, monkeypatch):
    _, folder = train_fixture(staged)
    (folder / "member_1/best.pt").unlink()
    forbid_training(monkeypatch)
    with pytest.raises(FileNotFoundError):
        runner.test_experiment(folder, device="cpu")
    assert not (folder / "metrics.json").exists()


def test_evaluation_only_needs_weights_and_preprocessing(staged, monkeypatch):
    _, folder = train_fixture(staged)
    (folder / "member_1/training_complete.json").unlink()
    (folder / "split_indices.npz").unlink()
    (folder / "dataset.json").unlink()
    forbid_training(monkeypatch)
    assert runner.test_experiment(folder, device="cpu")["n_test"] == 4


def test_combined_run_still_trains_then_averages_member_predictions(staged):
    result = runner.run_experiment(staged.dataset, "itime", 0, staged.config)
    assert len(staged.fitted) == len(staged.predicted) == 5
    assert result["ensemble_size"] == 5 and result["n_test"] == 4
    assert (Path(result["output_dir"]) / "metrics.json").is_file()


@pytest.mark.parametrize("missing", ["probabilities.npy", "test_predictions.csv", "metrics.json"])
def test_run_repairs_missing_predictions_from_final_weights_only(staged, monkeypatch, missing):
    result = runner.run_experiment(staged.dataset, "itime", 0, staged.config)
    folder = Path(result["output_dir"])
    (folder / missing).unlink()
    forbid_training(monkeypatch)
    restored = runner.run_experiment(staged.dataset, "itime", 0, staged.config)
    assert (folder / missing).is_file()
    assert restored["test_source"] == "saved_final_checkpoints"
    assert restored["accuracy"] == result["accuracy"]


def test_run_reuses_metrics_without_reading_weights(staged):
    result = runner.run_experiment(staged.dataset, "itime", 0, staged.config)
    (Path(result["output_dir"]) / "member_0/best.pt").unlink()
    assert (
        runner.run_experiment(staged.dataset, "itime", 0, staged.config)["accuracy"]
        == result["accuracy"]
    )
    assert len(staged.fitted) == 5


def test_single_run_writes_directly_and_checks_identity(staged):
    staged.config["single_run"] = True
    folder = Path(staged.config["output_dir"])
    result = runner.run_experiment(staged.dataset, "itime", 0, staged.config)
    assert Path(result["output_dir"]) == folder
    assert (folder / "metrics.json").is_file()
    assert (folder / "member_0/best.pt").is_file()
    assert (
        runner.run_experiment(staged.dataset, "itime", 0, staged.config)["accuracy"]
        == result["accuracy"]
    )
    staged.config["ensemble_size"] = 2
    with pytest.raises(ValueError, match="Run settings changed"):
        runner.run_experiment(staged.dataset, "itime", 0, staged.config)


def test_failed_publish_restores_previous_evaluation(staged, monkeypatch, capsys):
    _, folder = train_fixture(staged)
    runner.test_experiment(folder, device="cpu")
    names = ["metrics.json", "test_predictions.csv", "probabilities.npy", "test_environment.json"]
    before = {name: (folder / name).read_bytes() for name in names}
    replace = runner.replace_file

    def fail_last(source, target):
        if target == folder / "metrics.json":
            raise PermissionError("locked metrics")
        replace(source, target)

    capsys.readouterr()
    monkeypatch.setattr(runner, "replace_file", fail_last)
    monkeypatch.setattr(runner, "environment", lambda: {"different": True})
    with pytest.raises(PermissionError, match="locked metrics"):
        runner.test_experiment(folder, device="cpu")
    assert "DONE" not in capsys.readouterr().out
    assert {name: (folder / name).read_bytes() for name in names} == before


def test_missing_archive_metadata_accepts_identical_manual_splits(staged, monkeypatch):
    _, folder = train_fixture(staged)
    staged.dataset.metadata.pop("source")
    forbid_training(monkeypatch)
    result = runner.test_experiment(folder, device="cpu")
    assert result["n_test"] == len(staged.dataset.y_test)


def test_class_mapping_must_match_model_outputs(staged):
    _, folder = train_fixture(staged)
    staged.dataset.metadata["classes"].reverse()
    with pytest.raises(ValueError, match="Class mapping"):
        runner.test_experiment(folder, device="cpu")
    assert not staged.predicted


@pytest.mark.parametrize("single", [True, False])
def test_missing_metadata_reuses_matching_training(staged, single):
    staged.config["single_run"] = single
    result = runner.run_experiment(staged.dataset, "itime", 0, staged.config)
    staged.dataset.metadata.pop("source")
    repeated = runner.run_experiment(staged.dataset, "itime", 0, staged.config)
    assert result["output_dir"] == repeated["output_dir"]
    assert len(staged.fitted) == 5


def test_seeded_ensemble_and_repacked_data_can_be_evaluated(staged, monkeypatch):
    staged.config.update(ensemble_size=2)
    result = runner.run_experiment(staged.dataset, "itime", 3, staged.config)
    assert [m["seed"] for m in result["training"]] == [6, 7]
    folder = Path(result["output_dir"])
    expected = np.load(folder / "probabilities.npy")
    staged.dataset.metadata["source"]["zip_sha256"] = "repacked"
    forbid_training(monkeypatch)
    repeated = runner.run_experiment(staged.dataset, "itime", 3, staged.config)
    assert repeated["output_dir"] == str(folder)
    tested = runner.test_experiment(folder, device="cpu")
    assert tested["seed"] == 3 and tested["ensemble_size"] == 2
    np.testing.assert_array_equal(np.load(folder / "probabilities.npy"), expected)
