import json

import numpy as np
import pandas as pd
import torch

from tsbench.data import DatasetSplit
from tsbench.metrics import classification_metrics
from tsbench.report import make_report
from tsbench.runner import run_experiment
from tsbench.training import fit_normalizer, subset_indices, validation_indices


def test_validation_preserves_rare_classes_without_touching_test():
    y = np.array([0, 1, 1, 2, 2, 2])
    train, val = validation_indices(y, 0.2, 42)
    assert not set(train) & set(val)
    assert set(train) | set(val) == set(range(6))
    assert set(y[train]) == {0, 1, 2}
    assert 0 in train


def test_short_checks_keep_classes_from_label_sorted_data():
    y = np.repeat(np.arange(3), 20)
    indices = subset_indices(y, 12, 0, minimum_per_class=2)
    assert len(indices) == len(set(indices)) == 12
    assert all((y[indices] == c).sum() >= 2 for c in range(3))


def test_normalizer_and_metrics_are_not_sample_weighted_shortcuts():
    x = np.array([[[1, 3]], [[5, 7]]], np.float32)
    mean, std = fit_normalizer(x)
    assert mean.item() == 4
    assert np.isclose(std.item(), np.sqrt(5))
    metrics = classification_metrics([0, 0, 0, 1], [0, 0, 0, 0], 2)
    assert metrics["accuracy"] == 0.75
    assert metrics["balanced_accuracy"] == 0.5
    assert metrics["confusion_matrix"] == [[3, 0], [1, 0]]


def test_full_training_checkpoint_predictions_and_train_only_scaling(tmp_path):
    torch.set_num_threads(2)
    rng = np.random.default_rng(4)
    y = np.tile(np.arange(2), 10).astype(np.int64)
    X = rng.normal(size=(20, 1, 12)).astype(np.float32)
    ds = DatasetSplit(X, y, X[:4] + 100, y[:4], "Coffee", "UCR", {"classes": ["a", "b"]})
    cfg = dict(
        output_dir=str(tmp_path),
        epochs=2,
        batch_size=4,
        lr=0.001,
        weight_decay=0.0,
        patience=0,
        val_fraction=0.2,
        normalization="train",
        device="cpu",
        profile="smoke",
        ensemble_size=5,
        model_config={"depth": 3, "filters": 4},
    )
    result = run_experiment(ds, "itime", 0, cfg)
    folder = __import__("pathlib").Path(result["output_dir"])
    stats = np.load(folder / "normalizer.npz")
    split = np.load(folder / "split_indices.npz")
    assert np.isclose(stats["mean"].item(), X[split["train"]].mean())
    assert stats["mean"].item() < 2
    from tsbench.models import build_torch_model

    probabilities = []
    seeds = []
    for member in range(5):
        saved = torch.load(folder / f"member_{member}" / "best.pt", weights_only=True)
        assert saved["epoch"] == 2 and saved["selection_metric"] == "final_epoch"
        seeds.append(saved["config"]["seed"])
        model = build_torch_model("itime", 1, 2, 12, {"depth": 3, "filters": 4})
        model.load_state_dict(saved["model"])
        model.eval()
        with torch.no_grad():
            logits = model(torch.from_numpy((ds.X_test - stats["mean"]) / stats["std"]))
        probabilities.append(logits.softmax(-1).numpy())
    assert seeds == [0, 1, 2, 3, 4]
    ensemble_probabilities = np.mean(probabilities, axis=0)
    assert np.allclose(ensemble_probabilities, np.load(folder / "probabilities.npy"))
    pred = pd.read_csv(folder / "test_predictions.csv")
    assert np.array_equal(ensemble_probabilities.argmax(-1), pred.predicted_label.to_numpy())
    assert (folder / "metrics.json").exists()
    assert result["n_fit"] == 16 and result["n_val"] == 4


def test_report_averages_datasets_after_seeds_and_keeps_profiles_separate(tmp_path):
    for dataset, seed, acc in [("Coffee", 0, 1.0), ("Coffee", 1, 0.6), ("Beef", 0, 0.2)]:
        directory = tmp_path / "itime" / dataset / f"seed_{seed}" / "a"
        directory.mkdir(parents=True)
        row = dict(
            model="itime",
            dataset=dataset,
            archive="UCR",
            seed=seed,
            profile="benchmark",
            protocol_id="same",
            **{
                m: acc
                for m in [
                    "accuracy",
                    "balanced_accuracy",
                    "f1_macro",
                    "precision_macro",
                    "recall_macro",
                ]
            },
        )
        (directory / "metrics.json").write_text(json.dumps(row))
    make_report(tmp_path)
    summary = pd.read_csv(tmp_path / "summary_benchmark.csv")
    assert np.isclose(summary.accuracy_mean.iloc[0], 0.5)
    assert summary.n_datasets.iloc[0] == 2
