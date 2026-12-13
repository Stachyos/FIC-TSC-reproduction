"""Paper hyperparameters resolve without training, network calls or CUDA probes."""

import json
from pathlib import Path

import pytest

from tsbench.catalog import FIC_UNI8, get_datasets, resolve_dataset
from tsbench.cli import parse_args
from tsbench.protocols import resolve_training_options


def test_paper_batch_policy_is_per_archive_and_survives_reresolution():
    options = resolve_training_options("FIC-TSC", None, {})
    assert options["batch_size"] is None
    assert options["batch_size_policy"] == "fic_uni_by_archive"
    assert options["optimizer"] == "adamw" and options["lr"] == 0.005
    assert options["weight_decay"] == 0.0001 and options["fic_epsilon"] == 2.0
    assert options["scheduler"] == "none" and options["val_fraction"] == 0.0
    assert options["fic_enabled"] is True
    uea = resolve_training_options("fic_tsc", "UEA", options)
    ucr = resolve_training_options("fic_tsc", "UCR", options)
    assert uea["batch_size"] == uea["requested_batch_size"] == 64
    assert ucr["batch_size"] == ucr["requested_batch_size"] == 16
    assert resolve_training_options("fic_tsc", "UEA", uea) == uea
    assert resolve_training_options("fic_tsc", "UCR", ucr) == ucr
    assert resolve_training_options("fic_tsc", "UCR", uea) == ucr
    assert options["batch_size"] is None


def test_explicit_overrides_are_not_replaced_by_paper_defaults():
    custom = dict(
        batch_size=32,
        optimizer="adam",
        lr=0.003,
        weight_decay=0.02,
        scheduler="plateau",
        val_fraction=0.2,
        fic_epsilon=4.0,
    )
    for archive in ("UEA", "UCR"):
        resolved = resolve_training_options("fic_tsc", archive, custom)
        assert all(resolved[key] == value for key, value in custom.items())
        assert resolved["batch_size_policy"] == "fixed"
        assert resolved["requested_batch_size"] == 32


def test_baseline_defaults_and_fic_ablation_are_explicit():
    baseline = resolve_training_options("itime", None, {})
    assert baseline["batch_size"] == 64 and baseline["batch_size_policy"] == "fixed"
    assert baseline["optimizer"] == "adam" and baseline["lr"] == 0.001
    assert baseline["weight_decay"] == 0.0 and baseline["scheduler"] == "plateau"
    assert baseline["val_fraction"] == 0.0 and baseline["fic_enabled"] is False
    assert baseline["fic_epsilon"] is None
    disabled = resolve_training_options(
        "fic_tsc", "UEA", {"fic_enabled": False, "fic_epsilon": 2.0}
    )
    assert disabled["fic_epsilon"] is None
    assert resolve_training_options("fic_tsc", "UEA", disabled)["fic_epsilon"] is None


def test_eight_datasets_match_requested_selection_and_default_cli_and_json():
    expected = (
        "UWaveGestureLibrary",
        "Heartbeat",
        "FaceAll",
        "MiddlePhalanxOutlineAgeGroup",
        "MiddlePhalanxTW",
        "DistalPhalanxOutlineAgeGroup",
        "DistalPhalanxTW",
        "ProximalPhalanxTW",
    )
    assert FIC_UNI8 == expected
    assert get_datasets("fic_uni8") == get_datasets("selected8") == list(expected)
    assert sum(resolve_dataset(name)[1] == "UEA" for name in expected) == 2
    assert sum(resolve_dataset(name)[1] == "UCR" for name in expected) == 6
    config = Path(__file__).resolve().parents[1] / "configs" / "study.json"
    assert set(expected).issubset(json.loads(config.read_text(encoding="utf-8"))["datasets"])
    default = vars(parse_args(["train"]))
    frozen = vars(parse_args(["train", "--config", str(config)]))
    for key in (
        "models",
        "seeds",
        "epochs",
        "ensemble_size",
        "batch_size",
        "optimizer",
        "lr",
        "weight_decay",
        "scheduler",
        "fic_enabled",
        "fic_epsilon",
        "val_fraction",
        "output_dir",
        "checkpoint_every",
        "log_every",
    ):
        assert default[key] == frozen[key], key
    assert len(set(frozen["datasets"])) == 24


def test_cli_model_selection_sets_defaults_before_explicit_overrides():
    baseline = parse_args(["train", "--model", "itime"])
    assert baseline.models == ["itime"] and baseline.model == "itime"
    assert baseline.optimizer == "adam" and baseline.batch_size == 64
    assert baseline.fic_epsilon is None and baseline.val_fraction == 0.0
    args = parse_args(
        [
            "train",
            "--lr",
            ".02",
            "--batch-size",
            "8",
            "--fic-epsilon",
            "10",
            "--optimizer",
            "adam",
            "--scheduler",
            "plateau",
            "--val-fraction",
            ".1",
        ]
    )
    assert args.lr == 0.02 and args.batch_size == 8 and args.fic_epsilon == 10.0
    assert args.optimizer == "adam" and args.scheduler == "plateau" and args.val_fraction == 0.1
    assert parse_args(["train", "--no-fic"]).fic_epsilon is None
    with pytest.raises(ValueError, match="exactly one model"):
        parse_args(["train", "--models", "itime", "fic_tsc"])


def test_invalid_archive_or_constraint_is_rejected():
    with pytest.raises(ValueError, match="archive"):
        resolve_training_options("fic_tsc", "other", {})
    with pytest.raises(ValueError, match="positive"):
        resolve_training_options("fic_tsc", "UEA", {"fic_epsilon": 0})
