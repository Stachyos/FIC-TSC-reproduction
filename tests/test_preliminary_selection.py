"""Section 3.2 must evaluate each trained condition on TEST exactly once."""

from unittest.mock import patch

import pytest
import torch
from torch import nn

from experiments.preliminary.analysis import revin_effectiveness as experiment


def test_revin_evaluates_only_after_last_epoch():
    events = []

    def train(*args):
        events.append("train")
        return 0.75

    def evaluate(*args):
        events.append("test")
        return 0.5

    with (
        patch.object(experiment, "train_one_epoch", train),
        patch.object(experiment, "evaluate", evaluate),
    ):
        score = experiment.train_model(nn.Linear(2, 2), [], [], 3, 0.001, 0, "cpu")
    assert events == ["train", "train", "train", "test"]
    assert score == 0.5


def test_catalog_selects_the_archive_and_reads_utf8_on_windows(tmp_path, monkeypatch):
    from experiments.preliminary.dataloader import tsfile

    monkeypatch.setattr(tsfile, "REPO", tmp_path)
    for archive, name in [("UCR", "ArrowHead"), ("UEA", "Handwriting")]:
        folder = tmp_path / "data" / archive / name
        folder.mkdir(parents=True)
        for split in ("TRAIN", "TEST"):
            (folder / f"{name}_{split}.ts").write_text(
                f"@problemName {name}\n# caf\u00e9\n@univariate true\n@equalLength true\n"
                "@classLabel true a b\n@data\n1,2:a\n3,4:b\n",
                encoding="utf-8-sig",
            )
        x, _, test, _, meta = tsfile.load_dataset(name)
        assert meta["problemname"] == name
        assert x.shape == test.shape == (2, 1, 2)


@pytest.mark.parametrize("layout", ["", "ArrowHead", "UCR/ArrowHead", "UCR/ArrowHead/extra"])
def test_manual_data_uses_one_layout_for_analysis_and_training(tmp_path, monkeypatch, layout):
    from experiments.preliminary.dataloader import tsfile
    from tsbench import data

    monkeypatch.setattr(tsfile, "REPO", tmp_path)
    folder = tmp_path / "data" / layout
    folder.mkdir(parents=True)
    for split in ("TRAIN", "TEST"):
        (folder / f"ArrowHead_{split}.ts").write_text(
            "@problemName ArrowHead\n@univariate true\n@equalLength true\n"
            "@classLabel true a b\n@data\n1,2:a\n3,4:b\n"
        )
    assert data.download_dataset("ArrowHead", data_dir=tmp_path / "data") == folder
    train = data.load_dataset(
        "ArrowHead", data_dir=tmp_path / "data", download=False, normalization="none"
    )
    assert (tsfile.load_dataset("ArrowHead")[0] == train.X_train).all()


@pytest.mark.parametrize(("name", "length"), [("JapaneseVowels", 29), ("SpokenArabicDigits", 93)])
def test_in_padding_is_independent_of_batch_and_test_lengths(tmp_path, name, length):
    from experiments.preliminary.dataloader.uea import build_loaders

    for split in ("TRAIN", "TEST"):
        values = ",".join(["3"] * (length + 5 if split == "TEST" else 4))
        (tmp_path / f"{name}_{split}.ts").write_text(
            f"@problemName {name}\n@univariate true\n@equalLength false\n"
            f"@classLabel true a b\n@data\n1,2:a\n{values}:b\n"
        )
    train, pair, _, _ = build_loaders(name, tmp_path, batch_size=2)
    _, single, _, _ = build_loaders(name, tmp_path, batch_size=1)
    assert next(iter(train))[0].shape == (2, 1, length)
    together = next(iter(pair))[0]
    assert together.shape == (2, 1, length)
    assert torch.equal(together, torch.cat([x for x, _ in single]))
