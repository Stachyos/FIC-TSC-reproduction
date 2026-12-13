"""Section 3.2 must evaluate each trained condition on TEST exactly once."""

from unittest.mock import patch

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
