"""Section 3.2 must evaluate each trained condition on TEST exactly once."""
import subprocess
import sys
from pathlib import Path


def test_revin_evaluates_only_after_last_epoch():
    # The standalone section has its own top-level models, utils and config modules.
    script = """
from unittest.mock import patch
from torch import nn
from analysis import revin_effectiveness as experiment

events = []
def train(*args):
    events.append('train')
    return 0.75

def evaluate(*args):
    events.append('test')
    return 0.5

with patch.object(experiment, 'train_one_epoch', train), patch.object(experiment, 'evaluate', evaluate):
    score = experiment.train_model(nn.Linear(2, 2), [], [], 3, .001, 0, 'cpu')
assert events == ['train', 'train', 'train', 'test']
assert score == .5
"""
    root = Path(__file__).resolve().parents[1]
    subprocess.run([sys.executable, '-c', script], cwd=root / 'preliminary-analysis', check=True)
