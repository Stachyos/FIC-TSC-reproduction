"""Evaluate a saved pair in an isolated process using the selected TSLib checkout."""

import sys
from argparse import Namespace
from pathlib import Path

import torch

from ..layout import CHECKPOINT
from .run_pair import SETTINGS, UPSTREAMS


def main(model, dataset, data, source, *groups):
    # The pinned checkouts use the same top-level module names.
    sys.path.insert(0, str(UPSTREAMS[model][0]))
    from exp.exp_classification import Exp_Classification

    # Match the pinned classification defaults. The loader derives sequence
    # length, channel count and class count from TRAIN.
    args = Namespace(
        task_name="classification",
        model=model,
        model_id=dataset,
        data="UEA",
        root_path=data,
        batch_size=16,
        num_workers=0,
        augmentation_ratio=0,
        use_gpu=torch.cuda.is_available(),
        gpu_type="cuda",
        gpu=0,
        use_multi_gpu=False,
        embed="timeF",
        freq="h",
        label_len=48,
        num_kernels=6,
        n_heads=8,
        factor=1,
        dropout=0.1,
        activation="gelu",
        **SETTINGS[model, dataset],
    )
    experiment = Exp_Classification(args)
    for group in groups:
        weights = torch.load(
            Path(source) / group / CHECKPOINT, map_location="cpu", weights_only=True
        )
        experiment.model.load_state_dict(weights)
        experiment.test(group)


if __name__ == "__main__":
    main(*sys.argv[1:])
