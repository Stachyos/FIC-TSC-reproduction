"""PyTorch Dataset / DataLoader helpers for UEA ``.ts`` data.

Thin wrappers over :mod:`dataloader.tsfile` that turn the parsed arrays into
tensors. Both splits use the same fixed length, independent of batch composition.
"""

from __future__ import annotations

from functools import partial
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from tsbench.data import FIXED_LENGTHS

from .tsfile import load_dataset


def encode_labels(y_train: np.ndarray, y_test: np.ndarray):
    """Map string labels to 0..C-1 consistently across train and test."""
    classes = np.unique(y_train)
    if not np.isin(y_test, classes).all():
        raise ValueError("TEST contains classes absent from TRAIN")
    class_to_idx = {c: i for i, c in enumerate(classes)}
    return class_to_idx, classes


class UeaDataset(Dataset):
    def __init__(self, X, y, class_to_idx):
        self.X = X
        self.y = np.asarray([class_to_idx[c] for c in y], dtype=np.int64)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        x = self.X[i]
        return torch.as_tensor(np.asarray(x, dtype=np.float32)), torch.as_tensor(self.y[i])


def collate_varlen(batch, *, length):
    """Right-pad or truncate all samples to the study length."""
    xs, ys = zip(*batch)
    ys = torch.stack(ys)
    n_channels = xs[0].shape[0]
    padded = torch.zeros(len(xs), n_channels, length)
    for i, x in enumerate(xs):
        padded[i, :, : x.shape[-1]] = x[:, :length]
    return padded, ys


def build_loaders(
    name: str,
    data_dir: str | Path,
    batch_size: int = 64,
    shuffle: bool = True,
    num_workers: int = 0,
):
    """Load a dataset and return (train_loader, test_loader, n_classes, meta)."""
    X_train, y_train, X_test, y_test, meta = load_dataset(name, data_dir)
    class_to_idx, classes = encode_labels(y_train, y_test)

    train_ds = UeaDataset(X_train, y_train, class_to_idx)
    test_ds = UeaDataset(X_test, y_test, class_to_idx)

    collate = None
    if not meta["equallength"]:
        length = FIXED_LENGTHS.get(name) or max(x.shape[-1] for x in X_train)
        collate = partial(collate_varlen, length=length)
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=collate,
        num_workers=num_workers,
        drop_last=False,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate,
        num_workers=num_workers,
        drop_last=False,
    )
    return train_loader, test_loader, len(classes), meta
