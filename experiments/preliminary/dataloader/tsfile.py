"""Pure-NumPy parser for the UEA/UCR ``.ts`` (tsfile) format.

This module has **no** PyTorch dependency so that the distribution-analysis
script (Section 3.1) can run without installing torch.

File format (see https://github.com/aeon-toolkit/aeon, the authoritative
loader for this archive). A typical file looks like::

    # optional comment lines (start with '#')
    @problemName BasicMotions
    @timeStamps false
    @missing false
    @univariate false
    @dimensions 6
    @equalLength true
    @seriesLength 100
    @classLabel true Standing Running Walking Badminton
    @data
    0.079,0.079,...:...:...:...:...:...:Standing
    ...

Key facts about the data lines (verified against real UEA files):

* every data line is split on ``:``;
* the class label is the **last** token;
* the remaining tokens are the channels, each a comma-separated list of
  float values (one token per channel / dimension).

Equal-length datasets stack into a single ``(N, C, T)`` array; unequal-length
datasets (e.g. JapaneseVowels, SpokenArabicDigits) are returned as a Python
list of ``(C, T_i)`` arrays.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Tuple, Union

import numpy as np

from tsbench.catalog import resolve_dataset
from tsbench.data import find_splits

from ...layout import REPO

Array = np.ndarray


def _parse_header(f) -> dict:
    """Read the ``@key value`` header, stopping at the ``@data`` line."""
    meta = {
        "problemname": "none",
        "timestamps": False,
        "missing": False,
        "univariate": True,
        "equallength": True,
        "classlabel": True,
        "class_values": [],
        "dimensions": None,
        "serieslength": None,
    }
    for raw in f:
        line = raw.strip()
        if not line:
            continue
        if line.startswith("#"):
            continue
        if not line.startswith("@"):
            continue
        tokens = line.split()
        key = tokens[0][1:].lower()  # header keys are camelCase in the wild
        if key == "data":
            return meta
        if key == "problemname":
            meta["problemname"] = tokens[1]
        elif key in ("timestamps", "missing", "univariate", "equallength"):
            meta[key] = tokens[1].lower() == "true"
        elif key == "dimensions":
            meta["dimensions"] = int(tokens[1])
        elif key == "serieslength":
            meta["serieslength"] = int(tokens[1])
        elif key in ("classlabel", "targetlabel"):
            meta["classlabel"] = tokens[1].lower() == "true"
            if len(tokens) > 2:
                meta["class_values"] = tokens[2:]
    return meta


def _parse_data(f, meta: dict) -> Tuple[List[Array], List[str], int]:
    X: List[Array] = []
    y: List[str] = []
    n_channels = None
    for raw in f:
        line = raw.strip()
        if not line or line.startswith("#") or line.startswith("@"):
            continue
        # tsfile encodes missing values as '?' (sometimes 'nan'); treat as NaN.
        line = line.replace("?", "nan")
        parts = line.split(":")
        label = parts[-1].strip()  # class label is the LAST token
        channel_strings = parts[:-1]  # the rest are the channels
        if n_channels is None:
            n_channels = len(channel_strings)
        sample = np.asarray(
            [[float(v) for v in ch.strip().split(",")] for ch in channel_strings],
            dtype=np.float32,
        )
        X.append(sample)
        y.append(label)
    return X, y, n_channels


def load_ts_file(path: Union[str, Path]) -> Tuple[Union[Array, List[Array]], Array, dict]:
    """Load a single ``.ts`` file.

    Returns
    -------
    X : np.ndarray of shape (N, C, T) if equal-length, else list of (C, T_i) arrays
    y : np.ndarray of string class labels (shape (N,))
    meta : dict with header metadata plus ``n_channels``
    """
    with Path(path).open(encoding="utf-8-sig") as f:
        meta = _parse_header(f)
        X, y, n_channels = _parse_data(f, meta)

    meta["n_channels"] = (
        n_channels
        if n_channels is not None
        else (1 if meta["univariate"] else (meta["dimensions"] or 1))
    )
    if meta["equallength"]:
        X = np.asarray(X, dtype=np.float32)  # (N, C, T)
    return X, np.asarray(y), meta


def load_dataset(name: str, data_dir: str | Path | None = None):
    """Resolve the archive from the catalog unless a dataset directory was supplied."""
    name, archive = resolve_dataset(name)
    folder = REPO / "data" if data_dir is None else Path(data_dir)
    paths = find_splits(folder, name, archive)
    if not paths:
        raise FileNotFoundError(
            f"Dataset '{name}' not found under {folder}. "
            f"From the repository root run `python main.py download --datasets {name}`."
        )
    train_file, test_file = paths
    X_train, y_train, meta = load_ts_file(train_file)
    X_test, y_test, _ = load_ts_file(test_file)
    return X_train, y_train, X_test, y_test, meta


def first_channel_values(X, y: Array, class_label: str) -> Array:
    """Concatenate the first channel of every sample of ``class_label``.

    Works for both equal-length (``X`` is an ndarray) and unequal-length
    (``X`` is a list of arrays) datasets.
    """
    collected = []
    if isinstance(X, np.ndarray):
        for i in np.where(y == class_label)[0]:
            collected.append(np.asarray(X[i, 0], dtype=np.float64).ravel())
    else:
        for sample, label in zip(X, y):
            if label == class_label:
                collected.append(np.asarray(sample[0], dtype=np.float64).ravel())
    if not collected:
        return np.empty(0, dtype=np.float64)
    return np.concatenate(collected)
