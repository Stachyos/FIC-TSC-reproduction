"""Download original UEA/UCR splits and prepare finite [case, channel, time] arrays.

Source format and endpoint follow aeon.datasets.load_classification:
https://www.aeon-toolkit.org/en/stable/examples/datasets/data_loading.html
https://github.com/aeon-toolkit/aeon/blob/main/aeon/datasets/_data_loaders.py

Defaults are explicit engineering choices where the FIC-TSC PDF is underspecified:
interpolate missing values inside each series, use TRAIN maximum length (except
the paper's JV=29/SAD=93), zero right-padding after optional TRAIN-channel z-score.
No TEST values or labels are used to fit shape, imputation or scaling statistics.
"""

from __future__ import annotations

import json
import shutil
import tempfile
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import requests

from .catalog import resolve_dataset
from .storage import record_path, replace_file, save_json

FIXED_LENGTHS = {"JapaneseVowels": 29, "SpokenArabicDigits": 93}


@dataclass
class DatasetSplit:
    X_train: np.ndarray
    y_train: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    name: str
    archive: str
    metadata: dict

    @property
    def n_classes(self) -> int:
        return len(self.metadata["classes"])


def find_splits(data_dir, name, archive, splits=("TRAIN", "TEST")):
    """Find a complete set in one directory, preferring the archive layout."""
    root = Path(data_dir)
    expected = [f"{name}_{split}.ts" for split in splits]
    for folder in (root / archive / name, root / name, root):
        paths = tuple(folder / filename for filename in expected)
        if all(path.is_file() for path in paths):
            return paths
        if not folder.is_dir():
            continue
        # Some manually extracted archives have an extra directory or lowercase suffixes.
        for path in folder.glob("*" if folder == root else "**/*"):
            if path.name.lower() == expected[0].lower() and path.is_file():
                files = {p.name.lower(): p for p in path.parent.iterdir() if p.is_file()}
                if all(filename.lower() in files for filename in expected):
                    return tuple(files[filename.lower()] for filename in expected)
    return None


def _extract_splits(archive_file: Path, target: Path, name: str) -> None:
    """Only write the two requested files, using local filenames."""
    target.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive_file) as bundle, tempfile.TemporaryDirectory(dir=target) as tmp:
        files = [f"{name}_TRAIN.ts", f"{name}_TEST.ts"]
        members = {Path(k.replace("\\", "/")).name.lower(): k for k in bundle.namelist()}
        for filename in files:
            member = members.get(filename.lower())
            if member is None:
                raise ValueError(f"Missing {filename} in {archive_file}")
            with bundle.open(member) as source, (Path(tmp) / filename).open("wb") as dest:
                shutil.copyfileobj(source, dest)
        for filename in files:
            replace_file(Path(tmp) / filename, target / filename)


def download_dataset(name: str, archive: str = "auto", data_dir: str | Path = "data") -> Path:
    """Reuse local splits or a cached ZIP before downloading."""
    name, archive = resolve_dataset(name, archive)
    root = Path(data_dir)
    cached = find_splits(root, name, archive)
    if cached:
        return cached[0].parent

    target = root / archive / name
    cache = root / "archives" / archive
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / f"{name}.zip"
    url = f"https://timeseriesclassification.com/aeon-toolkit/{name}.zip"
    try:
        _extract_splits(path, target, name)
    except (FileNotFoundError, zipfile.BadZipFile, ValueError):
        with tempfile.TemporaryDirectory(dir=cache) as tmp:
            download = Path(tmp) / path.name
            with requests.get(url, stream=True, timeout=(20, 120)) as response:
                response.raise_for_status()
                with download.open("wb") as dest:
                    for block in response.iter_content(1024 * 1024):
                        dest.write(block)
                url = response.url
            _extract_splits(download, target, name)
            replace_file(download, path)

    source = dict(url=url, dataset=name, archive=archive)
    save_json(target / "source.json", source)
    return target


def _split_outside_parentheses(text: str, delimiter: str) -> list[str]:
    """Keep date/time colons and pair commas inside timestamp tuples intact."""
    parts = []
    start = 0
    depth = 0
    for index, char in enumerate(text):
        if char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
            if depth < 0:
                raise ValueError("Unbalanced timestamp parentheses")
        elif char == delimiter and depth == 0:
            parts.append(text[start:index])
            start = index + 1
    if depth:
        raise ValueError("Unbalanced timestamp parentheses")
    parts.append(text[start:])
    return parts


def _number(value: str) -> float:
    value = value.strip()
    return np.nan if value in {"?", "", "NaN", "nan"} else float(value)


def _read_channel(channel: str, timestamps: bool) -> np.ndarray:
    if not channel.strip():
        return np.empty(0, dtype=np.float32)
    if not timestamps:
        return np.asarray([_number(value) for value in channel.split(",")], dtype=np.float32)
    values = []
    for pair in _split_outside_parentheses(channel, ","):
        pair = pair.strip()
        if not (pair.startswith("(") and pair.endswith(")")):
            raise ValueError("Timestamped values must be (timestamp,value) pairs")
        body = pair[1:-1]
        if "(" in body or ")" in body or "," not in body:
            raise ValueError("Malformed timestamped pair")
        timestamp, value = body.rsplit(",", 1)
        if not timestamp.strip():
            raise ValueError("Timestamp must be nonempty")
        values.append(_number(value))
    return np.asarray(values, dtype=np.float32)


def read_ts(path: str | Path) -> tuple[list[list[np.ndarray]], list[str], dict]:
    """Read classification .ts files with numeric or timestamped channel values.

    Timestamp coordinates are deliberately ignored; channel observation order is
    preserved. Datetime colons are not mistaken for channel separators. This
    policy is recorded in returned metadata; channels are not time-resampled.
    """
    cases, labels, meta = [], [], {}
    in_data = False
    with Path(path).open("r", encoding="utf-8-sig") as stream:
        for line_number, raw in enumerate(stream, 1):
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("@"):
                header = line[1:].split(None, 1)
                key = header[0].lower()
                value = header[1].strip() if len(header) > 1 else ""
                meta[key] = value
                if key == "timestamps" and value.lower() not in {"true", "false"}:
                    raise ValueError(f"Invalid @timestamps declaration at {path}:{line_number}")
                if key == "data":
                    in_data = True
                continue
            if not in_data:
                raise ValueError(f"Data before @data at {path}:{line_number}")
            class_setting = meta.get("classlabel", "false").split()
            if not class_setting or class_setting[0].lower() != "true":
                raise ValueError(f"Expected classification labels in {path}")
            try:
                timestamps = meta.get("timestamps", "false").lower() == "true"
                parts = _split_outside_parentheses(line, ":") if timestamps else line.split(":")
                if len(parts) < 2 or not parts[-1].strip():
                    raise ValueError("Missing class label")
                channels = [_read_channel(channel, timestamps) for channel in parts[:-1]]
            except ValueError as exc:
                raise ValueError(f"Invalid time series at {path}:{line_number}: {exc}") from exc
            if cases and len(channels) != len(cases[0]):
                raise ValueError(f"Inconsistent channel count at {path}:{line_number}")
            cases.append(channels)
            labels.append(parts[-1].strip())
    if not cases:
        raise ValueError(f"No cases found in {path}")
    meta["timestamp_policy"] = (
        "ignore coordinates; preserve per-channel observation order; no time resampling"
        if meta.get("timestamps", "false").lower() == "true"
        else "not timestamped"
    )
    return cases, labels, meta


def _interpolate(series: np.ndarray) -> np.ndarray:
    series = np.asarray(series, dtype=np.float32)
    valid = np.isfinite(series)
    if valid.all():
        return series
    if not valid.any():
        return np.zeros_like(series)
    positions = np.arange(len(series))
    return np.interp(positions, positions[valid], series[valid]).astype(np.float32)


def _to_dense(
    cases: list[list[np.ndarray]], length: int, means: np.ndarray, scales: np.ndarray
) -> np.ndarray:
    dense = np.zeros((len(cases), len(cases[0]), length), dtype=np.float32)
    for i, channels in enumerate(cases):
        for c, values in enumerate(channels):
            series = _interpolate(values[:length])
            dense[i, c, : len(series)] = (series - means[c]) / scales[c]
    return dense


def load_dataset(
    name: str,
    archive: str = "auto",
    data_dir: str | Path = "data",
    download: bool = True,
    normalization: str = "train",
) -> DatasetSplit:
    """Load one dataset without changing official partitions or using TEST statistics.

    normalization='train': channel-wise TRAIN mean/std; 'none': no scaling.
    Padding values remain zero after scaling; lengths longer than TRAIN maximum are
    truncated at the right. Paper-specified lengths override this rule for JV/SAD.
    """
    name, archive = resolve_dataset(name, archive)
    root = Path(data_dir)
    paths = find_splits(root, name, archive)
    if paths is None:
        if not download:
            raise FileNotFoundError(f"No local TRAIN/TEST .ts files for {name} in {root}")
        folder = download_dataset(name, archive, root)
        paths = (folder / f"{name}_TRAIN.ts", folder / f"{name}_TEST.ts")
    train_file, test_file = paths
    folder = train_file.parent
    train, train_labels, train_meta = read_ts(train_file)
    test, test_labels, test_meta = read_ts(test_file)
    if len(train[0]) != len(test[0]):
        raise ValueError(f"TRAIN and TEST channel counts differ for {name}")
    classes = sorted(set(train_labels))
    unknown = set(test_labels) - set(classes)
    if unknown:
        raise ValueError(f"TEST labels unseen in TRAIN for {name}: {sorted(unknown)}")
    class_to_int = {label: i for i, label in enumerate(classes)}
    length = FIXED_LENGTHS.get(name, max(len(s) for case in train for s in case))
    if length <= 0:
        raise ValueError(f"All TRAIN series are empty for {name}")
    channels = len(train[0])
    means = np.zeros(channels, dtype=np.float64)
    scales = np.ones(channels, dtype=np.float64)
    if normalization == "train":
        for c in range(channels):
            count, total, total_sq = 0, 0.0, 0.0
            for case in train:
                values = _interpolate(case[c][:length]).astype(np.float64)
                count += len(values)
                total += values.sum()
                total_sq += np.square(values).sum()
            if count:
                means[c] = total / count
                scales[c] = max(np.sqrt(max(total_sq / count - means[c] ** 2, 0.0)), 1e-8)
    elif normalization != "none":
        raise ValueError("normalization must be 'train' or 'none'")
    metadata = {
        "name": name,
        "archive": archive,
        "classes": classes,
        "channels": channels,
        "sequence_length": length,
        "train_size": len(train),
        "test_size": len(test),
        "normalization": normalization,
        "channel_mean": means.tolist(),
        "channel_std": scales.tolist(),
        "missing_values": "within-series linear interpolation; all-missing -> zero",
        "variable_length": "right-pad with zero after normalization; right-truncate to train length",
        "test_series_truncated": sum(any(len(s) > length for s in case) for case in test),
        "train_file": record_path(train_file),
        "test_file": record_path(test_file),
        "train_header": train_meta,
        "test_header": test_meta,
        "timestamp_policy": {
            "train": train_meta["timestamp_policy"],
            "test": test_meta["timestamp_policy"],
        },
    }
    source_path = folder / "source.json"
    if source_path.exists():
        source = json.loads(source_path.read_text(encoding="utf-8"))
        if source.get("url"):
            metadata["source"] = {"url": source["url"]}
    return DatasetSplit(
        X_train=_to_dense(train, length, means, scales),
        y_train=np.array([class_to_int[v] for v in train_labels], dtype=np.int64),
        X_test=_to_dense(test, length, means, scales),
        y_test=np.array([class_to_int[v] for v in test_labels], dtype=np.int64),
        name=name,
        archive=archive,
        metadata=metadata,
    )
