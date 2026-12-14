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
import tempfile
import zipfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

import numpy as np

from .catalog import resolve_dataset
from .downloads import DownloadError, download_archive
from .storage import replace_file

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
    """Validate archive paths, then copy only requested .ts splits to fixed filenames."""
    target.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive_file) as bundle:
        members = {}
        for info in bundle.infolist():
            portable = info.filename.replace("\\", "/")
            path = PurePosixPath(portable)
            if path.is_absolute() or ".." in path.parts or ":" in portable:
                raise ValueError(f"Unsafe path in dataset archive: {info.filename!r}")
            if not info.is_dir():
                members[path.name.lower()] = info
        expected = {split: f"{name}_{split}.ts" for split in ("TRAIN", "TEST")}
        missing = [file for file in expected.values() if file.lower() not in members]
        if missing:
            raise ValueError(f"Dataset ZIP has no required .ts files: {missing}")
        for file in expected.values():
            destination = target / file
            # Copy incrementally; dataset archives may be substantially larger than RAM.
            with (
                bundle.open(members[file.lower()]) as source,
                tempfile.NamedTemporaryFile(dir=target, suffix=".part", delete=False) as output,
            ):
                temporary = Path(output.name)
                try:
                    for block in iter(lambda: source.read(1024 * 1024), b""):
                        output.write(block)
                except BaseException:
                    output.close()
                    temporary.unlink(missing_ok=True)
                    raise
            replace_file(temporary, destination)


def download_dataset(name: str, archive: str = "auto", data_dir: str | Path = "data") -> Path:
    """Cache original TRAIN/TEST .ts files from the public archive; return dataset folder."""
    name, archive = resolve_dataset(name, archive)
    root = Path(data_dir)
    target = root / archive / name
    cached = find_splits(root, name, archive)
    if cached:
        return cached[0].parent
    cache = root / "archives" / archive
    cache.mkdir(parents=True, exist_ok=True)
    zip_path = cache / f"{name}.zip"
    primary = f"https://timeseriesclassification.com/aeon-toolkit/{name}.zip"
    try:
        downloaded = download_archive(
            primary,
            zip_path,
            expected_filenames=[f"{name}_TRAIN.ts", f"{name}_TEST.ts"],
        )
    except DownloadError as exc:
        raise RuntimeError(
            f"Could not download {name}. You can retry to resume or place "
            f"{name}_TRAIN.ts and {name}_TEST.ts in {target} for offline use. {exc}"
        ) from exc
    _extract_splits(zip_path, target, name)
    (target / "source.json").write_text(
        json.dumps(
            {
                "url": downloaded.get("final_url", primary),
                "dataset": name,
                "archive": archive,
                "zip_bytes": downloaded["total_bytes"],
                "etag": downloaded.get("etag"),
                "last_modified": downloaded.get("last_modified"),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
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
        "train_file": str(train_file.resolve()),
        "test_file": str(test_file.resolve()),
        "train_header": train_meta,
        "test_header": test_meta,
        "timestamp_policy": {
            "train": train_meta["timestamp_policy"],
            "test": test_meta["timestamp_policy"],
        },
    }
    source_path = folder / "source.json"
    if source_path.exists():
        metadata["source"] = json.loads(source_path.read_text(encoding="utf-8"))
    return DatasetSplit(
        X_train=_to_dense(train, length, means, scales),
        y_train=np.array([class_to_int[v] for v in train_labels], dtype=np.int64),
        X_test=_to_dense(test, length, means, scales),
        y_test=np.array([class_to_int[v] for v in test_labels], dtype=np.int64),
        name=name,
        archive=archive,
        metadata=metadata,
    )
