"""Project paths and file writes."""

import json
import os
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def record_path(path):
    """Store paths relative to the project, with the same separators on every OS."""
    return Path(os.path.relpath(path, REPO)).as_posix()


def saved_data_dir(config):
    return REPO / config.get("data_dir", "data")


def save_json(path, obj):
    """Publish only a fully written JSON file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(obj, stream, ensure_ascii=False, indent=2, default=str, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    replace_file(temporary, path)


def replace_file(temporary, target):
    temporary = Path(temporary)
    for attempt in range(8):
        try:
            temporary.replace(target)
            return
        except PermissionError:
            if attempt == 7:
                raise
            time.sleep(0.01 * 2**attempt)
