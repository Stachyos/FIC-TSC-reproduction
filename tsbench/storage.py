"""Atomic replacement with a bounded retry for transient Windows file locks."""

import time
from pathlib import Path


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
