"""Atomic replacement with a bounded retry for transient Windows file locks."""
from pathlib import Path
import time


def replace_file(temporary, target):
    temporary = Path(temporary)
    for attempt in range(8):
        try:
            temporary.replace(target)
            return
        except PermissionError:
            if attempt == 7:
                raise
            time.sleep(.01 * 2 ** attempt)
