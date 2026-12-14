"""Validate the reference environment without importing third-party packages."""

import platform
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check_lock():
    expected = (ROOT / ".python-version").read_text(encoding="utf-8").strip()
    issues = []
    if platform.python_implementation() != "CPython":
        issues.append("The reference wheels require CPython")
    if platform.python_version() != expected:
        issues.append(f"Python: expected {expected}, found {platform.python_version()}")
    if platform.system() != "Windows" or platform.machine().lower() not in {"amd64", "x86_64"}:
        issues.append("The reference wheels require Windows x86-64")
    packages = 0
    for line in (ROOT / "requirements-cu130.lock").read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith(("#", "--")):
            continue
        name, pinned = line.split()[0].split("==")
        packages += 1
        try:
            actual = version(name)
        except PackageNotFoundError:
            actual = "missing"
        if actual != pinned:
            issues.append(f"{name}: expected {pinned}, found {actual}")
    if issues:
        print("\n".join(issues))
        return 1
    print(f"Python {expected} and all {packages} package versions match the Windows CUDA lock.")
    return 0
