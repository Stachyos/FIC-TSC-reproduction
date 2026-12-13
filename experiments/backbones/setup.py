"""Prepare the two pinned Time-Series-Library checkouts for backbone training."""

import subprocess

from .run_pair import UPSTREAMS, ensure_upstream

UPSTREAM_URL = "https://github.com/thuml/Time-Series-Library.git"


def prepare(model):
    path, revision, patch = UPSTREAMS[model]
    git = ["git", "-C", str(path)]
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "--no-checkout", UPSTREAM_URL, str(path)], check=True)
        subprocess.run([*git, "checkout", "--detach", revision], check=True)
    if not (path / ".git").exists():
        raise ValueError(f"Expected a Git checkout at {path}")
    head = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
    if head != revision:
        raise ValueError(f"Expected {revision} at {path}. Existing checkout left untouched.")
    # Only patch clean trees. A working installation already has local changes.
    if subprocess.run([*git, "diff", "--quiet", "HEAD"]).returncode == 0:
        subprocess.run([*git, "apply", "--check", str(patch)], check=True)
        subprocess.run([*git, "apply", str(patch)], check=True)
    ensure_upstream(model)
    print(f"{model} ready at {revision[:12]}")


if __name__ == "__main__":
    for name in UPSTREAMS:
        prepare(name)
