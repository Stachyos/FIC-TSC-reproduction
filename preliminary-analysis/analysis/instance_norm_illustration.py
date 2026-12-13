"""Section 3.2 (Fig. 3) -- why Instance Normalization (IN) hurts classification.

Reproduces the *illustration* behind the paper's Fig. 3.  For two classes of a
dataset we plot the first-channel distribution of the original input (left) and
of the input after applying forward-only Instance Normalization (right).  Each
panel splits the two classes into train vs. test, giving **four histograms per
panel** (train class 1 / train class 2 / test class 1 / test class 2), matching
the paper.

IN subtracts each sample's per-channel mean and divides by its per-channel std
(computed over time), which pulls every class toward zero-mean / unit-variance
and thereby shrinks the distance between classes -- in *both* the training and
the test set.  The reduction is quantified with the Wasserstein-1 distance.

Usage::

    python analysis/instance_norm_illustration.py --dataset SCP1
    python analysis/instance_norm_illustration.py --dataset HB --classes 0 1
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import DATASETS, DATA_DIR, FIG_DIR  # noqa: E402
from dataloader.tsfile import load_dataset  # noqa: E402
from utils.wasserstein import wasserstein1  # noqa: E402


def per_sample_first_channel(X, y, label, eps=1e-5, normalize=False):
    """Collect the first channel of every sample of ``label``.

    If ``normalize``, apply forward-only IN to each sample first:
        x_hat_c = (x_c - mean_T(x_c)) / (std_T(x_c) + eps)
    """
    values = []
    items = X if isinstance(X, list) else [X[i] for i in range(len(X))]
    for sample, ylab in zip(items, y):
        if ylab != label:
            continue
        s = np.asarray(sample, dtype=np.float64)
        if normalize:
            mean = s.mean(axis=-1, keepdims=True)
            std = s.std(axis=-1, keepdims=True)
            s = (s - mean) / (std + eps)
        values.append(s[0].ravel())
    if not values:
        return np.empty(0)
    return np.concatenate(values)


def pick_two_classes(X_train, y_train, classes, override=None):
    """Return the two classes to illustrate.

    Default: the two classes with the largest original W1 separation in the
    training set (for a 2-class dataset this is simply both classes).
    """
    if override:
        chosen = []
        for c in override:
            if c not in set(classes):
                raise SystemExit(f"class '{c}' not in dataset classes {list(classes)}")
            chosen.append(c)
        if len(chosen) < 2:
            best = (-1.0, None)
            for c in classes:
                if c == chosen[0]:
                    continue
                d = wasserstein1(per_sample_first_channel(X_train, y_train, chosen[0]),
                                 per_sample_first_channel(X_train, y_train, c))
                if d > best[0]:
                    best = (d, c)
            chosen.append(best[1])
        return chosen[0], chosen[1]

    if len(classes) == 2:
        return classes[0], classes[1]
    best = (-1.0, None, None)
    for i in range(len(classes)):
        for j in range(i + 1, len(classes)):
            u = per_sample_first_channel(X_train, y_train, classes[i])
            v = per_sample_first_channel(X_train, y_train, classes[j])
            d = wasserstein1(u, v)
            if d > best[0]:
                best = (d, classes[i], classes[j])
    return best[1], best[2]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="SCP1",
                        help="Dataset key (default SCP1, a 2-class dataset).")
    parser.add_argument("--classes", nargs="*", default=None,
                        help="One or two class labels (default: auto-pick).")
    parser.add_argument("--data-dir", default=str(DATA_DIR))
    parser.add_argument("--fig-dir", default=str(FIG_DIR))
    parser.add_argument("--eps", type=float, default=1e-5,
                        help="IN epsilon (default 1e-5).")
    args = parser.parse_args()

    if args.dataset not in DATASETS:
        raise SystemExit(f"unknown dataset key '{args.dataset}' "
                         f"(known: {', '.join(DATASETS)})")
    name = DATASETS[args.dataset]

    X_train, y_train, X_test, y_test, _ = load_dataset(name, Path(args.data_dir))
    classes = np.unique(np.concatenate([y_train, y_test]))
    override = args.classes if args.classes else None
    c1, c2 = pick_two_classes(X_train, y_train, classes, override)

    # first-channel distributions, per class and per set (raw + after IN)
    tr_c1 = per_sample_first_channel(X_train, y_train, c1)
    tr_c2 = per_sample_first_channel(X_train, y_train, c2)
    te_c1 = per_sample_first_channel(X_test, y_test, c1)
    te_c2 = per_sample_first_channel(X_test, y_test, c2)
    tr_c1_in = per_sample_first_channel(X_train, y_train, c1, eps=args.eps, normalize=True)
    tr_c2_in = per_sample_first_channel(X_train, y_train, c2, eps=args.eps, normalize=True)
    te_c1_in = per_sample_first_channel(X_test, y_test, c1, eps=args.eps, normalize=True)
    te_c2_in = per_sample_first_channel(X_test, y_test, c2, eps=args.eps, normalize=True)

    # between-class separation, within the same set (the paper's key claim)
    w1_train_raw = wasserstein1(tr_c1, tr_c2)
    w1_train_in = wasserstein1(tr_c1_in, tr_c2_in)
    w1_test_raw = wasserstein1(te_c1, te_c2)
    w1_test_in = wasserstein1(te_c1_in, te_c2_in)

    print(f"{name}: classes [{c1}] vs [{c2}]")
    print(f"  train between-class W1: BEFORE IN = {w1_train_raw:.4f}  "
          f"AFTER IN = {w1_train_in:.4f}  (change {w1_train_in - w1_train_raw:+.4f})")
    print(f"  test  between-class W1: BEFORE IN = {w1_test_raw:.4f}  "
          f"AFTER IN = {w1_test_in:.4f}  (change {w1_test_in - w1_test_raw:+.4f})")

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.4))

    # filled = train, outline (step) = test; blue = class 1, orange = class 2
    common = dict(bins=60, density=True)
    ax = axes[0]
    ax.hist(tr_c1, color="#4C72B0", alpha=0.55, label=f"train {c1}", **common)
    ax.hist(tr_c2, color="#DD8452", alpha=0.55, label=f"train {c2}", **common)
    ax.hist(te_c1, color="#4C72B0", histtype="step", linewidth=2.0, label=f"test {c1}", **common)
    ax.hist(te_c2, color="#DD8452", histtype="step", linewidth=2.0, label=f"test {c2}", **common)
    ax.set_title(f"{name} -- original input\n"
                 f"train W1={w1_train_raw:.4f}  test W1={w1_test_raw:.4f}")
    ax.set_xlabel("first-channel value")
    ax.set_ylabel("density")

    ax = axes[1]
    ax.hist(tr_c1_in, color="#4C72B0", alpha=0.55, label=f"train {c1}", **common)
    ax.hist(tr_c2_in, color="#DD8452", alpha=0.55, label=f"train {c2}", **common)
    ax.hist(te_c1_in, color="#4C72B0", histtype="step", linewidth=2.0, label=f"test {c1}", **common)
    ax.hist(te_c2_in, color="#DD8452", histtype="step", linewidth=2.0, label=f"test {c2}", **common)
    ax.set_title(f"{name} -- after IN\n"
                 f"train W1={w1_train_in:.4f}  test W1={w1_test_in:.4f}")
    ax.set_xlabel("first-channel value (normalized)")
    ax.set_ylabel("density")

    # shared legend (both panels use the same four series)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, fontsize=8,
               bbox_to_anchor=(0.5, 1.02))

    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig_dir = Path(args.fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)
    out = fig_dir / f"{name}_instance_norm_illustration.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved figure -> {out}")


if __name__ == "__main__":
    main()
