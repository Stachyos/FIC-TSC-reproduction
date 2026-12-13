"""Section 3.1 -- Distribution Discrepancy (no PyTorch needed).

Reproduces Fig. 2 of the paper: for each dataset we

  1. plot the histogram of the **first channel** for two selected classes, each
     split into train vs. test (four histograms) to expose the train/test shift;
  2. build a min-max-normalized **dissimilarity matrix** whose element (i, j) is
     the Wasserstein-1 distance between class i of the training set and class j
     of the test set (so the upper-left element is class 1 train vs. class 1
     test, exactly as described in the paper).

It also prints the within-class (cross-set) vs. between-class (within-set)
Wasserstein-1 distances, reproducing the observation that within-class distance
can be as large as (or larger than) between-class distance.

Usage::

    python analysis/distribution_discrepancy.py                 # all 10 datasets
    python analysis/distribution_discrepancy.py --datasets SCP1 FD  # a subset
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
from dataloader.tsfile import load_dataset, first_channel_values  # noqa: E402
from utils.wasserstein import wasserstein1, minmax_normalize  # noqa: E402


def build_dissimilarity(X_train, y_train, X_test, y_test, classes):
    """Return the CxC train-vs-test Wasserstein-1 dissimilarity matrix."""
    C = len(classes)
    M = np.full((C, C), np.nan)
    for i, c_train in enumerate(classes):
        u = first_channel_values(X_train, y_train, c_train)
        for j, c_test in enumerate(classes):
            v = first_channel_values(X_test, y_test, c_test)
            M[i, j] = wasserstein1(u, v)
    return M


def build_within_matrix(X, y, classes):
    """Return the CxC Wasserstein-1 matrix between classes *within* one set."""
    C = len(classes)
    M = np.full((C, C), np.nan)
    dists = {c: first_channel_values(X, y, c) for c in classes}
    for i, c1 in enumerate(classes):
        for j, c2 in enumerate(classes):
            M[i, j] = wasserstein1(dists[c1], dists[c2])
    return M


def select_two_classes(M, classes, override=None):
    """Pick the two classes shown in the histogram panel.

    Default: the two classes whose train-vs-test distribution differs the most
    (largest diagonal of the cross-set dissimilarity matrix ``M``).  For a
    2-class dataset both classes are used.  ``override`` may be a list of class
    labels (1 or 2 entries).
    """
    if override:
        idx = []
        for c in override:
            hit = np.where(classes == c)[0]
            if len(hit) == 0:
                raise SystemExit(f"class '{c}' not in dataset classes {list(classes)}")
            idx.append(int(hit[0]))
        if len(idx) < 2:  # only one class given: pair with the most-shifted other
            diag = np.diag(M).copy()
            diag[idx[0]] = -np.inf
            idx.append(int(np.argmax(diag)))
        return idx[0], idx[1]
    if len(classes) == 2:
        return 0, 1
    order = np.argsort(np.diag(M))[::-1]  # descending within-class cross-set W1
    return int(order[0]), int(order[1])


def analyze(name: str, data_dir: Path, fig_dir: Path, class_override=None) -> dict:
    print(f"\n=== {name} ===")
    X_train, y_train, X_test, y_test, meta = load_dataset(name, data_dir)
    classes = np.unique(np.concatenate([y_train, y_test]))
    print(f"  shapes: train={_shape_str(X_train)} test={_shape_str(X_test)} "
          f"channels={meta['n_channels']} classes={len(classes)}")

    # --- overall train vs test distribution (first channel) ---
    train_all = first_channel_values(X_train, y_train, classes[0])
    for c in classes[1:]:
        train_all = np.concatenate([train_all, first_channel_values(X_train, y_train, c)])
    test_all = first_channel_values(X_test, y_test, classes[0])
    for c in classes[1:]:
        test_all = np.concatenate([test_all, first_channel_values(X_test, y_test, c)])
    overall_w1 = wasserstein1(train_all, test_all)

    # --- cross-set dissimilarity matrix ---
    M = build_dissimilarity(X_train, y_train, X_test, y_test, classes)
    M_norm = minmax_normalize(M)

    # --- within-set matrices (to support the within-vs-between observation) ---
    M_train = build_within_matrix(X_train, y_train, classes)
    M_test = build_within_matrix(X_test, y_test, classes)
    within_class_cross_set = np.nanmean(np.diag(M))          # same class, train vs test
    between_class_within_train = np.nanmean(M_train[~np.eye(len(classes), dtype=bool)])
    between_class_within_test = np.nanmean(M_test[~np.eye(len(classes), dtype=bool)])

    print(f"  W1(train all, test all) = {overall_w1:.4f}")
    print(f"  within-class (train vs test, mean diag) = {within_class_cross_set:.4f}")
    print(f"  between-class (within train, mean off-diag) = {between_class_within_train:.4f}")
    print(f"  between-class (within test,  mean off-diag) = {between_class_within_test:.4f}")

    # --- select the two classes shown in the histogram panel ---
    i1, i2 = select_two_classes(M, classes, class_override)
    c1, c2 = classes[i1], classes[i2]
    train_c1 = first_channel_values(X_train, y_train, c1)
    train_c2 = first_channel_values(X_train, y_train, c2)
    test_c1 = first_channel_values(X_test, y_test, c1)
    test_c2 = first_channel_values(X_test, y_test, c2)
    print(f"  histogram classes: [{c1}] vs [{c2}] "
          f"(train-vs-test W1 = {M[i1, i1]:.4f} / {M[i2, i2]:.4f})")

    # --- figure: histogram (left) + dissimilarity heatmap (right) ---
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))

    ax = axes[0]
    # filled = train, outline (step) = test; blue = class 1, orange = class 2
    ax.hist(train_c1, bins=60, density=True, alpha=0.55, color="#4C72B0",
            label=f"train {c1}")
    ax.hist(train_c2, bins=60, density=True, alpha=0.55, color="#DD8452",
            label=f"train {c2}")
    ax.hist(test_c1, bins=60, density=True, histtype="step", linewidth=2.0,
            color="#4C72B0", label=f"test {c1}")
    ax.hist(test_c2, bins=60, density=True, histtype="step", linewidth=2.0,
            color="#DD8452", label=f"test {c2}")
    ax.set_title(f"{name} -- first channel, classes [{c1}] vs [{c2}]")
    ax.set_xlabel("value")
    ax.set_ylabel("density")
    ax.legend(fontsize=8)

    ax = axes[1]
    im = ax.imshow(M_norm, cmap="viridis", aspect="auto")
    ax.set_title(f"{name} -- W1 dissimilarity (min-max)")
    ax.set_xlabel("test class")
    ax.set_ylabel("train class")
    ticks = np.arange(len(classes))
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels(classes, rotation=45, ha="right", fontsize=7)
    ax.set_yticklabels(classes, fontsize=7)
    fig.colorbar(im, ax=ax, fraction=0.046)

    fig.tight_layout()
    out = fig_dir / f"{name}_distribution_discrepancy.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"  saved figure -> {out}")

    return {
        "dataset": name,
        "n_classes": int(len(classes)),
        "overall_w1": overall_w1,
        "within_class_cross_set": within_class_cross_set,
        "between_class_train": between_class_within_train,
        "between_class_test": between_class_within_test,
    }


def _shape_str(X) -> str:
    if isinstance(X, np.ndarray):
        return str(X.shape)
    return f"list[{len(X)}] of (C, T_i)"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="*", default=None,
                        help="Dataset keys to analyze (default: all ten).")
    parser.add_argument("--classes", nargs="*", default=None,
                        help="One or two class labels for the histogram panel "
                             "(default: auto-pick the two most-shifted classes).")
    parser.add_argument("--data-dir", default=str(DATA_DIR))
    parser.add_argument("--fig-dir", default=str(FIG_DIR))
    args = parser.parse_args()

    class_override = args.classes if args.classes else None
    keys = args.datasets if args.datasets else list(DATASETS)
    rows = []
    for key in keys:
        if key not in DATASETS:
            print(f"[warn] unknown dataset key '{key}' (known: {', '.join(DATASETS)})")
            continue
        rows.append(analyze(DATASETS[key], Path(args.data_dir), Path(args.fig_dir),
                            class_override))

    if rows:
        import pandas as pd
        summary = pd.DataFrame(rows)
        summary_path = Path(args.fig_dir) / "distribution_discrepancy_summary.csv"
        summary.to_csv(summary_path, index=False)
        print(f"\nSummary saved -> {summary_path}")
        print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
