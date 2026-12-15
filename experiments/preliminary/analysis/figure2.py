"""Reproduce Figure 2 of FIC-TSC (ICML 2025, PMLR 267).

Figure 2 is a 2x2 grid of four exemplary datasets (ArrowHead, FaceDetection,
PEMS-SF, SelfRegulationSCP1). Each panel contains:

  left  : histogram of the **first channel** for two selected classes, split
          into train (filled) vs test (outline) to expose the train/test shift;
  right : min-max normalized Wasserstein-1 dissimilarity matrix whose element
          (i, j) is the W1 distance between class i of the training set and
          class j of the test set, annotated with its value in every cell
          (as in the published figure).

Usage::

    python -m experiments.preliminary.analysis.figure2                 # all four panels
    python -m experiments.preliminary.analysis.figure2 --no-pems-2class  # all seven PEMS-SF classes
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from ..config import DISTRIBUTION_FIG, FIG_DIR
from ..dataloader.tsfile import first_channel_values, load_dataset
from ..utils.wasserstein import minmax_normalize, wasserstein1

# --- visual style ----------------------------------------------------------
# histogram colours for the two selected classes (blue / orange)
HIST_COLORS = ["#4C72B0", "#DD8452"]

# dissimilarity-matrix colourbar: blue (low) -> orange (high), matching the
# histogram palette so both sides of each panel share the same colours.
CMAP = LinearSegmentedColormap.from_list("blue_orange", HIST_COLORS)

# ---------------------------------------------------------------------------
# The four panels.  ``hist`` are the two classes shown in the histogram;
# ``matrix`` is the list of classes shown in the dissimilarity matrix
# (``None`` means *all* classes, which reproduces the 7x7 PEMS-SF panel).
# ---------------------------------------------------------------------------
PANELS = [
    {"name": "ArrowHead", "hist": ["0", "1"], "matrix": ["0", "1"]},
    {"name": "FaceDetection", "hist": ["0", "1"], "matrix": None},
    {"name": "PEMS-SF", "hist": ["1.0", "4.0"], "matrix": None},
    {"name": "SelfRegulationSCP1", "hist": ["negativity", "positivity"], "matrix": None},
]

BINS = 50


def _class_label(cls: str) -> str:
    """Use the same class name in the histogram and distance matrix."""
    # strip a trailing ".0" from float-like labels ("1.0" -> "1")
    if cls.endswith(".0") and cls[:-2].isdigit():
        cls = cls[:-2]
    return f"class {cls}" if cls.replace(".", "").replace("-", "").isdigit() else cls


def build_matrix(X_train, y_train, X_test, y_test, classes):
    """Return the CxC train-vs-test Wasserstein-1 dissimilarity matrix."""
    C = len(classes)
    M = np.zeros((C, C))
    for i, ci in enumerate(classes):
        u = first_channel_values(X_train, y_train, ci)
        for j, cj in enumerate(classes):
            v = first_channel_values(X_test, y_test, cj)
            M[i, j] = wasserstein1(u, v)
    return M


def plot_panel(fig, spec, cfg):
    """Plot a single dataset panel (histogram + annotated matrix)."""
    name = cfg["name"]
    Xtr, ytr, Xte, yte, meta = load_dataset(name)
    all_classes = np.unique(np.concatenate([ytr, yte]))
    classes = [str(c) for c in all_classes]  # normalize to string labels

    # classes shown in the matrix (all, or an explicit subset)
    matrix_classes = classes if cfg["matrix"] is None else cfg["matrix"]
    hist_classes = cfg["hist"]

    inner = spec.subgridspec(1, 2, width_ratios=[1.0, 1.25], wspace=0.40)
    ax_hist = fig.add_subplot(inner[0])
    ax_mat = fig.add_subplot(inner[1])

    # --- histogram (left) --------------------------------------------------
    for k, cls in enumerate(hist_classes):
        color = HIST_COLORS[k % len(HIST_COLORS)]
        lbl = _class_label(cls)
        ax_hist.hist(
            first_channel_values(Xtr, ytr, cls),
            bins=BINS,
            density=True,
            alpha=0.55,
            color=color,
            label=f"Train ({lbl})",
        )
        ax_hist.hist(
            first_channel_values(Xte, yte, cls),
            bins=BINS,
            density=True,
            histtype="step",
            linewidth=2.0,
            color=color,
            label=f"Test ({lbl})",
        )
    ax_hist.set_title(name, loc="left", fontsize=12)
    ax_hist.set_ylabel("Density")
    ax_hist.tick_params(labelsize=8)
    ax_hist.legend(
        fontsize=7,
        loc="lower left",
        bbox_to_anchor=(1.03, 1.01),
        frameon=False,
        ncol=4,
        columnspacing=1,
        handlelength=1.3,
        handletextpad=0.4,
        borderaxespad=0,
    )

    # --- dissimilarity matrix (right) --------------------------------------
    M = build_matrix(Xtr, ytr, Xte, yte, matrix_classes)
    M_norm = minmax_normalize(M)
    C = len(matrix_classes)

    im = ax_mat.imshow(M_norm, cmap=CMAP, aspect="auto", vmin=0.0, vmax=1.0)

    # annotate every cell with its (rounded) value, white text w/ dark outline
    fs = 12 if C <= 3 else (9 if C <= 5 else 7)
    stroke = pe.withStroke(linewidth=2.5, foreground="black")
    for i in range(C):
        for j in range(C):
            ax_mat.text(
                j,
                i,
                f"{M_norm[i, j]:.1f}",
                ha="center",
                va="center",
                color="white",
                fontsize=fs,
                path_effects=[stroke],
            )

    ticks = list(range(C))
    tick_labels = [_class_label(label) for label in matrix_classes]
    ax_mat.set_xticks(ticks)
    ax_mat.set_yticks(ticks)
    ax_mat.set_xticklabels(
        tick_labels, rotation=45 if C > 4 else 0, ha="right" if C > 4 else "center", fontsize=7
    )
    ax_mat.set_yticklabels(tick_labels, fontsize=7)
    ax_mat.set_xlabel("Testing Set", fontsize=8)
    ax_mat.set_ylabel("Training Set", fontsize=8)
    ax_mat.tick_params(length=0, labelsize=7)

    cbar = fig.colorbar(im, ax=ax_mat, fraction=0.046, pad=0.04)
    cbar.set_ticks(np.linspace(0.0, 1.0, 6))
    cbar.ax.tick_params(labelsize=6)

    return dict(dataset=name, n_classes=C, matrix=M_norm.round(1), matrix_classes=matrix_classes)


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", default=DISTRIBUTION_FIG.stem, help="filename without extension"
    )
    parser.add_argument(
        "--pems-2class",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="show only the two selected classes (2x2) in the PEMS-SF dissimilarity matrix",
    )
    parser.add_argument("--fig-dir", default=str(FIG_DIR))
    args = parser.parse_args()

    panels = [dict(p) for p in PANELS]
    if args.pems_2class:
        for p in panels:
            if p["name"] == "PEMS-SF":
                p["matrix"] = p["hist"]

    # Reserve space for the legends without font-dependent tight cropping.
    dpi = 200
    fig = plt.figure(figsize=(2650 / dpi, 1161 / dpi))
    outer = fig.add_gridspec(
        2, 2, left=0.043, right=0.91, bottom=0.072, top=0.947, wspace=0.32, hspace=0.42
    )

    for idx, cfg in enumerate(panels):
        r, c = divmod(idx, 2)
        plot_panel(fig, outer[r, c], cfg)

    out = Path(args.fig_dir) / f"{args.output}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=dpi)
    plt.close(fig)
    print(f"saved -> {out}")


if __name__ == "__main__":
    main()
