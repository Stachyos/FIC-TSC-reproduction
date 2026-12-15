"""Redraw manuscript Figures 2, 4 and 5 from the saved study, without training."""

import csv
from statistics import fmean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ..layout import DATASETS, RESULTS, read_json
from ..preliminary.config import REVIN_CSV

OUTPUT = RESULTS / "paper"
INK = "#142e42"
BLUE = "#225882"
ORANGE = "#b84d0d"


def normalization_changes():
    changes = []
    with REVIN_CSV.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["dataset"] == "Avg.":
                break
            change = 100 * (float(row["in"]) - float(row["baseline"]))
            changes.append((row["dataset"], change))
    changes.sort(key=lambda pair: pair[1], reverse=True)
    return changes


def plot_normalization():
    changes = normalization_changes()
    average = fmean(value for _, value in changes)
    fig, ax = plt.subplots(figsize=(3.28125, 2.33333))
    fig.subplots_adjust(left=0.332, right=0.851, top=0.99, bottom=0.17)
    ax.set_xlim(min(-32, changes[-1][1] - 2), max(42, changes[0][1] + 2))
    ax.set_ylim(len(changes) + 1.1, -0.6)
    ax.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(10))
    ax.set_yticks([])
    ax.set_xlabel("Accuracy change (percentage points)")
    ax.tick_params(length=0, pad=2)
    ax.spines[:].set_visible(False)
    ax.grid(axis="x", color="#dce4e9", linewidth=0.45)
    ax.axvline(0, color="#536a7a", linewidth=0.7)
    ax.axhline(len(changes) - 0.3, color="#adbec8", linewidth=0.55)
    for index, (name, value) in enumerate(changes + [("Mean", average)]):
        summary = name == "Mean"
        y = index + 0.4 if summary else index
        color = "#087466" if value > 0 else "#3c6181"
        if summary:
            color = INK
        weight = "bold" if summary else "normal"
        ax.plot([0, value], [y, y], color=color, lw=1.3, solid_capstyle="butt")
        ax.plot(value, y, marker="D" if summary else "o", ms=4, color=color, markeredgewidth=0)
        label = f"{value:+.2f}" if value else "0.00"
        for x, text in [(-0.04, name), (1.26, label.replace("-", "−"))]:
            ax.text(
                x,
                y,
                text,
                ha="right",
                va="center",
                weight=weight,
                transform=ax.get_yaxis_transform(),
            )
    fig.savefig(OUTPUT / "instance-normalization.pdf", metadata={"CreationDate": None})
    plt.close(fig)


def plot_sharpness():
    datasets = read_json(RESULTS / "sharpness/sharpness.json")["datasets"]
    fig, ax = plt.subplots(figsize=(3.25, 1.95))
    fig.subplots_adjust(left=0.145, right=0.985, bottom=0.12, top=0.865)
    for i, task in enumerate(DATASETS):
        group = datasets[task]
        baseline = {}
        for member in group["baseline"]["members"]:
            baseline[member["member"]] = member["sharpness_proxy"]
        for member in group["fic"]["members"]:
            seed = member["member"]
            # Offset each seed slightly so overlapping pairs remain visible.
            center = i + (seed - 2) * 0.046
            x = [center - 0.205, center + 0.205]
            y = [baseline[seed], member["sharpness_proxy"]]
            ax.plot(x, y, color="#899da9", lw=0.65)
            ax.scatter(x[0], y[0], s=10, color=BLUE, edgecolor="white", lw=0.4, zorder=3)
            ax.scatter(
                x[1], y[1], s=10, marker="D", color=ORANGE, edgecolor="white", lw=0.4, zorder=3
            )
    ax.set_yscale("log")
    ax.set_yticks([10.0**k for k in range(-12, 4, 3)])
    ax.set_ylim(1e-12, 1e3)
    ax.set_xlim(-0.5, len(DATASETS) - 0.5)
    ax.set_xticks(range(len(DATASETS)), list(DATASETS))
    ax.set_ylabel(r"Gradient proxy $Q$", labelpad=2)
    ax.tick_params(length=0)
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#d8e1e5", lw=0.45)
    for i in range(1, len(DATASETS)):
        ax.axvline(i - 0.5, color="#d8e1e5", lw=0.45)
    ax.scatter([], [], color=BLUE, marker="o", s=16, label="Baseline")
    ax.scatter([], [], color=ORANGE, marker="D", s=16, label="FIC (ε = 2)")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1), ncol=2, frameon=False, handletextpad=0.3)
    fig.savefig(OUTPUT / "sharpness.png", dpi=512)
    plt.close(fig)


def plot_handwriting():
    report = read_json(RESULTS / "landscape/landscape.json")
    coordinates = np.asarray(report["coordinates"])
    x, y = np.meshgrid(coordinates, coordinates)
    fig, axes = plt.subplots(1, 2, figsize=(3.26389, 1.90278), sharey=True)
    fig.subplots_adjust(
        left=30 / 235, right=234 / 235, bottom=24 / 137, top=120 / 137, wspace=12 / 96
    )
    axes[0].set_ylabel("Direction 2")
    panels = [("a", "baseline", BLUE, "Baseline"), ("b", "fic", ORANGE, "FIC (ε = 2)")]
    for ax, (letter, name, color, title) in zip(axes, panels):
        model = report[name]
        delta = np.asarray(model["mean_cross_entropy"]) - model["center_loss"]
        keep = delta <= 0.01
        ax.set_title(letter, loc="left", weight="bold", fontsize=9)
        ax.set_title(title, weight="bold", fontsize=8.5)
        ax.set_box_aspect(1)
        ax.set(xlim=(-0.53, 0.53), ylim=(-0.53, 0.53), xlabel="Direction 1")
        ticks = [-0.4, -0.2, 0, 0.2, 0.4]
        labels = ["−0.4", "−0.2", "0", "0.2", "0.4"]
        ax.set_xticks(ticks, labels)
        ax.set_yticks(ticks, labels)
        ax.tick_params(pad=1.6, length=2, width=0.65)
        ax.scatter(x[~keep], y[~keep], s=1.9, c="#cbd6df", linewidths=0)
        ax.contour(x, y, delta, levels=[0.01], colors=[color], linewidths=0.64)
        ax.scatter(x[keep], y[keep], s=3.6, c=color, linewidths=0, zorder=3)
        ax.scatter(0, 0, s=17, facecolor="white", edgecolor=INK, linewidth=1, zorder=4)
        print(name, "points within 0.01:", int(keep.sum()))
    fig.savefig(OUTPUT / "handwriting.png", dpi=600)
    plt.close(fig)


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    plt.rcdefaults()
    plt.rcParams.update(
        {
            "font.sans-serif": ["Arial", "DejaVu Sans"],
            "font.size": 7,
            "pdf.fonttype": 42,
            "text.color": INK,
            "axes.labelcolor": INK,
            "axes.edgecolor": "#557083",
            "axes.linewidth": 0.6,
            "axes.labelpad": 2.5,
            "xtick.color": INK,
            "ytick.color": INK,
        }
    )
    plot_normalization()
    plot_sharpness()
    plot_handwriting()
    print(f"Saved manuscript figures to {OUTPUT}")


if __name__ == "__main__":
    main()
