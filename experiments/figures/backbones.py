"""Plot fixed-seed accuracy for both backbone comparisons."""

from statistics import fmean

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter

from ..layout import DATASETS, MODELS, RESULTS
from ..reports import pair_row


def plot(model):
    output = RESULTS / "backbones" / model.lower()
    selected = {code: pair_row(dataset, model) for code, dataset in DATASETS.items()}
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "svg.fonttype": "none"})
    ink, edge, grid = "#20282C", "#344044", "#E0E5E7"
    fig, ax = plt.subplots(figsize=(10.8, 5.45), facecolor="white")
    fig.subplots_adjust(left=0.093, right=0.993, bottom=0.072, top=0.93)

    dataset_labels = [*selected, "Avg."]
    centers = list(range(len(dataset_labels)))
    width = 0.36
    for key, label, direction, color in (
        ("baseline", model, -1, "#EBC9A1"),
        ("fic", "+FIC", 1, "#BE674E"),
    ):
        positions = [x + direction * width / 2 for x in centers]
        values = [row[key] for row in selected.values()]
        values.append(fmean(values))
        ax.bar(
            positions,
            values,
            width,
            label=label,
            color=color,
            edgecolor=edge,
            linewidth=0.65,
            zorder=3,
        )
        for x, score in zip(positions, values):
            ax.annotate(
                f"{score:.2%}",
                (x, score),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=10,
                color=ink,
                bbox=dict(facecolor="white", edgecolor="none", pad=1),
            )

    title = f"{model} accuracy (seed 0, final epoch)"
    ax.set_title(title, fontsize=12)
    ax.set_ylabel("Accuracy", color=ink, labelpad=9, fontsize=13)
    ax.set_xticks(centers, dataset_labels, fontsize=11)
    ax.set_xlim(-0.52, len(dataset_labels) - 0.48)
    ax.set_ylim(0, 1.13)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    ax.tick_params(axis="y", length=3, width=0.75, colors=ink)
    ax.tick_params(axis="x", length=3, width=0.75, pad=4, colors=ink)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=grid, linewidth=0.7)
    for spine in ax.spines.values():
        spine.set_color(edge)
        spine.set_linewidth(0.75)
    legend = ax.legend(loc="upper left", ncols=2, fontsize=10, framealpha=1, labelcolor=ink)
    legend.get_frame().set_edgecolor(grid)
    legend.get_frame().set_linewidth(0.7)

    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output.with_suffix(".png"), dpi=300, facecolor="white")
    fig.savefig(output.with_suffix(".svg"), facecolor="white")
    plt.close(fig)


def main():
    for model in MODELS:
        plot(model)


if __name__ == "__main__":
    main()
