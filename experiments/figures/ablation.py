"""Draw the Figure 5-style chart from completed FIC-TSC test results."""

import json

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt

from ..layout import DATASETS, EPSILONS, RESULTS
from ..reports import ablation_rows

OUTPUT = RESULTS / "ablation/ablation"
COLORS = ("#253C64", "#4879A4", "#459A91", "#A3C8B1")


def main():
    rows = ablation_rows()
    gains = {
        short: [
            row["gain_pp"] for row in rows if row["dataset"] == name and row["epsilon"] is not None
        ]
        for short, name in DATASETS.items()
    }
    print(json.dumps(gains, indent=2))
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "axes.labelcolor": "#242126",
            "xtick.color": "#242126",
            "ytick.color": "#242126",
            "svg.fonttype": "none",
        }
    )
    fig, ax = plt.subplots(figsize=(9.3, 4.75), facecolor="white")
    fig.subplots_adjust(left=0.137, right=0.979, bottom=0.115, top=0.876)
    centers = list(range(len(gains)))
    width = 0.178

    for index, (epsilon, color) in enumerate(zip(EPSILONS, COLORS)):
        positions = [x + (index - 1.5) * 0.19 for x in centers]
        heights = [values[index] for values in gains.values()]
        ax.bar(
            positions,
            heights,
            width,
            label=rf"$\epsilon={epsilon}$",
            color=color,
            edgecolor="#273B4A",
            linewidth=0.65,
            zorder=3,
        )

    ax.set_title("FIC-TSC threshold ablation", loc="left", pad=13, fontsize=17, color="#242126")
    ax.set_ylabel("Accuracy change (percentage points)", labelpad=11)
    ax.set_xticks(centers, list(gains), fontsize=12)
    ax.set_xlim(-0.52, len(gains) - 0.48)
    ax.margins(y=0.25)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#DCD8DE", linewidth=0.65)
    ax.axhline(0, color="#544D57", linewidth=0.85, zorder=2)
    ax.tick_params(axis="x", length=0, pad=7)
    ax.tick_params(axis="y", length=3, width=0.75, pad=4)
    for spine in ax.spines.values():
        spine.set_color("#524B55")
        spine.set_linewidth(0.75)
    legend = ax.legend(
        loc="upper left",
        ncols=4,
        fontsize=10,
        frameon=True,
        handlelength=1.8,
        columnspacing=1.4,
        borderaxespad=0.55,
    )
    legend.get_frame().set_edgecolor("#DCD8DE")
    legend.get_frame().set_linewidth(0.7)

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT.with_suffix(".png"), dpi=300, facecolor="white")
    fig.savefig(OUTPUT.with_suffix(".svg"), facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
