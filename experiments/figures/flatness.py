"""Search for the largest relative TRAIN loss increase in a parameter L2 ball."""

import argparse
import math

import torch
from torch.nn.functional import cross_entropy
from torch.nn.utils import parameters_to_vector, vector_to_parameters

from tsbench.runner import environment
from tsbench.storage import record_path, save_json

from ..layout import DATASETS, FLATNESS_RUN, FLATNESS_UW, RESULTS, condition_root, read_json
from ..reports import write_flatness_summary
from .sharpness import configure_fp32, load_member, load_training_data, open_run

OUTPUT = RESULTS / FLATNESS_RUN
RADII = (0.01, 0.05, 0.10)
STEPS = 12
UW_STEPS = 48
RANDOM_STARTS = 2
DIRECTION_SEED = 2026
BATCH_SIZE = 128
EPOCH = 1500


def training_loss(model, inputs, labels, backward):
    """Accumulate a single full-split gradient, including the short final batch."""
    model.zero_grad(set_to_none=True)
    total = inputs.new_zeros((), dtype=torch.float64)
    with torch.set_grad_enabled(backward):
        for x, y in zip(inputs.split(BATCH_SIZE), labels.split(BATCH_SIZE)):
            loss = cross_entropy(model(x).double(), y, reduction="sum") / len(labels)
            total += loss.detach()
            if backward:
                loss.backward()
    return total


def ascent(model, inputs, labels, center, start, radius, steps):
    """Follow one projected gradient trajectory, including the starting point."""
    weights = list(model.parameters())
    delta = radius * start
    losses = []
    for step in range(steps + 1):
        vector_to_parameters(center + delta, weights)
        losses.append(training_loss(model, inputs, labels, backward=step < steps))
        if step == steps:
            break
        gradient = parameters_to_vector([p.grad for p in weights])
        norm = gradient.norm().clamp_min(torch.finfo(gradient.dtype).tiny)
        delta = delta + (radius / 4) * (gradient / norm)
        delta = delta * (radius / delta.norm().clamp_min(radius))
    return torch.stack(losses)


def measure(model, inputs, labels, seed, steps=STEPS):
    """Retain the best feasible loss across starts, iterates and nested balls."""
    model.eval()
    weights = list(model.parameters())
    center = parameters_to_vector(weights).detach()
    # Reuse the boundary directions for both conditions and all radii of a seed.
    generator = torch.Generator(device=center.device).manual_seed(DIRECTION_SEED + seed)
    starts = [torch.zeros_like(center)]
    for _ in range(RANDOM_STARTS):
        direction = torch.randn(
            center.shape, device=center.device, generator=generator, dtype=center.dtype
        )
        starts.append(direction / direction.norm())

    loss = training_loss(model, inputs, labels, backward=False).item()
    if not math.isfinite(loss):
        raise ValueError("Non-finite center loss")

    best = halfway = loss
    results = []
    try:
        for radius in RADII:
            trajectories = []
            for start in starts:
                trajectories.append(ascent(model, inputs, labels, center, start, radius, steps))
            losses = torch.stack(trajectories)
            if not torch.isfinite(losses).all():
                raise ValueError("Non-finite loss during the parameter search")
            # Smaller balls are feasible at this radius for the same step budget.
            halfway = max(halfway, losses[:, : steps // 2 + 1].max().item())
            best = max(best, losses.max().item())
            results.append(
                dict(
                    radius=radius,
                    peak_loss=best,
                    relative_increase=(best - loss) / (1 + loss),
                    halfway_increase=(halfway - loss) / (1 + loss),
                )
            )
    finally:
        vector_to_parameters(center, weights)
    return dict(center_loss=loss, search=results)


def evaluate_dataset(dataset, device, steps):
    rows = []
    for condition, epsilon in [("baseline", None), ("fic", 2)]:
        folder, record, config = open_run(condition_root(dataset, epsilon))
        features, labels = load_training_data(dataset, folder, config)
        features, labels = features.to(device), labels.to(device)
        for member, training in enumerate(record["training"]):
            path = folder / f"member_{member}" / "best.pt"
            model, epoch = load_member(path, record, config, device)
            seed = training["seed"]
            if seed != member or epoch != EPOCH:
                raise ValueError(f"Expected seed {member} at epoch {EPOCH}: {path}")
            result = measure(model, features, labels, seed, steps)
            rows.append(
                dict(seed=seed, condition=condition, checkpoint=record_path(path), **result)
            )
            scores = [r["relative_increase"] for r in result["search"]]
            print(dataset, seed, condition, steps, scores, flush=True)
    return dict(dataset=dataset, members=rows)


def evaluate(datasets, steps, output, *, reuse=False):
    if reuse and output.is_file():
        return read_json(output)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    report = dict(
        evaluation=dict(
            split="official TRAIN",
            model_mode="eval",
            fic_epsilon=2,
            epoch=EPOCH,
            device=str(device),
            batch_size=BATCH_SIZE,
            radii=RADII,
            steps=steps,
            step_size="radius / 4",
            starts="center and two random boundary points",
            direction_seed=DIRECTION_SEED,
            precision="FP32 model, FP64 cross-entropy",
        ),
        environment=environment(),
        datasets={},
    )
    for short in datasets:
        report["datasets"][short] = evaluate_dataset(DATASETS[short], device, steps)
    save_json(output, report)
    return report


def plot(rows):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.ticker import LogLocator, NullLocator

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "svg.fonttype": "none"})
    ink, grid = "#203847", "#D8E2E8"
    fig, axes = plt.subplots(1, 4, figsize=(9.4, 3.3), facecolor="white")
    fig.subplots_adjust(left=0.082, right=0.985, bottom=0.30, top=0.78, wspace=0.49)
    for ax, (task, name) in zip(axes, DATASETS.items()):
        points = [r for r in rows if r["dataset"] == name and r["steps"] == STEPS]
        radii = [r["radius"] for r in points]
        ax.set_title(name, color=ink, fontsize=9.4, fontweight="bold", pad=8)
        ax.set_yscale("log")
        ax.set_axisbelow(True)
        ax.grid(axis="y", color=grid, linewidth=0.65)
        if task == "HB":
            ax.set_yticks([0.03, 0.1, 0.3], ["0.03", "0.10", "0.30"])
        else:
            ax.yaxis.set_major_locator(LogLocator(base=10, numticks=5))
        ax.yaxis.set_minor_locator(NullLocator())
        for field, label, marker, color, size in [
            ("baseline_mean", "Baseline", "o", "#275D82", 6.6),
            ("fic_mean", "FIC ($\\epsilon=2$)", "s", "#BE542B", 4.2),
        ]:
            values = [r[field] for r in points]
            ax.plot(
                radii,
                values,
                color=color,
                label=label,
                linewidth=1.45,
                marker=marker,
                markersize=size,
                markeredgewidth=0.7,
                markeredgecolor="white",
            )
        ax.set_xticks(radii, [f"{r:.2f}" for r in radii])
        ax.margins(x=0.105, y=0.13)
        ax.tick_params(colors=ink, length=0, pad=4, labelsize=8.4)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["bottom", "left"]].set_color("#9BAFBA")
        for r in points:
            ax.text(
                r["radius"],
                -0.32,
                f"{r['fic_lower']}/{r['pairs']}",
                transform=ax.get_xaxis_transform(),
                ha="center",
                va="center",
                color=ink,
                fontsize=8.7,
                fontweight="bold",
            )
    fig.text(0.014, 0.54, "Mean relative loss increase", rotation=90, va="center", color=ink)
    fig.text(0.012, 0.146, "FIC lower", color=ink, fontsize=8.5, va="center")
    fig.text(0.53, 0.038, r"Perturbation radius $\rho$", ha="center", color=ink)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=2, frameon=False)
    fig.savefig(OUTPUT.with_suffix(".png"), dpi=350)
    fig.savefig(OUTPUT.with_suffix(".svg"))
    plt.close(fig)


def main(*, reuse=False):
    configure_fp32()
    proxies = read_json(RESULTS / "sharpness/sharpness.json")["datasets"]
    report = evaluate(DATASETS, STEPS, OUTPUT, reuse=reuse)
    extended = evaluate(["UW"], UW_STEPS, RESULTS / FLATNESS_UW, reuse=reuse)
    rows = write_flatness_summary(report, extended, proxies)
    plot(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reuse", action="store_true", help="Only run missing searches")
    main(reuse=parser.parse_args().reuse)
