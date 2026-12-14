"""Measure and plot the paired Handwriting loss landscapes on official TRAIN."""

import time

import numpy as np
import torch
from torch import nn

from tsbench.identity import same_dataset
from tsbench.models import build_torch_model
from tsbench.runner import environment, save_json
from tsbench.training import _load_local_checkpoint

from ..layout import DATASETS, REPO, RESULTS, condition_root
from .sharpness import PREPROCESSING, load_training_data, open_run

OUTPUT = RESULTS / "landscape/landscape"
GRID = np.linspace(-0.5, 0.5, 21)
BATCH_SIZE = 50
DIRECTION_SEED = 2026
MEMBER = 0


def filter_directions(model):
    generator = torch.Generator(device="cpu").manual_seed(DIRECTION_SEED)
    perturbations = []
    for layer in model.modules():
        if not isinstance(layer, (nn.Conv1d, nn.Linear)):
            continue
        center = layer.weight.detach().clone()
        norms = center.flatten(1).norm(dim=1, keepdim=True)
        directions = []
        for _ in range(2):
            # Resetting the generator per model shares the unscaled draws for corresponding filters.
            noise = torch.randn(center.shape, generator=generator, dtype=center.dtype).to(
                center.device
            )
            noise = noise.flatten(1)
            directions.append(
                (noise * (norms / noise.norm(dim=1, keepdim=True))).reshape_as(center)
            )
        perturbations.append((layer.weight, center, *directions))
    return perturbations


@torch.inference_mode()
def loss_surface(label, run, batches, sample_count, device):
    folder, record, config = run
    checkpoint_name = f"member_{MEMBER}/best.pt"
    checkpoint_path = folder / checkpoint_name
    checkpoint = _load_local_checkpoint(checkpoint_path)
    if checkpoint["epoch"] != config["epochs"] or checkpoint["selection_metric"] != "final_epoch":
        raise ValueError(f"Expected final checkpoint: {checkpoint_path}")
    if checkpoint["config"]["seed"] != MEMBER:
        raise ValueError(f"Wrong paired member: {checkpoint_path}")
    model = build_torch_model(
        config["model"],
        record["n_channels"],
        record["n_classes"],
        record["seq_len"],
        config["model_config"],
    )
    model.load_state_dict(checkpoint["model"])
    model = model.to(device).eval()
    perturbations = filter_directions(model)
    criterion = nn.CrossEntropyLoss(reduction="sum")
    losses = torch.empty((len(GRID), len(GRID)), dtype=torch.float64, device=device)
    started = time.perf_counter()

    for row, y in enumerate(GRID):
        for column, x in enumerate(GRID):
            for weight, center, direction_x, direction_y in perturbations:
                weight.copy_(center).add_(direction_x, alpha=x).add_(direction_y, alpha=y)
            loss = sum(criterion(model(inputs), targets).double() for inputs, targets in batches)
            losses[row, column] = loss / sample_count
        if (row + 1) % 5 == 0 or row + 1 == len(GRID):
            torch.cuda.synchronize(device)
            print(
                f"{label}: {row + 1}/{len(GRID)} rows ({time.perf_counter() - started:.1f}s)",
                flush=True,
            )

    surface = losses.cpu().numpy()
    if not np.isfinite(surface).all() or np.any(surface < 0):
        raise ValueError(f"Invalid cross-entropy for {label}")
    midpoint = len(GRID) // 2
    print(
        f"{label}: center={surface[midpoint, midpoint]:.8g}, "
        f"range={surface.min():.6g} to {surface.max():.6g}",
        flush=True,
    )
    return dict(
        checkpoint=checkpoint_path.relative_to(REPO).as_posix(),
        checkpoint_sha256=record["file_sha256"][checkpoint_name],
        center_loss=float(surface[midpoint, midpoint]),
        mean_cross_entropy=surface.tolist(),
    )


def plot(report):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "svg.fonttype": "none"})
    ink, line, edge = "#203847", "#39728C", "#8597A3"
    coordinates = np.asarray(report["coordinates"])
    surfaces = [np.asarray(report[name]["mean_cross_entropy"]) for name in ("baseline", "fic")]
    levels = np.asarray(report["contour_levels"])
    fig, axes = plt.subplots(1, 2, figsize=(8.9, 4.85), facecolor="white", sharex=True, sharey=True)
    fig.subplots_adjust(left=0.095, right=0.975, bottom=0.135, top=0.787, wspace=0.19)
    fig.text(0.095, 0.945, "Handwriting loss landscape", color=ink, fontsize=17, va="center")
    fig.text(
        0.095,
        0.892,
        "Official TRAIN split, mean cross-entropy",
        color="#516573",
        fontsize=10,
        va="center",
    )
    axes[0].set_ylabel("Direction 2", labelpad=8, color=ink)
    for ax, surface, title in zip(axes, surfaces, ("Baseline", r"+FIC ($\epsilon = 2$)")):
        contours = ax.contour(
            coordinates, coordinates, surface, levels=levels, colors=line, linewidths=0.9
        )
        visible = [level for level in levels if surface.min() < level < surface.max()]
        ax.clabel(contours, levels=visible[::2], fmt="%.2g", fontsize=8, inline_spacing=3)
        ax.scatter(0, 0, s=19, facecolor="white", edgecolor=ink, linewidth=1, zorder=4)
        ax.set_title(title, color=ink, fontsize=12, pad=9)
        ax.set_xlabel("Direction 1", labelpad=7, color=ink)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xticks([-0.4, -0.2, 0, 0.2, 0.4])
        ax.set_yticks([-0.4, -0.2, 0, 0.2, 0.4])
        ax.tick_params(labelleft=True, colors=ink, length=3, width=0.75)
        for spine in ax.spines.values():
            spine.set_color(edge)
            spine.set_linewidth(0.75)
    fig.savefig(OUTPUT.with_suffix(".png"), dpi=300)
    fig.savefig(OUTPUT.with_suffix(".svg"))
    plt.close(fig)


def main():
    device = torch.device("cuda")
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.conv.fp32_precision = "ieee"
    torch.backends.cuda.matmul.fp32_precision = "ieee"
    dataset = DATASETS["HW"]
    baseline_run = open_run(condition_root(dataset, None), dataset, None)
    fic_run = open_run(condition_root(dataset, 2), dataset, 2)
    baseline_folder, baseline_record, baseline_config = baseline_run
    if not same_dataset(baseline_config["dataset_identity"], fic_run[2]["dataset_identity"]):
        raise ValueError("Baseline and FIC use different training data")
    for key in ("checkpoint_metric", "epochs", "seed", "ensemble_size"):
        if baseline_config[key] != fic_run[2][key]:
            raise ValueError(f"Baseline and FIC differ in {key}")
    if any(
        baseline_record["file_sha256"][name] != fic_run[1]["file_sha256"][name]
        for name in PREPROCESSING
    ):
        raise ValueError("Baseline and FIC must use the same data splits and normalizer")
    features, labels = load_training_data(
        dataset, baseline_folder, baseline_record, baseline_config
    )
    batches = list(zip(features.to(device).split(BATCH_SIZE), labels.to(device).split(BATCH_SIZE)))
    baseline_result = loss_surface("Baseline", baseline_run, batches, len(labels), device)
    fic_result = loss_surface("FIC", fic_run, batches, len(labels), device)

    surfaces = np.array([result["mean_cross_entropy"] for result in (baseline_result, fic_result)])
    # Use the same logarithmically spaced loss thresholds in both panels.
    candidates = 10.0 ** np.arange(-5.0, 2.0, 0.5)
    levels = candidates[(candidates > surfaces.min()) & (candidates < surfaces.max())]
    if len(levels) < 2:
        levels = np.linspace(surfaces.min(), surfaces.max(), 8)[1:-1]
    report = dict(
        dataset=dataset,
        split="official TRAIN",
        train_samples=len(labels),
        fic_epsilon=2,
        model="InceptionTime with two-layer MLP",
        member=MEMBER,
        direction_seed=DIRECTION_SEED,
        direction_distribution="shared standard normal draws",
        perturbation="Conv1d and Linear weight directions normalized to each output filter norm; bias and BatchNorm fixed",
        batch_size=BATCH_SIZE,
        device=str(device),
        precision="FP32",
        coordinates=GRID.tolist(),
        matrix_order="rows: direction 2; columns: direction 1",
        contour_levels=levels.tolist(),
        baseline=baseline_result,
        fic=fic_result,
        environment=environment(),
    )
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    save_json(OUTPUT.with_suffix(".json"), report)
    plot(report)


if __name__ == "__main__":
    main()
