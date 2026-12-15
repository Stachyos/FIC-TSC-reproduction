"""Evaluate the Figure 8 sharpness proxy from the saved Uni. checkpoints."""

import json
import math
from statistics import fmean

import numpy as np
import torch
from torch.nn.functional import cross_entropy

from tsbench.data import load_dataset
from tsbench.models import build_torch_model
from tsbench.runner import environment
from tsbench.storage import record_path, save_json, saved_data_dir
from tsbench.training import _load_local_checkpoint

from ..layout import DATASETS, RESULTS, condition_root, read_json

OUTPUT = RESULTS / "sharpness/sharpness"
BATCH_SIZE = 16


def configure_fp32():
    torch.backends.cudnn.deterministic = True
    conv = getattr(torch.backends.cudnn, "conv", None)
    matmul = torch.backends.cuda.matmul
    if hasattr(conv, "fp32_precision") and hasattr(matmul, "fp32_precision"):
        conv.fp32_precision = "ieee"
        matmul.fp32_precision = "ieee"
    else:
        torch.backends.cudnn.allow_tf32 = False
        matmul.allow_tf32 = False


def open_run(folder):
    return folder, read_json(folder / "training_result.json"), read_json(folder / "config.json")


def load_training_data(dataset, folder, config):
    data = load_dataset(
        dataset,
        archive=config["archive"],
        data_dir=saved_data_dir(config),
        download=False,
        normalization="none",
    )
    with np.load(folder / "normalizer.npz", allow_pickle=False) as normalizer:
        features = np.ascontiguousarray((data.X_train - normalizer["mean"]) / normalizer["std"])
    return torch.from_numpy(features), torch.from_numpy(data.y_train).long()


def load_member(path, record, config, device):
    checkpoint = _load_local_checkpoint(path)
    model = build_torch_model(
        config["model"],
        record["n_channels"],
        record["n_classes"],
        config["model_config"],
    )
    model.load_state_dict(checkpoint["model"])
    return model.to(device).eval(), checkpoint["epoch"]


def evaluate_checkpoint(folder, member, record, config, features, labels, device, batch_size):
    path = folder / f"member_{member}" / "best.pt"
    model, epoch = load_member(path, record, config, device)
    model.zero_grad(set_to_none=True)

    loss_sum = torch.zeros((), dtype=torch.float64, device=device)
    sample_count = len(labels)
    for start in range(0, sample_count, batch_size):
        batch = slice(start, start + batch_size)
        logits = model(features[batch].to(device))
        batch_loss = cross_entropy(logits, labels[batch].to(device), reduction="sum")
        loss_sum += batch_loss.detach().double()
        # Sum gradients weighted by sample count before taking the squared norm.
        (batch_loss / sample_count).backward()

    mean_loss = loss_sum.item() / sample_count
    norm_squared = sum(
        parameter.grad.detach().double().square().sum()
        for parameter in model.parameters()
        if parameter.grad is not None
    ).item()
    score = norm_squared / (1 + mean_loss)
    if not all(math.isfinite(value) for value in (mean_loss, norm_squared, score)):
        raise ValueError(f"Non-finite sharpness calculation: {path}")
    return dict(
        member=member,
        checkpoint_epoch=epoch,
        cross_entropy=mean_loss,
        gradient_norm_squared=norm_squared,
        sharpness_proxy=score,
        checkpoint=record_path(path),
    )


def evaluate_dataset(dataset, baseline, fic, device):
    base_run, fic_run = open_run(baseline), open_run(fic)
    groups = {}
    for condition, (folder, record, config) in [("baseline", base_run), ("fic", fic_run)]:
        features, labels = load_training_data(dataset, folder, config)
        members = record["ensemble_size"]
        details = []
        for member in range(members):
            result = evaluate_checkpoint(
                folder, member, record, config, features, labels, device, BATCH_SIZE
            )
            details.append(result)
            print(
                f"{dataset} {condition} {member + 1}/{members} S={result['sharpness_proxy']:.8g}",
                flush=True,
            )
        groups[condition] = dict(
            mean_sharpness_proxy=fmean(row["sharpness_proxy"] for row in details), members=details
        )
    base_mean = groups["baseline"]["mean_sharpness_proxy"]
    fic_mean = groups["fic"]["mean_sharpness_proxy"]
    if base_mean <= 0:
        raise ValueError(
            f"Cannot compute relative reduction with zero baseline sharpness for {dataset}"
        )
    return dict(
        dataset=dataset,
        train_samples=len(labels),
        **groups,
        reduction=(base_mean - fic_mean) / base_mean,
    )


def plot(results, average):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.ticker import FuncFormatter, MaxNLocator

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "svg.fonttype": "none"})
    ink, grid, steel_blue, navy = "#253440", "#E3E9EE", "#5D87A5", "#2F5672"
    labels = [*results, "Avg."]
    values = [*(result["reduction"] for result in results.values()), average]
    fig, ax = plt.subplots(figsize=(7.3, 4.1), facecolor="white")
    fig.subplots_adjust(left=0.17, right=0.972, bottom=0.14, top=0.875)
    ax.set_title(
        r"FIC-TSC ($\epsilon = 2$) on official TRAIN splits",
        loc="left",
        pad=13,
        fontsize=14,
        color=ink,
    )
    ax.bar(labels, values, width=0.67, color=[steel_blue] * len(results) + [navy], zorder=3)
    # A near-zero baseline can make a single relative change dominate the axis.
    if max(map(abs, values)) > 10:
        ax.set_yscale("symlog", linthresh=1)
        # Bar sticky edges can otherwise clip positive values near zero.
        ax.set_ylim(min(-2, 8 * min(values)), max(2, 4 * max(values)))
        ax.set_ylabel("Relative reduction (symlog)", labelpad=9, color=ink)
    else:
        ax.yaxis.set_major_locator(MaxNLocator(nbins=6, min_n_ticks=4))
        ax.set_ylabel("Relative sharpness reduction", labelpad=9, color=ink)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
    for i, value in enumerate(values):
        ax.annotate(
            f"{value:.3g}",
            (i, value),
            xytext=(0, 4 if value >= 0 else -4),
            textcoords="offset points",
            ha="center",
            va="bottom" if value >= 0 else "top",
            fontsize=9,
            color=ink,
        )
    ax.margins(x=0.055, y=0.1)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=grid, linewidth=0.75)
    ax.axhline(0.0, color="#586B7B", linewidth=0.9, zorder=4)
    ax.tick_params(axis="x", length=0, pad=8, colors=ink)
    ax.tick_params(axis="y", length=3, width=0.75, colors=ink)
    for spine in ax.spines.values():
        spine.set_color("#8393A1")
        spine.set_linewidth(0.75)
    fig.savefig(OUTPUT.with_suffix(".png"), dpi=300)
    fig.savefig(OUTPUT.with_suffix(".svg"))
    plt.close(fig)


def main():
    device = torch.device("cuda")
    configure_fp32()
    results = {
        short: evaluate_dataset(name, condition_root(name, None), condition_root(name, 2), device)
        for short, name in DATASETS.items()
    }
    average = fmean(result["reduction"] for result in results.values())
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    save_json(
        OUTPUT.with_suffix(".json"),
        dict(
            evaluation=dict(
                model="InceptionTime with two-layer MLP",
                fic_epsilon=2,
                split="official TRAIN",
                batch_size=BATCH_SIZE,
                device=str(device),
                model_mode="eval",
                precision="FP32",
                proxy="squared norm of mean cross-entropy gradient / (1 + mean cross-entropy)",
                aggregation="ratio of member-average proxies; unweighted mean of dataset reductions",
            ),
            environment=environment(),
            datasets=results,
            average_reduction=average,
        ),
    )
    plot(results, average)
    print(
        json.dumps(
            {**{short: result["reduction"] for short, result in results.items()}, "Avg.": average},
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
