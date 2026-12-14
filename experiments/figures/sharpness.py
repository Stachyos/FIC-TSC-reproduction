"""Evaluate the Figure 8 sharpness proxy from the saved Uni. checkpoints."""

import json
import math
from statistics import fmean

import numpy as np
import torch
from torch.nn.functional import cross_entropy

from tsbench.data import load_dataset
from tsbench.identity import dataset_identity, same_dataset
from tsbench.models import build_torch_model
from tsbench.runner import _file_digest, environment, save_json
from tsbench.training import _load_local_checkpoint

from ..layout import DATASETS, REPO, RESULTS, checked_run, condition_root, read_json

OUTPUT = RESULTS / "sharpness/sharpness"
BATCH_SIZE = 16
PREPROCESSING = ("normalizer.npz", "split_indices.npz", "subset_indices.npz")


def open_run(root, dataset, epsilon):
    folder, config = checked_run(root, dataset, epsilon)
    record = read_json(folder / "training_result.json")
    filenames = ["config.json", *PREPROCESSING]
    filenames.extend(f"member_{member}/best.pt" for member in range(record["ensemble_size"]))
    for filename in filenames:
        if _file_digest(folder / filename) != record["file_sha256"][filename]:
            raise ValueError(f"Saved artifact changed: {folder / filename}")
    return folder, record, config


def load_training_data(dataset, folder, record, config):
    data = load_dataset(
        dataset,
        archive=config["archive"],
        data_dir=REPO / "data",
        download=False,
        normalization="none",
    )
    if not same_dataset(dataset_identity(data), config["dataset_identity"]):
        raise ValueError(f"{dataset}: cached data differs from training data")
    with np.load(folder / "subset_indices.npz", allow_pickle=False) as subsets:
        train_subset = subsets["train"]
    with np.load(folder / "split_indices.npz", allow_pickle=False) as splits:
        train_indices = train_subset[splits["train"]]
    if record["n_fit"] != len(data.y_train) or not np.array_equal(
        train_indices, np.arange(len(data.y_train))
    ):
        raise ValueError(f"{dataset}: expected all official TRAIN samples")
    with np.load(folder / "normalizer.npz", allow_pickle=False) as normalizer:
        features = np.ascontiguousarray((data.X_train - normalizer["mean"]) / normalizer["std"])
    return torch.from_numpy(features), torch.from_numpy(data.y_train).long()


def evaluate_checkpoint(folder, member, record, config, features, labels, device, batch_size):
    path = folder / f"member_{member}" / "best.pt"
    checkpoint = _load_local_checkpoint(path)
    if checkpoint["epoch"] != config["epochs"] or checkpoint["selection_metric"] != "final_epoch":
        raise ValueError(f"Expected final checkpoint: {path}")
    if checkpoint["config"]["seed"] != member:
        raise ValueError(f"Member seed does not match the run: {path}")
    model = build_torch_model(
        config["model"],
        record["n_channels"],
        record["n_classes"],
        record["seq_len"],
        config["model_config"],
    )
    model.load_state_dict(checkpoint["model"])
    model.to(device).eval()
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
        checkpoint_epoch=checkpoint["epoch"],
        cross_entropy=mean_loss,
        gradient_norm_squared=norm_squared,
        sharpness_proxy=score,
        checkpoint=path.relative_to(REPO).as_posix(),
    )


def evaluate_dataset(dataset, baseline, fic, device):
    base_run = open_run(baseline, dataset, None)
    fic_run = open_run(fic, dataset, 2)
    base_folder, base_record, base_config = base_run
    # Imported final weights can have a different training revision. Check the
    # actual settings and the exact split and preprocessing hashes below.
    ignored = {
        "fic_enabled",
        "fic_epsilon",
        "protocol_variant",
        "output_dir",
        "data_dir",
        "code_revision",
        "dataset_identity",
    }
    if not same_dataset(base_config["dataset_identity"], fic_run[2]["dataset_identity"]):
        raise ValueError(f"Training data differs for {dataset}")
    if {key: value for key, value in base_config.items() if key not in ignored} != {
        key: value for key, value in fic_run[2].items() if key not in ignored
    }:
        raise ValueError(f"Model training settings differ for {dataset}")
    if any(
        base_record["file_sha256"][name] != fic_run[1]["file_sha256"][name]
        for name in PREPROCESSING
    ):
        raise ValueError(f"Data splits or normalizers differ for {dataset}")
    members = base_record["ensemble_size"]
    if members < 1 or members != fic_run[1]["ensemble_size"]:
        raise ValueError(f"Unequal member counts for {dataset}")
    features, labels = load_training_data(dataset, base_folder, base_record, base_config)
    groups = {}
    for condition, (folder, record, config) in [("baseline", base_run), ("fic", fic_run)]:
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
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.conv.fp32_precision = "ieee"
    torch.backends.cuda.matmul.fp32_precision = "ieee"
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
