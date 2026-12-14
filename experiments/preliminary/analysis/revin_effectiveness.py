"""Section 3.2 -- Effectiveness of RevIN / Instance Normalization (IN).

Reproduces Fig. 4 of the paper: on each of the ten UEA datasets we train the
same InceptionTime-based classifier twice -- once as the baseline and once with
Instance Normalization applied to the input -- and compare test accuracy.  The
paper's conclusion is that IN does not help (and sometimes hurts) classification,
so the +IN average is close to, or below, the baseline average.

Usage::

    python -m experiments.preliminary.analysis.revin_effectiveness                    # all 10 datasets
    python -m experiments.preliminary.analysis.revin_effectiveness --datasets EC UW   # a subset
    python -m experiments.preliminary.analysis.revin_effectiveness --epochs 50 --batch-size 32
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn

from ..config import (
    BATCH_SIZE,
    DATA_DIR,
    DATASETS,
    EPOCHS,
    FIG_DIR,
    LEARNING_RATE,
    N_BLOCKS,
    N_FILTERS,
    SEED,
    WEIGHT_DECAY,
)
from ..dataloader.uea import build_loaders
from ..models.instance_norm import ModelWithInstanceNorm
from ..models.itime import InceptionTime
from ..utils.metrics import wilcoxon_signed_rank
from ..utils.training import evaluate, train_one_epoch


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def build_model(n_channels: int, n_classes: int, use_in: bool) -> nn.Module:
    backbone = InceptionTime(n_channels, n_classes, n_filters=N_FILTERS, n_blocks=N_BLOCKS)
    return ModelWithInstanceNorm(backbone) if use_in else backbone


def train_model(
    model, train_loader, test_loader, epochs, lr, weight_decay, device, tag=""
) -> float:
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    if epochs < 1:
        raise ValueError("epochs must be positive")
    report_every = max(1, epochs // 10)  # print ~10 progress lines per model
    for epoch in range(epochs):
        train_acc = train_one_epoch(model, train_loader, optimizer, device)
        if (epoch + 1) % report_every == 0 or (epoch + 1) == epochs:
            print(
                f"  [{tag}] epoch {epoch + 1:>3}/{epochs} | train acc={train_acc:.4f}", flush=True
            )
    return evaluate(model, test_loader, device)


def analyze(name: str, data_dir: Path, args, device) -> dict:
    print(f"\n=== {name} ===", flush=True)
    train_loader, test_loader, n_classes, meta = build_loaders(
        name, data_dir, batch_size=args.batch_size, num_workers=0
    )
    n_channels = meta["n_channels"]
    print(
        f"  channels={n_channels} classes={n_classes} "
        f"train_batches={len(train_loader)} test_batches={len(test_loader)}"
    )

    # baseline (no IN)
    set_seed(args.seed)
    baseline = build_model(n_channels, n_classes, use_in=False)
    print(f"  training baseline ({args.epochs} epochs) ...", flush=True)
    acc_base = train_model(
        baseline,
        train_loader,
        test_loader,
        args.epochs,
        args.lr,
        args.weight_decay,
        device,
        tag="baseline",
    )

    # + Instance Normalization
    set_seed(args.seed)
    in_model = build_model(n_channels, n_classes, use_in=True)
    print(f"  training +IN ({args.epochs} epochs) ...", flush=True)
    acc_in = train_model(
        in_model,
        train_loader,
        test_loader,
        args.epochs,
        args.lr,
        args.weight_decay,
        device,
        tag="+IN    ",
    )

    print(
        f"  baseline acc = {acc_base:.4f}   +IN acc = {acc_in:.4f}   delta = {acc_in - acc_base:+.4f}"
    )
    return {"dataset": name, "baseline": acc_base, "in": acc_in}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--datasets", nargs="*", default=None, help="Dataset keys to train (default: all ten)."
    )
    parser.add_argument("--data-dir", default=str(DATA_DIR))
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=LEARNING_RATE)
    parser.add_argument("--weight-decay", type=float, default=WEIGHT_DECAY)
    parser.add_argument("--seed", type=int, choices=[SEED], default=SEED)
    parser.add_argument("--device", default="cpu", help="cpu | cuda | mps")
    args = parser.parse_args()

    if args.device == "cuda" and not torch.cuda.is_available():
        print("[warn] CUDA requested but not available; falling back to CPU")
        device = torch.device("cpu")
    elif args.device == "mps" and not torch.backends.mps.is_available():
        print("[warn] MPS requested but not available; falling back to CPU")
        device = torch.device("cpu")
    else:
        device = torch.device(args.device)

    keys = args.datasets if args.datasets else list(DATASETS)
    rows = []
    for key in keys:
        if key not in DATASETS:
            print(f"[warn] unknown dataset key '{key}' (known: {', '.join(DATASETS)})")
            continue
        rows.append(analyze(DATASETS[key], Path(args.data_dir), args, device))

    if not rows:
        return

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = [r["dataset"] for r in rows]
    base = [r["baseline"] for r in rows]
    in_acc = [r["in"] for r in rows]

    # Fig. 4: grouped bar chart + average
    x = np.arange(len(names))
    width = 0.36
    fig, ax = plt.subplots(figsize=(max(8, 0.9 * len(names)), 4.6))
    ax.bar(x - width / 2, base, width, label="Baseline", color="#4C72B0")
    ax.bar(x + width / 2, in_acc, width, label="+ IN", color="#DD8452")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("Accuracy")
    ax.set_title("Effectiveness of Instance Normalization (Sec. 3.2)")
    ax.legend()
    ax.set_ylim(0, 1.0)
    fig.tight_layout()

    fig_dir = Path(FIG_DIR)
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig_path = fig_dir / "revin_effectiveness.png"
    fig.savefig(fig_path, dpi=150)
    plt.close(fig)

    # summary + optional Wilcoxon test (Appendix E.1)
    import pandas as pd

    summary = pd.DataFrame(rows)
    summary.loc["Avg."] = {"dataset": "Avg.", "baseline": np.mean(base), "in": np.mean(in_acc)}
    csv_path = fig_dir / "revin_effectiveness_summary.csv"
    summary.assign(
        padding="fixed",
        seed=args.seed,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
    ).to_csv(csv_path, index=False)

    p = wilcoxon_signed_rank(base, in_acc)
    print("\n=== Summary (Fig. 4) ===")
    print(summary.to_string(index=False))
    if p is not None:
        print(
            f"Wilcoxon signed-rank (baseline vs +IN) p-value = {p:.4f}  "
            f"(paper Appendix E.1 reports 0.889)"
        )
    else:
        print("(install scipy to also get the Wilcoxon p-value from Appendix E.1)")
    print(f"Figure saved -> {fig_path}")
    print(f"CSV saved    -> {csv_path}")


if __name__ == "__main__":
    main()
