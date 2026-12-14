"""Resolve the paper's Uni. hyperparameters and explicit user overrides."""

import math

from .models import canonical_model


def resolve_training_options(model, archive, options):
    """Return a copy; archive=None leaves the FIC archive-specific batch unset.

    The paper specifies AdamW, lr=5e-3, weight_decay=1e-4, epsilon=2 and
    UEA/UCR batches 64/16. Epoch budget, scheduler and checkpoint selection are
    recorded execution choices where the paper does not specify a full protocol.
    """
    name = canonical_model(model)
    archive = None if archive is None else archive.upper()
    if archive not in {None, "UEA", "UCR"}:
        raise ValueError("archive must be UEA or UCR")
    cfg = dict(options)
    cfg["model"] = name
    cfg.setdefault("ensemble_size", 5)
    cfg.setdefault("patience", 0)
    cfg["checkpoint_metric"] = "final_epoch"
    constrained = name == "fic_tsc"
    defaults = dict(
        optimizer="adamw" if constrained else "adam",
        lr=0.005 if constrained else 0.001,
        weight_decay=0.0001 if constrained else 0.0,
        scheduler="none" if constrained else "plateau",
        val_fraction=0.0,
    )
    for key, default in defaults.items():
        if cfg.get(key) is None:
            cfg[key] = default
    if cfg.get("fic_enabled") is None:
        cfg["fic_enabled"] = constrained
    if not cfg["fic_enabled"]:
        cfg["fic_epsilon"] = None
    elif cfg.get("fic_epsilon") is None:
        cfg["fic_epsilon"] = 2.0
    elif not math.isfinite(cfg["fic_epsilon"]) or cfg["fic_epsilon"] <= 0:
        raise ValueError("fic-epsilon must be finite and positive")
    batch = cfg.get("batch_size")
    paper_policy = constrained and (
        batch is None or cfg.get("batch_size_policy") == "fic_uni_by_archive"
    )
    if paper_policy:
        cfg["batch_size_policy"] = "fic_uni_by_archive"
        cfg["batch_size"] = None if archive is None else (64 if archive == "UEA" else 16)
    else:
        cfg["batch_size_policy"] = "fixed"
        cfg["batch_size"] = 64 if batch is None else batch
    cfg["requested_batch_size"] = cfg["batch_size"]
    return cfg
