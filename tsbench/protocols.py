"""Resolve the paper's Uni. hyperparameters and explicit user overrides."""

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
    if cfg.get("seeds", [0]) != [0]:
        raise ValueError("Use exactly one experiment seed: --seeds 0")
    if cfg.get("ensemble_size", 5) != 5:
        raise ValueError("InceptionTime requires five members with seeds 0 through 4")
    if cfg.get("patience", 0) != 0:
        raise ValueError("Fixed final-epoch training requires --patience 0")
    cfg.update(ensemble_size=5, patience=0, checkpoint_metric="final_epoch")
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
    if not isinstance(cfg["fic_enabled"], bool):
        raise ValueError("fic_enabled must be true or false")
    cfg["fic_epsilon"] = (
        (2.0 if cfg.get("fic_epsilon") is None else cfg["fic_epsilon"])
        if cfg["fic_enabled"]
        else None
    )
    if cfg["fic_epsilon"] is not None and cfg["fic_epsilon"] <= 0:
        raise ValueError("fic-epsilon must be positive")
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
