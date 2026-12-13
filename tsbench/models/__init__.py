"""FIC-TSC and its original InceptionTime backbone baseline."""

from .native import FICTSC, InceptionTime


def canonical_model(name):
    key = name.strip().lower().replace("-", "").replace("_", "")
    if key in {"itime", "inceptiontime"}:
        return "itime"
    if key in {"fic", "fictsc"}:
        return "fic_tsc"
    raise ValueError("Supported models: fic_tsc (FIC-TSC) and itime (InceptionTime baseline)")


def build_torch_model(name, n_channels, n_classes, seq_len, config):
    model = FICTSC if canonical_model(name) == "fic_tsc" else InceptionTime
    return model(
        n_channels, n_classes, depth=config.get("depth", 6), filters=config.get("filters", 32)
    )
