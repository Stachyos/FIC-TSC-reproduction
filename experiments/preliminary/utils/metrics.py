"""Small metric helpers shared by the analysis scripts."""

from __future__ import annotations

from typing import List

import numpy as np


def accuracy(y_true, y_pred) -> float:
    """Classification accuracy on numpy arrays (string or integer labels)."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    return float(np.mean(y_true == y_pred))


def mean_accuracy(accs: List[float]) -> float:
    """Average accuracy across datasets (the 'Avg.' column in Fig. 4)."""
    return float(np.mean(accs)) if accs else float("nan")


def wilcoxon_signed_rank(a, b) -> float | None:
    """Two-sided Wilcoxon signed-rank test p-value (paired samples).

    Used to reproduce Appendix E.1 (RevIN vs. no-RevIN, paper reports p=0.889).
    Returns None if SciPy is unavailable, so the analysis never hard-fails.
    """
    try:
        from scipy.stats import wilcoxon
    except ImportError:
        return None
    return float(wilcoxon(np.asarray(a, dtype=float), np.asarray(b, dtype=float)).pvalue)
