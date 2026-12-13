"""Wasserstein-1 distance between two 1-D empirical distributions.

Section 3 uses the *discrete* Wasserstein-1 distance (Ramdas et al., 2017)
to measure how far apart a class distribution in the training set is from a
class distribution in the test set.

For distributions on the real line, the W1 distance equals the L1 distance
between the two cumulative distribution functions, i.e.

    W1(P, Q) = ∫ |F_P(x) - F_Q(x)| dx.

This module implements that closed form with NumPy only (no SciPy), so the
distribution-analysis part of the reproduction has minimal dependencies.
"""

from __future__ import annotations

import numpy as np


def wasserstein1(u, v) -> float:
    """Return the Wasserstein-1 (earth-mover) distance between two 1-D samples.

    Parameters
    ----------
    u, v : array-like
        The two empirical distributions (flattened to 1-D).

    Returns
    -------
    float
        W1 distance. NaN if both are empty; +inf if exactly one is empty.
    """
    u = np.sort(np.asarray(u, dtype=np.float64).ravel())
    v = np.sort(np.asarray(v, dtype=np.float64).ravel())

    if u.size == 0 and v.size == 0:
        return float("nan")
    if u.size == 0 or v.size == 0:
        return float("inf")

    # Equal cardinality: closed form  W1 = (1/n) * sum_i |u_(i) - v_(i)|.
    if u.size == v.size:
        return float(np.mean(np.abs(u - v)))

    # General case: integrate |F_u - F_v| over the real line.
    points = np.unique(np.concatenate([u, v]))
    cdf_u = np.searchsorted(u, points, side="right") / u.size
    cdf_v = np.searchsorted(v, points, side="right") / v.size
    widths = np.diff(points)
    widths = np.append(widths, 0.0)  # last interval has zero width
    return float(np.sum(np.abs(cdf_u - cdf_v) * widths))


def minmax_normalize(mat: np.ndarray) -> np.ndarray:
    """Min-max normalize a matrix to [0, 1] (for visualization, as in the paper)."""
    lo, hi = mat.min(), mat.max()
    if hi - lo == 0:
        return np.zeros_like(mat)
    return (mat - lo) / (hi - lo)
