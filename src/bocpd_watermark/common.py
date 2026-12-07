"""Validation and selection helpers; all intervals are zero-based [start, end)."""

import numpy as np


def probability(value, name, *, closed=True):
    if not np.isfinite(value) or not (0 <= value <= 1 if closed else 0 < value < 1):
        raise ValueError(f"{name} must be {'in [0, 1]' if closed else 'in (0, 1)'}")


def green_array(values):
    values = np.asarray(values)
    if values.ndim != 1 or values.size == 0 or not np.all((values == 0) | (values == 1)):
        raise ValueError("green indicators must be a nonempty one-dimensional binary array")
    return values.astype(np.int64)


def intervals(mask):
    mask = np.asarray(mask, dtype=bool)
    edges = np.diff(np.r_[False, mask, False].astype(int))
    return np.column_stack((np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)))


def bayesian_fdr(null_probabilities, level):
    probability(level, "level")
    nulls = np.asarray(null_probabilities, dtype=float)
    if nulls.ndim != 1 or not np.all(np.isfinite(nulls)) or np.any((nulls < 0) | (nulls > 1)):
        raise ValueError("posterior null probabilities must be a finite vector in [0, 1]")
    selected = np.zeros(nulls.size, dtype=bool)
    order = np.argsort(nulls, kind="stable")
    admissible = np.flatnonzero(np.cumsum(nulls[order]) <= level * np.arange(1, nulls.size + 1))
    if admissible.size:
        selected[order[:admissible[-1] + 1]] = True
    return selected
