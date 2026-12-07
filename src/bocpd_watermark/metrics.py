"""Position-based region and token metrics, with explicit empty-set behavior."""

import numpy as np

from .common import intervals


def mask_metrics(selected, truth):
    selected, truth = np.asarray(selected, dtype=bool), np.asarray(truth, dtype=bool)
    if selected.ndim != 1 or selected.shape != truth.shape or selected.size == 0:
        raise ValueError("selected and truth must be equal-length nonempty vectors")
    tp = int(np.sum(selected & truth))
    fp = int(np.sum(selected & ~truth))
    fn = int(np.sum(~selected & truth))
    return {
        "tp": tp, "fp": fp, "fn": fn, "discoveries": tp + fp,
        "iou": tp / (tp + fp + fn) if tp + fp + fn else 1.0,
        "fdp": fp / max(tp + fp, 1),
        "recall": tp / (tp + fn) if tp + fn else np.nan,
        "fpr": fp / np.sum(~truth) if np.any(~truth) else np.nan,
    }


def onset_delays(selected, truth):
    """First selected position in each true interval; NaN denotes a missed span."""
    selected = np.asarray(selected, dtype=bool)
    delays = []
    for start, end in intervals(truth):
        hits = np.flatnonzero(selected[start:end])
        delays.append(float(hits[0]) if hits.size else np.nan)
    return np.asarray(delays)


def bootstrap_mean(values, rng, resamples=1000):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if not values.size:
        return np.nan, np.nan, np.nan
    means = values[rng.integers(0, len(values), size=(resamples, len(values)))].mean(axis=1)
    low, high = np.quantile(means, [0.025, 0.975])
    return float(values.mean()), float(low), float(high)
