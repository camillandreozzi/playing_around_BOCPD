"""AOL's bidirectional circular Aligator, ported from the authors' MIT code.

Reference commit 87cab921dc5fcdef62ce3b6410a791d387780d2e:
https://github.com/XuandongZhao/llm-watermark-location
See THIRD_PARTY_NOTICES.txt. NumPy batches the rotations without changing the
expert updates. We preserve the released minimum dyadic scale (32), B=1,
sigma=0, and deterministic circular stride floor(n/30). Uncovered positions
have no forecast; they contribute no vote. If every pass lacks a forecast,
the result is the known null mean. This fixes undefined short-input behavior.
"""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from .common import green_array, intervals, probability


@dataclass(frozen=True)
class AolConfig:
    threshold: float = 0.65
    circular_starts: int = 30
    min_scale: int = 5

    def __post_init__(self):
        probability(self.threshold, "threshold")
        if not isinstance(self.circular_starts, int) or self.circular_starts < 1:
            raise ValueError("circular_starts must be a positive integer")
        if not isinstance(self.min_scale, int) or self.min_scale < 0:
            raise ValueError("min_scale must be a nonnegative integer")


@dataclass
class AolResult:
    selected: np.ndarray
    scores: np.ndarray
    coverage: np.ndarray

    @property
    def intervals(self):
        return intervals(self.selected)


@lru_cache(maxsize=32)
def _expert_schedule(n, min_scale):
    offsets, size = {}, 0
    for k in range(min_scale, n.bit_length()):
        count = ((n + 1) >> k) - 1
        if count >= 1:
            offsets[k] = size
            size += count
    schedule = []
    for t in range(1, n + 1):
        awake = [offset + (t >> k) - 1 for k, offset in offsets.items()
                 if (t >> k) >= 1 and (((t >> k) + 1) << k) - 1 <= n]
        schedule.append(np.asarray(awake, dtype=int))
    return size, schedule


def _passes(values, min_scale=5, reverse=False):
    """Reference expert aggregation, vectorized over independent input rows."""
    passes, n = values.shape
    size, schedule = _expert_schedule(n, min_scale)
    weights = np.zeros((size, passes))
    predictions = np.zeros((size, passes))
    counts = np.zeros(size, dtype=int)
    previous = np.zeros(passes)
    result = np.full((passes, n), np.nan)
    order = range(n - 1, -1, -1) if reverse else range(n)
    for idx in order:
        awake = schedule[idx]
        observation = values[:, idx]
        if awake.size:
            fresh = awake[counts[awake] == 0]
            weights[fresh] = 1 / size
            predictions[fresh] = previous
            w, pred = weights[awake], predictions[awake]
            normalizer = w.sum(axis=0)
            result[:, idx] = np.sum(w * pred, axis=0) / normalizer
            # Released red–green call: sigma=0, B=1 -> normalization 2.
            updated = w * np.exp(-((observation - pred) ** 2) / 2)
            weights[awake] = updated * normalizer / updated.sum(axis=0)
            count = counts[awake, None]
            predictions[awake] = (pred * count + observation) / (count + 1)
            counts[awake] += 1
        previous = observation
    return result


def aligator_scores(green, *, min_scale=5, reverse=False):
    """Single pass, with NaN at positions outside the released expert cover.

    A forward pass predicts before observing the current value. Reverse and
    circular use are offline; this helper does not imply a streaming wrapper.
    """
    green = green_array(green)
    if not isinstance(min_scale, int) or min_scale < 0:
        raise ValueError("min_scale must be a nonnegative integer")
    return _passes(green[None, :].astype(float), min_scale, reverse)[0]


def detect_aol(green, gamma=0.5, config=None):
    config = config or AolConfig()
    green = green_array(green)
    probability(gamma, "gamma", closed=False)
    n = len(green)
    step = max(1, n // config.circular_starts)
    shifts = np.arange(0, n, step)
    indices = (np.arange(n)[None, :] + shifts[:, None]) % n
    rotated = green[indices].astype(float)
    forward = _passes(rotated, config.min_scale)
    backward = _passes(rotated, config.min_scale, reverse=True)
    valid_f, valid_b = np.isfinite(forward), np.isfinite(backward)
    count = valid_f.astype(int) + valid_b
    paired = np.divide(np.nan_to_num(forward) + np.nan_to_num(backward), count,
                       out=np.full_like(forward, np.nan), where=count > 0)
    sums, coverage = np.zeros(n), np.zeros(n, dtype=int)
    for positions, values in zip(indices, paired):
        valid = np.isfinite(values)
        sums[positions[valid]] += values[valid]
        coverage[positions[valid]] += 1
    scores = np.divide(sums, coverage, out=np.full(n, gamma), where=coverage > 0)
    return AolResult((scores > config.threshold) & (coverage > 0), scores, coverage)
