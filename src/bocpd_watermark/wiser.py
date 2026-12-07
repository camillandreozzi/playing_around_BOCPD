"""WISER for binary red–green scores, independently implemented from Appendix A.

Reference: https://arxiv.org/html/2509.21160v2#A1
The linked author repository was unavailable when implemented. The contiguous
component definition in Section 4 resolves the pseudocode's merging typos.
Intervals here are zero-based and half-open. Null block-max quantiles are exact
for independent Bernoulli scores, including a final partial block.
"""

from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
from scipy.stats import binom

from .common import green_array, intervals, probability


@dataclass(frozen=True)
class WiserConfig:
    block_factor: float = 1.0
    screen_level: float = 0.05
    min_run_constant: float = 0.1
    expansion_constant: float = 0.1
    rho: float = 0.5

    def __post_init__(self):
        probability(self.screen_level, "screen_level", closed=False)
        probability(self.rho, "rho", closed=False)
        for name in ("block_factor", "min_run_constant", "expansion_constant"):
            if not np.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive and finite")


@dataclass
class WiserResult:
    selected: np.ndarray
    diagnostics: dict = field(default_factory=dict)

    @property
    def intervals(self):
        return intervals(self.selected)


@lru_cache(maxsize=512)
def block_max_threshold(n, block_size, gamma, alpha):
    """Smallest integer Q with P(max block sum > Q) <= alpha."""
    if n < 1 or block_size < 1:
        raise ValueError("n and block_size must be positive")
    probability(gamma, "gamma", closed=False)
    probability(alpha, "alpha", closed=False)
    lengths = np.minimum(block_size, n - np.arange(0, n, block_size))
    qs = np.arange(int(lengths.max()) + 1)
    logcdf = np.sum(binom.logcdf(qs[:, None], lengths, gamma), axis=1)
    return int(qs[np.flatnonzero(logcdf >= np.log1p(-alpha))[0]])


def refine_interval(centered, left_bounds, right_bounds):
    """Maximize sum(centered[s:t]) subject to s,t endpoint bounds and s<t.

    Equivalent to minimizing the sum outside the interval in Appendix A.
    Lexicographic tie breaking is deterministic; bounds are inclusive.
    """
    prefix = np.r_[0.0, np.cumsum(centered)]
    best = (-np.inf, None, None)
    for start in range(left_bounds[0], left_bounds[1] + 1):
        lo = max(start + 1, right_bounds[0])
        if lo > right_bounds[1]:
            continue
        end = lo + int(np.argmax(prefix[lo:right_bounds[1] + 1]))
        value = prefix[end] - prefix[start]
        if value > best[0]:
            best = (value, start, end)
    return None if best[1] is None else (best[1], best[2])


def detect_wiser(green, gamma=0.5, config=None):
    config = config or WiserConfig()
    green = green_array(green)
    probability(gamma, "gamma", closed=False)
    n = len(green)
    b = min(n, max(1, int(np.ceil(config.block_factor * np.sqrt(n)))))
    starts = np.arange(0, n, b)
    sums = np.add.reduceat(green, starts)
    threshold = block_max_threshold(n, b, gamma, config.screen_level)
    candidates = sums > threshold
    min_blocks = max(1, int(np.ceil(config.min_run_constant * np.sqrt(np.log(max(n, 2))))))
    runs = [(int(a * b), int(min(n, z * b))) for a, z in intervals(candidates) if z - a >= min_blocks]
    selected = np.zeros(n, dtype=bool)
    details = {"block_size": b, "block_threshold": threshold, "candidate_blocks": candidates,
               "min_blocks": min_blocks, "screened_intervals": runs, "elevation": 0.0}
    if not runs:
        return WiserResult(selected, details)
    margin = max(1, int(np.ceil(config.expansion_constant * np.log(max(n, 2)) * b)))
    # Estimate elevation on the union, never double-count overlapping expansions.
    expanded = np.zeros(n, dtype=bool)
    for start, end in runs:
        expanded[max(0, start - margin):min(n, end + margin)] = True
    elevation = float(np.mean(green[expanded]) - gamma)
    details["elevation"] = elevation
    if elevation <= 0:
        return WiserResult(selected, details)
    centered = green.astype(float) - gamma - config.rho * elevation
    refined = []
    for start, end in runs:
        interval = refine_interval(centered,
            (max(0, start - margin), min(n - 1, start + margin)),
            (max(1, end - margin), min(n, end + margin)))
        if interval is not None:
            selected[interval[0]:interval[1]] = True
            refined.append(interval)
    details["refined_intervals"] = refined
    return WiserResult(selected, details)
