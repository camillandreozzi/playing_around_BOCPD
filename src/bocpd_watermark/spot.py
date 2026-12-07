"""SPOT threshold scan adapted to randomized red–green p-values.

Reference: arXiv:2608.14906v2, Algorithm 1 and Appendix C. The paper's
Gumbel-max optimality statements are not claims about this binary experiment.
"""

from dataclasses import dataclass

import numpy as np

from .common import intervals, probability
from .simulation import randomized_pvalues


@dataclass(frozen=True)
class SpotConfig:
    level: float = 0.05
    u_min: float = 0.005
    u_max: float = 0.98
    slack: float = 0.0
    fraction_threshold: float = 0.85

    def __post_init__(self):
        probability(self.level, "level", closed=False)
        probability(self.fraction_threshold, "fraction_threshold", closed=False)
        if not 0 < self.u_min < self.u_max < 1:
            raise ValueError("require 0 < u_min < u_max < 1")
        if not 0 <= self.slack < self.level:
            raise ValueError("slack must be in [0, level)")


@dataclass
class SpotResult:
    selected: np.ndarray
    fraction_estimate: float
    threshold_pvalue: float
    fallback: bool
    surrogate_fdr: float
    u: float

    @property
    def intervals(self):
        return intervals(self.selected)


def spot_from_pvalues(p_values, config=None, *, oracle_fraction=None):
    config = config or SpotConfig()
    p = np.asarray(p_values, dtype=float)
    if p.ndim != 1 or p.size < 2 or not np.all(np.isfinite(p)) or np.any((p < 0) | (p > 1)):
        raise ValueError("SPOT requires at least two finite p-values in [0, 1]")
    n = len(p)
    if oracle_fraction is None:
        t = config.fraction_threshold
        fraction = float(np.clip((np.mean(p < 1 - t) - (1 - t)) / t, 0, 1))
    else:
        probability(oracle_fraction, "oracle_fraction")
        fraction = float(oracle_fraction)
    size = max(20, int(np.ceil(3.5 * np.log(n) ** 1.5)))
    grid = np.linspace(config.u_min, config.u_max, size)
    thresholds = n ** (-grid)
    counts = np.searchsorted(np.sort(p), thresholds, side="left")
    surrogate = (1 - fraction) * thresholds / np.maximum(counts / n, 1 / n)
    feasible = np.flatnonzero(surrogate <= config.level - config.slack)
    index = int(feasible[0]) if feasible.size else size - 1
    return SpotResult(p < thresholds[index], fraction, float(thresholds[index]),
                      not bool(feasible.size), float(surrogate[index]), float(grid[index]))


def detect_spot(green, gamma=0.5, config=None, *, seed=0, oracle_fraction=None):
    p = randomized_pvalues(green, gamma, np.random.default_rng(seed))
    return spot_from_pvalues(p, config, oracle_fraction=oracle_fraction)
