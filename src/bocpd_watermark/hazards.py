"""Duration distributions for the existing BOCPD run-length convention.

H(r)=P(L=r | L>=r), with L>=1 and r the previous observed run length.
These hazards change duration beliefs, not the segment emission prior.
"""

from dataclasses import asdict, dataclass

import numpy as np
from scipy.special import logsumexp
from scipy.stats import nbinom


@dataclass(frozen=True)
class HazardConfig:
    family: str = "constant"
    mean: float = 100.0
    minimum: int = 1
    shape: float = 2.0
    scale: float = 128.0
    short_mean: float = 16.0
    long_mean: float = 512.0
    short_weight: float = 0.5

    def __post_init__(self):
        if self.family not in ("constant", "minimum", "negative_binomial", "weibull", "mixture"):
            raise ValueError("unknown hazard family")
        for name in ("mean", "short_mean", "long_mean"):
            if not np.isfinite(getattr(self, name)) or getattr(self, name) <= 1:
                raise ValueError(f"{name} must exceed one")
        for name in ("shape", "scale"):
            if not np.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        if not isinstance(self.minimum, int) or self.minimum < 1:
            raise ValueError("minimum must be a positive integer")
        if self.family == "minimum" and self.mean < self.minimum:
            raise ValueError("mean cannot be below minimum")
        if not np.isfinite(self.short_weight) or not 0 < self.short_weight < 1:
            raise ValueError("short_weight must be between zero and one")

    def parameters(self):
        fields = {
            "constant": ("mean",), "minimum": ("mean", "minimum"),
            "negative_binomial": ("mean", "shape"), "weibull": ("scale", "shape"),
            "mixture": ("short_mean", "long_mean", "short_weight"),
        }
        values = asdict(self)
        return {"family": self.family, **{key: values[key] for key in fields[self.family]}}

    def __call__(self, run_lengths):
        r = np.asarray(run_lengths, dtype=float)
        if np.any(~np.isfinite(r)) or np.any(r < 1) or np.any(r != np.floor(r)):
            raise ValueError("run lengths must be positive integers")
        if self.family == "constant":
            return np.full_like(r, 1 / self.mean)
        if self.family == "minimum":
            return np.where(r < self.minimum, 0.0, 1 / (self.mean - self.minimum + 1))
        if self.family == "negative_binomial":
            # L=1+NB(shape,p), where NB counts failures; E[L]=mean.
            p = self.shape / (self.mean - 1 + self.shape)
            return np.clip(np.exp(nbinom.logpmf(r - 1, self.shape, p)
                                  - nbinom.logsf(r - 2, self.shape, p)), 0, 1)
        if self.family == "weibull":
            # P(L>=r)=exp(-((r-1)/scale)^shape); scale is not the mean.
            return -np.expm1(-((r / self.scale) ** self.shape
                              - ((r - 1) / self.scale) ** self.shape))
        rates = np.array([1 / self.short_mean, 1 / self.long_mean])
        log_survival = (np.log([self.short_weight, 1 - self.short_weight])[:, None]
                        + (r.reshape(1, -1) - 1) * np.log1p(-rates)[:, None])
        posterior = np.exp(log_survival - logsumexp(log_survival, axis=0))
        return np.sum(posterior * rates[:, None], axis=0).reshape(r.shape)


def hazard_grid():
    """Preregistered grid: 37 duration configurations across five families."""
    return (
        [HazardConfig(mean=m) for m in (16, 32, 64, 100, 128, 256, 512, 1024)]
        + [HazardConfig(family="minimum", mean=m, minimum=d)
           for m in (32, 128, 512) for d in (4, 8, 16)]
        + [HazardConfig(family="negative_binomial", mean=m, shape=k)
           for m in (32, 128, 512) for k in (2, 8)]
        + [HazardConfig(family="weibull", scale=s, shape=k)
           for s in (32, 128, 512) for k in (0.5, 2)]
        + [HazardConfig(family="mixture", short_mean=s, long_mean=l, short_weight=w)
           for s in (16, 32) for l in (256, 512) for w in (0.25, 0.75)]
    )


def batch_online_probabilities(green, hazards, table):
    """Exact filtering batched over fixed hazards and independent documents.

    Returns (hazard, document, position). Probability-space run weights are
    normalized at every step; predictive likelihoods use log evidence ratios.
    This study accelerator is tested against the canonical streaming filter.
    """
    green = np.asarray(green)
    if green.ndim != 2 or not green.size or not np.all((green == 0) | (green == 1)):
        raise ValueError("green must be a nonempty matrix of binary observations")
    green = green.astype(int)
    b, n = green.shape
    if not hazards or table.max_length < n:
        raise ValueError("need hazards and an evidence table covering the inputs")
    h = np.array([config(np.arange(1, n + 1)) for config in hazards])
    weights = np.zeros((len(hazards), b, n))
    weights[:, :, 0] = 1
    counts = green[:, :1].copy()
    result = np.empty((len(hazards), b, n))
    result[:, :, 0] = table.tail[1, green[:, 0]]
    for t in range(1, n):
        lengths = np.arange(1, t + 1)
        updated_counts = counts + green[:, t, None]
        predictive = np.exp(table.log_m[lengths + 1, updated_counts]
                            - table.log_m[lengths, counts])
        active = weights[:, :, :t]
        reset = np.sum(active * h[:, None, :t], axis=2) * np.exp(table.log_m[1, green[:, t]])
        growth = active * (1 - h[:, None, :t]) * predictive[None, :, :]
        normalizer = reset + growth.sum(axis=2)
        weights[:, :, 1:t+1] = growth / normalizer[:, :, None]
        weights[:, :, 0] = reset / normalizer
        counts = np.column_stack((green[:, t], updated_counts))
        result[:, :, t] = np.sum(weights[:, :, :t+1]
            * table.tail[np.arange(1, t+2), counts][None, :, :], axis=2)
    return np.clip(result, 0, 1)
