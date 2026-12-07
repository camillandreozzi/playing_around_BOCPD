"""Idealized soft red–green observations, without tokens, keys, or contexts."""

from dataclasses import dataclass
import hashlib
import json

import numpy as np
from scipy.special import expit, logit

from .common import green_array, probability


@dataclass(frozen=True)
class SimulationConfig:
    n: int = 256
    layout: str = "single"
    prevalence: float = 0.5
    delta: float = 2.0
    gamma: float = 0.5
    short_length: int = 16

    def __post_init__(self):
        if not isinstance(self.n, int) or self.n < 4:
            raise ValueError("simulation length must be an integer >= 4")
        if self.layout not in ("null", "full", "single", "multiple", "short"):
            raise ValueError("unknown layout")
        probability(self.gamma, "gamma", closed=False)
        probability(self.prevalence, "prevalence")
        if not np.isfinite(self.delta) or self.delta < 0:
            raise ValueError("delta must be finite and nonnegative")
        if not isinstance(self.short_length, int) or self.short_length < 1:
            raise ValueError("short_length must be a positive integer")


@dataclass
class SimulatedSequence:
    green: np.ndarray
    region_mask: np.ndarray
    theta: np.ndarray
    prevalence: np.ndarray
    phi: np.ndarray
    q1: float

    @property
    def oracle_fraction(self):
        """Generating average prevalence, not the realized label fraction."""
        return float(self.prevalence.mean())


def deterministic_seed(base_seed, *parts):
    encoded = json.dumps([base_seed, *parts], sort_keys=True, separators=(",", ":")).encode()
    return int.from_bytes(hashlib.blake2b(encoded, digest_size=8).digest(), "little")


def region_mask(config):
    n = config.n
    mask = np.zeros(n, dtype=bool)
    if config.layout == "full":
        mask[:] = True
    elif config.layout == "single":
        mask[n // 4:3 * n // 4] = True
    elif config.layout == "multiple":
        mask[n // 8:3 * n // 8] = True
        mask[5 * n // 8:7 * n // 8] = True
    elif config.layout == "short":
        mask = (np.arange(n) // config.short_length) % 2 == 1
    if config.prevalence == 0:
        mask[:] = False
    return mask


def simulate(config, rng):
    mask = region_mask(config)
    prevalence = mask.astype(float) * config.prevalence
    theta = rng.random(config.n) < prevalence
    q1 = float(expit(logit(config.gamma) + config.delta))
    green = rng.random(config.n) < np.where(theta, q1, config.gamma)
    phi = prevalence * (q1 - config.gamma) / (1 - config.gamma)
    return SimulatedSequence(green, mask, theta, prevalence, phi, q1)


def randomized_pvalues(green, gamma, rng):
    green = green_array(green)
    probability(gamma, "gamma", closed=False)
    # Open-interval draws ensure screening at gamma exactly recovers green.
    u = np.clip(rng.random(len(green)), np.finfo(float).eps, 1 - np.finfo(float).eps)
    return np.where(green, gamma * u, gamma + (1 - gamma) * u)
