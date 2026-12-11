"""Posterior decision rules for token-level watermark attribution.

All rules act on the same posterior: marginal probabilities pi_i = P(Z_i = 1 | X)
and, for the expected-IoU rules, joint posterior draws of the mask Z. Nothing
here depends on how the watermark scores were modelled, so any model that
yields these two objects can reuse the rules.

Notation, for a decision d and latent Z: T = sum d Z, V = sum d (1 - Z),
U = sum (1 - d) Z, R = sum d.

=====  ==============================================  ===================================
Rule   Objective                                       Optimal or restricted decision
=====  ==============================================  ===================================
A      max E[T]                                        select every token
B      min E[V + U]                                    pi_i > 1/2
C      min E[c_FP V + c_FN U]                          pi_i > c_FP / (c_FP + c_FN)
D      max E[IoU]                                      best posterior-ranked prefix (incl. empty)
E      max E[T] s.t. BFDR <= q                         largest posterior-ranked prefix with BFDR <= q
F      max E[IoU] s.t. BFDR <= q                       best feasible posterior-ranked prefix
=====  ==============================================  ===================================

Posterior ranking sorts tokens by increasing posterior null probability 1 - pi_i,
with ties broken by position (stable sort), exactly as the existing
``common.bayesian_fdr``; rule E therefore reproduces the existing detector.
D and F optimise only over the n + 1 ranked prefixes, a restricted search that
is not guaranteed to find the global optimum over all 2^n masks. Among equal
expected IoU, the shortest prefix wins.

E[IoU] is estimated as the average IoU over joint draws, with IoU(empty, empty)
= 1. It is not E[T] / E[T + V + U], which is a different objective.
"""

from dataclasses import dataclass

import numpy as np

from .common import probability

FAMILIES = ("A", "B", "C", "D", "E", "F")
COST_RATIOS = (2.0, 4.0, 9.0, 19.0)
BFDR_LEVELS = (0.01, 0.025, 0.05, 0.10, 0.15, 0.20)


@dataclass(frozen=True)
class Rule:
    family: str
    parameter: float | None = None

    def __post_init__(self):
        if self.family not in FAMILIES:
            raise ValueError(f"unknown decision family {self.family!r}")
        needs = {"C": "cost ratio", "E": "BFDR level", "F": "BFDR level"}
        if self.family in needs and self.parameter is None:
            raise ValueError(f"rule {self.family} needs a {needs[self.family]}")
        if self.family not in needs and self.parameter is not None:
            raise ValueError(f"rule {self.family} takes no parameter")
        if self.family == "C" and not (np.isfinite(self.parameter) and self.parameter > 0):
            raise ValueError("cost ratio must be positive and finite")
        if self.family in ("E", "F"):
            probability(self.parameter, "BFDR level")

    @property
    def name(self):
        if self.family == "C":
            return f"C_cost{self.parameter:g}"
        if self.family in ("E", "F"):
            return f"{self.family}_q{self.parameter:g}"
        return self.family

    @property
    def uses_samples(self):
        return self.family in ("D", "F")


def default_rules(cost_ratios=COST_RATIOS, levels=BFDR_LEVELS):
    return ([Rule("A"), Rule("B")] + [Rule("C", float(r)) for r in cost_ratios] + [Rule("D")]
            + [Rule("E", float(q)) for q in levels] + [Rule("F", float(q)) for q in levels])


def cost_threshold(cost_ratio):
    """Posterior threshold c_FP / (c_FP + c_FN) for c_FP / c_FN = cost_ratio."""
    return cost_ratio / (1.0 + cost_ratio)


def _marginal(marginal):
    marginal = np.asarray(marginal, dtype=float)
    if marginal.ndim != 1 or marginal.size == 0:
        raise ValueError("marginal probabilities must be a nonempty vector")
    if not np.all(np.isfinite(marginal)) or np.any((marginal < 0) | (marginal > 1)):
        raise ValueError("marginal probabilities must lie in [0, 1]")
    return marginal


def posterior_order(marginal):
    """Token order by increasing null probability; ties keep position order."""
    return np.argsort(1 - _marginal(marginal), kind="stable")


def prefix_feasibility(marginal, order, level):
    """Boolean (n + 1,) vector: does prefix k satisfy BFDR <= level?

    BFDR(prefix k) = sum of the k smallest null probabilities / max(k, 1). The
    comparison is ``cumsum <= level * k``, the arithmetic of ``bayesian_fdr``.
    The empty prefix is always feasible.
    """
    probability(level, "level")
    nulls = 1 - _marginal(marginal)[order]
    k = np.arange(1, nulls.size + 1)
    return np.r_[True, np.cumsum(nulls) <= level * k]


def prefix_bfdr(marginal, order):
    nulls = 1 - _marginal(marginal)[order]
    return np.r_[0.0, np.cumsum(nulls) / np.arange(1, nulls.size + 1)]


def iou_matrix(selection_sizes, intersections, truth_sizes):
    """IoU with the IoU(empty, empty) = 1 convention, broadcasting over inputs."""
    union = selection_sizes + truth_sizes - intersections
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(union > 0, intersections / np.maximum(union, 1), 1.0)


def prefix_expected_iou(samples, order):
    """Monte Carlo E[IoU(prefix k, Z) | X] for k = 0..n from joint draws (S, n)."""
    samples = np.asarray(samples, dtype=bool)
    if samples.ndim != 2 or samples.shape[1] != len(order) or samples.shape[0] < 1:
        raise ValueError("samples must be an (S, n) array matching the ranking")
    ranked = samples[:, order]
    hits = np.concatenate([np.zeros((len(ranked), 1)), np.cumsum(ranked, axis=1, dtype=float)], axis=1)
    sizes = ranked.sum(axis=1, dtype=float)[:, None]
    k = np.arange(len(order) + 1, dtype=float)[None, :]
    return iou_matrix(k, hits, sizes).mean(axis=0)


def mask_expected_iou(mask, samples):
    """Monte Carlo E[IoU(mask, Z) | X] for one arbitrary mask."""
    mask, samples = np.asarray(mask, dtype=bool), np.asarray(samples, dtype=bool)
    hits = (samples & mask).sum(axis=1, dtype=float)
    return float(iou_matrix(float(mask.sum()), hits, samples.sum(axis=1, dtype=float)).mean())


def mask_bfdr(mask, marginal):
    mask = np.asarray(mask, dtype=bool)
    return float(np.sum(1 - _marginal(marginal)[mask]) / max(int(mask.sum()), 1))


@dataclass
class Decision:
    rule: Rule
    selected: np.ndarray
    expected_iou: float
    """Monte Carlo posterior E[IoU] of the chosen mask (NaN without samples)."""
    bfdr: float
    """Posterior BFDR of the chosen mask: sum (1 - pi) / max(R, 1)."""
    prefix_length: int | None
    """Chosen prefix length for ranked rules; None for threshold rules."""


class DecisionContext:
    """Shared, once-per-document quantities: ranking, BFDR path, E[IoU] path."""

    def __init__(self, marginal, samples=None):
        self.marginal = _marginal(marginal)
        self.order = posterior_order(self.marginal)
        self.samples = None if samples is None else np.asarray(samples, dtype=bool)
        if self.samples is not None and self.samples.shape[1] != self.marginal.size:
            raise ValueError("samples and marginal probabilities differ in length")
        self._eiou = None

    @property
    def n(self):
        return self.marginal.size

    @property
    def prefix_eiou(self):
        if self.samples is None:
            raise ValueError("expected-IoU rules need joint posterior samples")
        if self._eiou is None:
            self._eiou = prefix_expected_iou(self.samples, self.order)
        return self._eiou

    def prefix_mask(self, k):
        mask = np.zeros(self.n, dtype=bool)
        mask[self.order[:k]] = True
        return mask

    def decide(self, rule):
        prefix = None
        if rule.family == "A":
            selected = np.ones(self.n, dtype=bool)
        elif rule.family == "B":
            selected = self.marginal > 0.5
        elif rule.family == "C":
            selected = self.marginal > cost_threshold(rule.parameter)
        elif rule.family == "D":
            prefix = int(np.argmax(self.prefix_eiou))
        elif rule.family == "E":
            feasible = prefix_feasibility(self.marginal, self.order, rule.parameter)
            prefix = int(np.flatnonzero(feasible)[-1])
        else:
            feasible = prefix_feasibility(self.marginal, self.order, rule.parameter)
            prefix = int(np.argmax(np.where(feasible, self.prefix_eiou, -np.inf)))
        if prefix is not None:
            selected = self.prefix_mask(prefix)
        if prefix is not None and self.samples is not None:
            eiou = float(self.prefix_eiou[prefix])
        elif self.samples is not None:
            eiou = mask_expected_iou(selected, self.samples)
        else:
            eiou = np.nan
        return Decision(rule, selected, eiou, mask_bfdr(selected, self.marginal), prefix)


def decide_all(marginal, samples, rules):
    """Apply every rule to identical posterior information; returns {name: Decision}."""
    context = DecisionContext(marginal, samples)
    return {rule.name: context.decide(rule) for rule in rules}
