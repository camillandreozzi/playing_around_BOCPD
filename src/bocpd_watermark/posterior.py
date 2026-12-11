"""Joint posterior segmentations and global evidence from the offline model.

Nothing here changes the model or its recursions. Every quantity is derived from
``detect_offline`` (its log evidence and its diagnostic segment-probability
matrix) and from the cached segment evidence table.

Backward sampling uses the product-partition structure: given that a segment
ends at e, the segmentation of [0, e] is independent of everything to the right,
and P(start = s | a segment ends at e, X) = P(segment [s, e] | X) / P(a segment
ends at e | X). Each sampled segment then receives its latent state
Z = 1{phi > phi_min} from its exact conditional posterior, ``table.tail``. Draws
are therefore exact samples from the model's joint posterior over the token
mask, not independent Bernoulli draws from the marginals.
"""

from dataclasses import dataclass, field

import numpy as np

from .bayes import detect_offline
from .common import green_array
from .evidence import evidence_table


@dataclass
class Posterior:
    """Everything a decision rule may use about one document."""

    marginal: np.ndarray
    """pi_i = P(Z_i = 1 | X): the offline ``watermark_probability``."""
    samples: np.ndarray | None
    """(S, n) boolean joint posterior draws of Z, or None."""
    log_evidence: float
    log_bayes_factor: float
    """log P(X | model) - log P(X | gamma everywhere)."""
    baseline_selected: np.ndarray | None = None
    """The existing detector's mask, ``bayesian_fdr(1 - pi, region_level)``."""
    diagnostics: dict = field(default_factory=dict)

    @property
    def n(self):
        return len(self.marginal)


def null_log_likelihood(green, gamma):
    """Ordered-sequence log likelihood with green probability gamma everywhere."""
    green = green_array(green)
    g = int(green.sum())
    return g * np.log(gamma) + (len(green) - g) * np.log1p(-gamma)


def log_bayes_factor(green, gamma, log_evidence):
    return float(log_evidence - null_log_likelihood(green, gamma))


def backward_cdf(segment_probability):
    """Column-wise conditional CDF over segment starts given the segment end.

    Column e holds P(start <= s | a segment ends at e, X) for s = 0..n-1; the
    diagonal is exactly 1 for reachable ends. Unreachable ends (zero column) are
    NaN and are never visited by the sampler.
    """
    matrix = np.triu(np.asarray(segment_probability, dtype=float))
    cdf = np.cumsum(matrix, axis=0)
    totals = np.diagonal(cdf).copy()
    with np.errstate(invalid="ignore", divide="ignore"):
        cdf = cdf / totals[None, :]
    return cdf, totals


def sample_masks(green, segment_probability, tail, size, rng, *, return_segments=False):
    """Exact joint posterior draws of the token mask by backward sampling.

    ``tail[length, count]`` is P(phi > phi_min | segment with ``count`` greens).
    Draws are vectorised across chains; randomness is consumed in a fixed order,
    so a seeded generator gives reproducible samples.
    """
    green = green_array(green)
    n = len(green)
    if not isinstance(size, (int, np.integer)) or size < 1:
        raise ValueError("size must be a positive integer")
    cdf, totals = backward_cdf(segment_probability)
    if cdf.shape != (n, n):
        raise ValueError("segment probability matrix does not match the sequence")
    prefix = np.r_[0, np.cumsum(green)]
    ends = np.full(size, n - 1)
    active = np.ones(size, dtype=bool)
    delta = np.zeros((size, n + 1), dtype=np.int32)
    segments = [] if return_segments else None
    while active.any():
        chains = np.flatnonzero(active)
        e = ends[chains]
        if np.any(~(totals[e] > 0)):
            raise RuntimeError("backward sampler reached an end with zero posterior probability")
        u = rng.random(chains.size)
        # Smallest s with CDF(s) > u; zero-probability starts are never chosen.
        starts = np.sum(cdf[:, e] <= u[None, :], axis=0)
        starts = np.minimum(starts, e)
        lengths = e - starts + 1
        counts = prefix[e + 1] - prefix[starts]
        labels = rng.random(chains.size) < tail[lengths, counts]
        np.add.at(delta, (chains, starts), labels.astype(np.int32))
        np.add.at(delta, (chains, e + 1), -labels.astype(np.int32))
        if return_segments:
            segments.append(np.column_stack((chains, starts, e, labels)))
        ends[chains] = starts - 1
        active[chains] = starts > 0
    masks = np.cumsum(delta[:, :n], axis=1) > 0
    if return_segments:
        return masks, np.concatenate(segments)
    return masks


def posterior(green, config, *, table=None, samples=0, rng=None):
    """Run the unchanged offline detector once and derive all decision inputs."""
    green = green_array(green)
    n = len(green)
    table = table if table is not None else evidence_table(config, n)
    result = detect_offline(green, config, table=table, diagnostics=samples > 0)
    log_evidence = result.diagnostics["log_evidence"]
    draws = None
    if samples > 0:
        if rng is None:
            raise ValueError("a seeded generator is required for posterior samples")
        draws = sample_masks(green, result.diagnostics["segment_probability"], table.tail, samples, rng)
    return Posterior(
        marginal=np.asarray(result.watermark_probability, dtype=float),
        samples=draws,
        log_evidence=float(log_evidence),
        log_bayes_factor=log_bayes_factor(green, config.gamma, log_evidence),
        baseline_selected=np.asarray(result.selected, dtype=bool),
        diagnostics={"changepoint_probability": result.changepoint_probability},
    )


def all_masks(n):
    """Every binary mask of length n as a (2**n, n) boolean array; position 0 is the MSB."""
    if n > 16:
        raise ValueError("exhaustive enumeration is limited to n <= 16")
    codes = np.arange(2 ** n)
    return ((codes[:, None] >> np.arange(n - 1, -1, -1)) & 1).astype(bool)


def exact_joint(green, config, *, table=None):
    """Exact joint posterior P(Z = z | X) for every z, for small documents.

    Uses the same backward decomposition as ``sample_masks``: P(z) is a sum over
    segmentations of the product of backward conditionals and segment label
    probabilities, computed by a forward recursion over segment ends. Returns
    (masks, probabilities, marginal).
    """
    green = green_array(green)
    n = len(green)
    table = table if table is not None else evidence_table(config, n)
    result = detect_offline(green, config, table=table, diagnostics=True)
    matrix = np.triu(result.diagnostics["segment_probability"])
    totals = matrix.sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        conditional = np.where(totals[None, :] > 0, matrix / totals[None, :], 0.0)
    masks = all_masks(n)
    prefix = np.r_[0, np.cumsum(green)]
    mask_prefix = np.concatenate([np.zeros((len(masks), 1), dtype=int), np.cumsum(masks, axis=1)], axis=1)
    g = np.zeros((len(masks), n + 1))
    g[:, 0] = 1.0
    for e in range(n):
        acc = np.zeros(len(masks))
        for s in range(e + 1):
            c = conditional[s, e]
            if c == 0:
                continue
            length = e - s + 1
            ones = mask_prefix[:, e + 1] - mask_prefix[:, s]
            t = table.tail[length, prefix[e + 1] - prefix[s]]
            acc += c * g[:, s] * np.where(ones == length, t, np.where(ones == 0, 1 - t, 0.0))
        g[:, e + 1] = acc
    return masks, g[:, n], np.asarray(result.watermark_probability, dtype=float)
