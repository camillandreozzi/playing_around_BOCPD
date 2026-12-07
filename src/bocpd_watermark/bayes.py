"""Offline partition inference and causal run-length filtering."""

from dataclasses import dataclass, field

import numpy as np
from scipy.special import logsumexp

from .common import bayesian_fdr, green_array, intervals, probability
from .evidence import evidence_table


@dataclass(frozen=True)
class BayesianConfig:
    gamma: float = 0.5
    a0: float = 1.0
    b0: float = 1.0
    omega: float = 0.5
    hazard: float = 0.01
    phi_min: float = 0.05
    region_level: float = 0.05
    cp_level: float = 0.05
    quadrature_nodes: int = 64
    weight_clip: float = 1e-6

    def __post_init__(self):
        probability(self.gamma, "gamma", closed=False)
        probability(self.hazard, "hazard", closed=False)
        for name in ("omega", "phi_min", "region_level", "cp_level"):
            probability(getattr(self, name), name)
        if not all(np.isfinite(x) and x > 0 for x in (self.a0, self.b0)):
            raise ValueError("Beta parameters must be positive and finite")
        if not isinstance(self.quadrature_nodes, int) or self.quadrature_nodes < 2:
            raise ValueError("quadrature_nodes must be an integer >= 2")
        if not 0 < self.weight_clip < 0.5:
            raise ValueError("weight_clip must be in (0, 0.5)")


@dataclass
class DetectionResult:
    selected: np.ndarray
    phi_mean: np.ndarray
    watermark_probability: np.ndarray
    changepoint_probability: np.ndarray
    changepoints: np.ndarray
    diagnostics: dict = field(default_factory=dict)

    @property
    def intervals(self):
        return intervals(self.selected)


def _table(config, n, table):
    if table is None:
        return evidence_table(config, n)
    if table.config != config or table.max_length < n:
        raise ValueError("evidence table configuration or capacity does not match")
    return table


def detect_offline(green, config=None, *, table=None, diagnostics=False):
    """Exact partition recursion with quadrature-integrated segment evidence.

    A changepoint at s means a new segment begins at s. Position zero has no
    changepoint hypothesis and is represented by NaN in both detectors.
    """
    config = config or BayesianConfig()
    green = green_array(green)
    n = len(green)
    table = _table(config, n, table)
    starts, ends = np.triu_indices(n)
    lengths = ends - starts + 1
    prefix = np.r_[0, np.cumsum(green)]
    counts = prefix[ends + 1] - prefix[starts]
    log_weights = np.full((n, n), -np.inf)
    log_weights[starts, ends] = (
        table.log_m[lengths, counts] + (lengths - 1) * np.log1p(-config.hazard)
        + (starts > 0) * np.log(config.hazard)
    )
    forward, backward = np.full(n + 1, -np.inf), np.full(n + 1, -np.inf)
    forward[0], backward[n] = 0.0, 0.0
    for end in range(n):
        forward[end + 1] = logsumexp(forward[:end + 1] + log_weights[:end + 1, end])
    for start in range(n - 1, -1, -1):
        backward[start] = logsumexp(log_weights[start, start:] + backward[start + 1:])
    segment_prob = np.exp(forward[starts] + log_weights[starts, ends]
                          + backward[ends + 1] - forward[n])

    def coverage(values):
        changes = (np.bincount(starts, weights=values, minlength=n + 1)
                   - np.bincount(ends + 1, weights=values, minlength=n + 1))
        return np.cumsum(changes)[:n]

    phi_mean = np.clip(coverage(segment_prob * table.mean[lengths, counts]), 0, 1)
    wm = np.clip(coverage(segment_prob * table.tail[lengths, counts]), 0, 1)
    cp = np.clip(np.bincount(starts, weights=segment_prob, minlength=n), 0, 1)
    cp[0] = np.nan
    details = {"log_evidence": float(forward[n])}
    if diagnostics:
        matrix = np.zeros((n, n))
        matrix[starts, ends] = segment_prob
        upper = np.cumsum(np.cumsum(matrix, axis=0)[:, ::-1], axis=1)[:, ::-1]
        kernel = np.triu(upper) + np.triu(upper, 1).T
        details.update(segment_probability=matrix, kernel=np.clip(kernel, 0, 1),
                       coverage=coverage(segment_prob))
    return DetectionResult(
        bayesian_fdr(1 - wm, config.region_level), phi_mean, wm, cp,
        np.flatnonzero(bayesian_fdr(1 - cp[1:], config.cp_level)) + 1, details,
    )


class OnlineDetector:
    """Causal filter. Retains O(t) active states, with no pruning or revisions.

    An optional evidence table amortizes segment integration across documents.
    Without one, capacity grows geometrically as observations arrive. Evidence
    lookup storage is O(capacity²), separate from the O(t) filtering state.
    A callable hazard receives the previous run lengths as a NumPy vector.
    """

    def __init__(self, config=None, *, table=None, hazard=None):
        self.config = config or BayesianConfig()
        self.table = _table(self.config, 1, table) if table is not None else None
        self.hazard = hazard
        self.log_run = np.empty(0)
        self.counts = np.empty(0, dtype=int)
        self.t = 0

    def update(self, green, *, p_value=None, diagnostics=False):
        if np.ndim(green) != 0 or green not in (0, 1):
            raise ValueError("green must be a binary scalar")
        if p_value is not None:
            probability(p_value, "p_value")
        if self.table is None or self.table.max_length < self.t + 1:
            capacity = max(32, 2 * self.t)
            self.table = evidence_table(self.config, capacity)
        table, config = self.table, self.config
        prior_mean = table.mean[0, 0]
        if self.t == 0:
            predicted = prior_mean
            new_log_run = np.array([0.0])
            new_counts = np.array([int(green)])
        else:
            lengths = np.arange(1, self.t + 1)
            h = (np.full(self.t, config.hazard) if self.hazard is None
                 else np.broadcast_to(np.asarray(self.hazard(lengths), dtype=float), (self.t,)))
            if not np.all(np.isfinite(h)) or np.any((h < 0) | (h > 1)):
                raise ValueError("hazard must return probabilities in [0, 1]")
            predicted = np.sum(np.exp(self.log_run) * (
                (1 - h) * table.mean[lengths, self.counts] + h * prior_mean))
            counts = self.counts + int(green)
            predictive = table.log_m[lengths + 1, counts] - table.log_m[lengths, self.counts]
            with np.errstate(divide="ignore"):
                growth = self.log_run + np.log1p(-h) + predictive
                reset = logsumexp(self.log_run + np.log(h)) + table.log_m[1, int(green)]
            new_log_run = np.r_[reset, growth]
            new_log_run -= logsumexp(new_log_run)
            new_counts = np.r_[int(green), counts]
        self.t += 1
        self.log_run, self.counts = new_log_run, new_counts
        run = np.exp(new_log_run)
        lengths = np.arange(1, self.t + 1)
        mean = float(np.sum(run * table.mean[lengths, new_counts]))
        wm = float(np.clip(np.sum(run * table.tail[lengths, new_counts]), 0, 1))
        cp = float(run[0]) if self.t > 1 else np.nan
        clipped = np.clip(predicted, config.weight_clip, 1 - config.weight_clip)
        weight = float(clipped / (1 - clipped))
        result = {
            "phi_mean": mean, "watermark_probability": wm, "changepoint_probability": cp,
            "selected": wm >= 1 - config.region_level,
            "changepoint_selected": bool(cp >= 1 - config.cp_level),
            "predicted_phi": float(predicted), "weight": weight,
            "weighted_pvalue": float(p_value / weight) if p_value is not None else np.nan,
            "estimated_start": self.t - 1 - int(np.argmax(run)),
        }
        if diagnostics:
            result["run_length_probability"] = run.copy()
            result["kernel"] = np.cumsum(run[::-1])
        return result


def detect_online(green, config=None, *, table=None, p_values=None, diagnostics=False, hazard=None):
    config = config or BayesianConfig()
    green = green_array(green)
    table = _table(config, len(green), table)
    if p_values is not None:
        p_values = np.asarray(p_values, dtype=float)
        if p_values.shape != green.shape or not np.all(np.isfinite(p_values)) or np.any((p_values < 0) | (p_values > 1)):
            raise ValueError("p_values must match green indicators and lie in [0, 1]")
    detector = OnlineDetector(config, table=table, hazard=hazard)
    rows = [detector.update(int(value), p_value=None if p_values is None else p_values[t],
                            diagnostics=diagnostics) for t, value in enumerate(green)]
    def column(name):
        return np.asarray([row[name] for row in rows])
    details = {key: column(key) for key in ("predicted_phi", "weight", "weighted_pvalue", "estimated_start")}
    if diagnostics:
        n = len(green)
        for key in ("run_length_probability", "kernel"):
            matrix = np.zeros((n, n))
            for t, row in enumerate(rows):
                matrix[t, :t + 1] = row[key]
            details[key] = matrix
    return DetectionResult(column("selected"), column("phi_mean"), column("watermark_probability"),
                           column("changepoint_probability"), np.flatnonzero(column("changepoint_selected")), details)
