"""Cached segment sufficient statistics under a spike-and-Beta prior.

The likelihood is for an ordered binary sequence: no binomial coefficient.
Quadrature is split at the exceedance threshold, with Jacobi weights handling
Beta endpoint singularities. Segment counts permit reuse across documents.
"""

from functools import lru_cache

import numpy as np
from scipy.special import betaln, logsumexp, roots_jacobi


def prior_quadrature(config):
    a, b, c, k = config.a0, config.b0, config.phi_min, config.quadrature_nodes
    if c in (0, 1):
        z, w = roots_jacobi(k, b - 1, a - 1)
        phi = (z + 1) / 2
        logw = np.log(w) - (a + b - 1) * np.log(2) - betaln(a, b)
    else:
        zl, wl = roots_jacobi(k, 0, a - 1)
        zr, wr = roots_jacobi(k, b - 1, 0)
        left = c * (zl + 1) / 2
        right = c + (1 - c) * (zr + 1) / 2
        logleft = (np.log(wl) + a * np.log(c / 2)
                   + (b - 1) * np.log1p(-left) - betaln(a, b))
        logright = (np.log(wr) + b * np.log((1 - c) / 2)
                    + (a - 1) * np.log(right) - betaln(a, b))
        phi, logw = np.r_[left, right], np.r_[logleft, logright]
    logw -= logsumexp(logw)
    omega = config.omega
    return np.r_[0.0, phi], np.r_[
        np.log(omega) if omega else -np.inf,
        logw + (np.log1p(-omega) if omega < 1 else -np.inf),
    ]


class EvidenceTable:
    def __init__(self, config, max_length):
        if not isinstance(max_length, int) or max_length < 1:
            raise ValueError("max_length must be a positive integer")
        self.config, self.max_length = config, max_length
        phi, logprior = prior_quadrature(config)
        q = config.gamma + (1 - config.gamma) * phi
        logq, log1q = np.log(q), np.log1p(-q)
        shape = (max_length + 1, max_length + 1)
        self.log_m = np.full(shape, np.nan)
        self.mean = np.full(shape, np.nan)
        self.tail = np.full(shape, np.nan)
        tail = phi > config.phi_min
        for length in range(max_length + 1):
            successes = np.arange(length + 1)[:, None]
            logjoint = logprior + successes * logq + (length - successes) * log1q
            evidence = logsumexp(logjoint, axis=1)
            posterior = np.exp(logjoint - evidence[:, None])
            self.log_m[length, :length + 1] = evidence
            self.mean[length, :length + 1] = np.sum(posterior * phi, axis=1)
            self.tail[length, :length + 1] = np.clip(np.sum(posterior[:, tail], axis=1), 0, 1)


@lru_cache(maxsize=4)
def evidence_table(config, max_length):
    return EvidenceTable(config, max_length)
