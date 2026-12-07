from dataclasses import replace
from itertools import product

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import beta

from bocpd_watermark import BayesianConfig, OnlineDetector, detect_offline, detect_online
from bocpd_watermark.evidence import evidence_table


def independent_segment(green, config):
    s, length = sum(green), len(green)
    def likelihood(phi):
        q = config.gamma + (1 - config.gamma) * phi
        return q ** s * (1 - q) ** (length - s)
    def integrand(phi):
        return likelihood(phi) * phi ** (config.a0 - 1) * (1 - phi) ** (config.b0 - 1) / beta(config.a0, config.b0)
    spike = config.omega * likelihood(0)
    evidence = spike + (1 - config.omega) * quad(integrand, 0, 1, epsabs=1e-13)[0]
    mean = (1 - config.omega) * quad(lambda x: x * integrand(x), 0, 1, epsabs=1e-13)[0] / evidence
    tail = (1 - config.omega) * quad(integrand, config.phi_min, 1, epsabs=1e-13)[0] / evidence
    return evidence, mean, tail


def enumerate_partitions(green, config):
    n = len(green)
    weights, segments = [], []
    for boundaries in product([False, True], repeat=n - 1):
        points = [0] + [i + 1 for i, value in enumerate(boundaries) if value] + [n]
        weight = config.hazard ** sum(boundaries) * (1 - config.hazard) ** (n - 1 - sum(boundaries))
        partition = []
        for start, end in zip(points[:-1], points[1:]):
            evidence, mean, tail = independent_segment(green[start:end], config)
            weight *= evidence
            partition.append((start, end, mean, tail))
        weights.append(weight)
        segments.append(partition)
    normalizer = sum(weights)
    wm, mean, cp, segment, kernel = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros((n, n)), np.zeros((n, n))
    for weight, partition in zip(weights, segments):
        probability = weight / normalizer
        for start, end, m, t in partition:
            mean[start:end] += probability * m
            wm[start:end] += probability * t
            cp[start] += probability
            segment[start, end - 1] += probability
            kernel[start:end, start:end] += probability
    return normalizer, mean, wm, cp, segment, kernel


@pytest.mark.parametrize("green", [[0], [1], [1, 0, 1, 1, 0], [0, 0, 0, 0], [1, 1, 1, 1]])
def test_offline_against_exhaustive_partitions(green):
    config = BayesianConfig(gamma=0.3, hazard=0.2, a0=2, b0=3, phi_min=0.2)
    exact = enumerate_partitions(green, config)
    actual = detect_offline(green, config, diagnostics=True)
    np.testing.assert_allclose(np.exp(actual.diagnostics["log_evidence"]), exact[0], rtol=1e-11)
    np.testing.assert_allclose(actual.phi_mean, exact[1], atol=1e-11)
    np.testing.assert_allclose(actual.watermark_probability, exact[2], atol=1e-11)
    np.testing.assert_allclose(actual.changepoint_probability[1:], exact[3][1:], atol=1e-11)
    np.testing.assert_allclose(actual.diagnostics["segment_probability"], exact[4], atol=1e-11)
    np.testing.assert_allclose(actual.diagnostics["kernel"], exact[5], atol=1e-11)
    np.testing.assert_allclose(actual.diagnostics["coverage"], 1, atol=1e-11)
    assert np.isnan(actual.changepoint_probability[0])


@pytest.mark.parametrize("a,b", [(1, 1), (0.4, 0.7), (2, 5)])
def test_quadrature_against_independent_integrals(a, b):
    config = BayesianConfig(a0=a, b0=b, phi_min=0.15, gamma=0.25)
    table = evidence_table(config, 12)
    for s in (0, 3, 9, 12):
        green = [1] * s + [0] * (12 - s)
        expected = independent_segment(green, config)
        np.testing.assert_allclose([np.exp(table.log_m[12, s]), table.mean[12, s], table.tail[12, s]], expected, rtol=1e-8, atol=1e-10)


def test_quadrature_convergence_long_segments():
    config = BayesianConfig()
    # Selected counts include both extreme tails and the null/signal transition.
    from bocpd_watermark.evidence import prior_quadrature
    from scipy.special import logsumexp
    values = []
    for nodes in (64, 128):
        phi, logprior = prior_quadrature(replace(config, quadrature_nodes=nodes))
        q = config.gamma + (1 - config.gamma) * phi
        statistics = []
        for successes in (0, 256, 512, 600, 900, 1024):
            joint = logprior + successes * np.log(q) + (1024 - successes) * np.log1p(-q)
            m = logsumexp(joint)
            w = np.exp(joint - m)
            statistics.append([m, np.sum(w * phi), np.sum(w[phi > config.phi_min])])
        values.append(statistics)
    np.testing.assert_allclose(values[0], values[1], rtol=1e-9, atol=1e-9)


def test_online_prefix_equivalence_and_kernel():
    green = np.random.default_rng(7).integers(0, 2, 24)
    config = BayesianConfig(hazard=0.1)
    online = detect_online(green, config, diagnostics=True)
    for end in range(1, len(green) + 1):
        offline = detect_offline(green[:end], config, diagnostics=True)
        np.testing.assert_allclose(online.phi_mean[end - 1], offline.phi_mean[-1], atol=1e-12)
        np.testing.assert_allclose(online.watermark_probability[end - 1], offline.watermark_probability[-1], atol=1e-12)
        if end > 1:
            np.testing.assert_allclose(online.changepoint_probability[end - 1], offline.changepoint_probability[-1], atol=1e-12)
        np.testing.assert_allclose(online.diagnostics["kernel"][end - 1, :end], offline.diagnostics["kernel"][-1], atol=1e-12)
    np.testing.assert_allclose(online.diagnostics["run_length_probability"].sum(axis=1), 1, atol=1e-12)


def test_causality_and_predictable_weights():
    left = detect_online([1, 0, 1, 1, 0, 0, 0])
    right = detect_online([1, 0, 1, 1, 1, 1, 1])
    np.testing.assert_array_equal(left.selected[:4], right.selected[:4])
    np.testing.assert_array_equal(left.watermark_probability[:4], right.watermark_probability[:4])
    # Weight at position 4 precedes its observation, which differs here.
    np.testing.assert_array_equal(left.diagnostics["weight"][:5], right.diagnostics["weight"][:5])


def test_custom_hazards_and_streaming_capacity():
    green = [1, 0] * 20
    stream = OnlineDetector(hazard=lambda r: np.zeros_like(r))
    for value in green:
        result = stream.update(value, diagnostics=True)
    assert result["run_length_probability"][-1] == 1
    assert result["estimated_start"] == 0
    resets = detect_online(green, hazard=lambda r: np.ones_like(r), diagnostics=True)
    np.testing.assert_allclose(resets.changepoint_probability[1:], 1)
    with pytest.raises(ValueError, match="hazard"):
        detect_online([1, 1], hazard=lambda r: 2)


@pytest.mark.parametrize("omega", [0, 1])
def test_spike_prior_endpoints(omega):
    result = detect_offline([1, 0, 0, 1], BayesianConfig(omega=omega))
    assert np.all(np.isfinite(result.phi_mean))
    if omega == 1:
        np.testing.assert_array_equal(result.phi_mean, 0)
        assert not result.selected.any()


@pytest.mark.parametrize("values", [[], [0, 2], [np.nan], [[0, 1]]])
def test_bad_inputs(values):
    with pytest.raises(ValueError):
        detect_offline(values)
    with pytest.raises(ValueError):
        detect_online(values)
