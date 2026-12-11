from itertools import product

import numpy as np
import pytest

from bocpd_watermark import BayesianConfig, detect_offline
from bocpd_watermark.common import bayesian_fdr
from bocpd_watermark.evidence import evidence_table
from bocpd_watermark.posterior import (
    all_masks, exact_joint, log_bayes_factor, null_log_likelihood, posterior, sample_masks,
)


def brute_force_joint(green, config):
    """P(Z = z | X) by enumerating partitions and segment labels from the evidence table."""
    green = np.asarray(green)
    n = len(green)
    table = evidence_table(config, n)
    masks = all_masks(n)
    probs = np.zeros(len(masks))
    total = 0.0
    for boundaries in product([False, True], repeat=n - 1):
        points = [0] + [i + 1 for i, b in enumerate(boundaries) if b] + [n]
        weight = config.hazard ** sum(boundaries) * (1 - config.hazard) ** (n - 1 - sum(boundaries))
        label_prob = np.ones(len(masks))
        for s, e in zip(points[:-1], points[1:]):
            length, count = e - s, int(green[s:e].sum())
            weight *= np.exp(table.log_m[length, count])
            tail = table.tail[length, count]
            seg = masks[:, s:e]
            label_prob *= np.where(seg.all(axis=1), tail, np.where(~seg.any(axis=1), 1 - tail, 0.0))
        probs += weight * label_prob
        total += weight
    return masks, probs / total


CONFIG = BayesianConfig(gamma=0.3, hazard=0.2, a0=2, b0=3, phi_min=0.2)


@pytest.mark.parametrize("green", [[1], [0, 1], [1, 0, 1, 1, 0], [0, 0, 0, 0], [1, 1, 1, 1, 0, 1]])
def test_exact_joint_matches_brute_force(green):
    masks, exact, marginal = exact_joint(green, CONFIG)
    _, brute = brute_force_joint(green, CONFIG)
    np.testing.assert_allclose(exact, brute, atol=1e-12)
    assert np.isclose(exact.sum(), 1)
    np.testing.assert_allclose(exact @ masks, marginal, atol=1e-11)


@pytest.mark.parametrize("green", [[1, 0, 1, 1, 0], [0, 1, 1, 1, 1, 0]])
def test_backward_samples_follow_the_exact_joint(green):
    _, exact, _ = exact_joint(green, CONFIG)
    result = detect_offline(green, CONFIG, diagnostics=True)
    draws = sample_masks(green, result.diagnostics["segment_probability"], evidence_table(CONFIG, len(green)).tail,
                         200_000, np.random.default_rng(11))
    codes = draws @ (1 << np.arange(len(green) - 1, -1, -1))
    empirical = np.bincount(codes, minlength=len(exact)) / len(draws)
    assert 0.5 * np.abs(empirical - exact).sum() < 0.006


def test_sample_marginals_match_posterior_on_a_longer_document():
    rng = np.random.default_rng(5)
    config = BayesianConfig(gamma=0.25)
    green = np.r_[rng.random(60) < 0.25, rng.random(40) < 0.65, rng.random(60) < 0.25].astype(int)
    post = posterior(green, config, samples=20_000, rng=np.random.default_rng(6))
    assert post.samples.shape == (20_000, 160)
    assert np.max(np.abs(post.samples.mean(axis=0) - post.marginal)) < 0.02
    # Draws are piecewise constant masks, not independent token coins.
    flips = np.abs(np.diff(post.samples.astype(int), axis=1)).sum(axis=1)
    assert np.median(flips) <= 4


def test_sampler_is_reproducible_and_baseline_is_unchanged():
    rng = np.random.default_rng(9)
    green = (rng.random(80) < 0.5).astype(int)
    config = BayesianConfig()
    a = posterior(green, config, samples=64, rng=np.random.default_rng(1))
    b = posterior(green, config, samples=64, rng=np.random.default_rng(1))
    np.testing.assert_array_equal(a.samples, b.samples)
    reference = detect_offline(green, config)
    np.testing.assert_array_equal(a.marginal, reference.watermark_probability)
    np.testing.assert_array_equal(a.baseline_selected, reference.selected)
    np.testing.assert_array_equal(a.baseline_selected, bayesian_fdr(1 - a.marginal, config.region_level))


def test_bayes_factor_definition_and_spike_only_prior():
    green = np.array([1, 0, 1, 1, 0, 1])
    config = BayesianConfig(gamma=0.4)
    post = posterior(green, config)
    assert np.isclose(post.log_bayes_factor, post.log_evidence - null_log_likelihood(green, 0.4))
    # With all prior mass on phi = 0 the model is the null: log BF = 0 for any data.
    null_model = BayesianConfig(gamma=0.4, omega=1.0)
    assert np.isclose(posterior(green, null_model).log_bayes_factor, 0.0, atol=1e-12)
    assert np.isclose(log_bayes_factor(green, 0.4, null_log_likelihood(green, 0.4)), 0.0)


def test_sampler_requires_seed_and_valid_size():
    with pytest.raises(ValueError):
        posterior([1, 0, 1], BayesianConfig(), samples=4)
    result = detect_offline([1, 0, 1], BayesianConfig(), diagnostics=True)
    with pytest.raises(ValueError):
        sample_masks([1, 0, 1], result.diagnostics["segment_probability"],
                     evidence_table(BayesianConfig(), 3).tail, 0, np.random.default_rng(0))
