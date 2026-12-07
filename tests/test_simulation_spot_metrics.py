import numpy as np
import pytest
from scipy.stats import kstest

from bocpd_watermark import SimulationConfig, simulate, randomized_pvalues, SpotConfig
from bocpd_watermark.common import bayesian_fdr, intervals
from bocpd_watermark.metrics import mask_metrics, onset_delays
from bocpd_watermark.simulation import deterministic_seed
from bocpd_watermark.spot import spot_from_pvalues


def test_simulator_frequencies_and_reproducibility():
    config = SimulationConfig(n=100000, layout="full", prevalence=0.6, delta=1.5)
    first = simulate(config, np.random.default_rng(123))
    second = simulate(config, np.random.default_rng(123))
    np.testing.assert_array_equal(first.green, second.green)
    assert abs(first.theta.mean() - 0.6) < 0.005
    assert abs(first.green[first.theta].mean() - first.q1) < 0.01
    assert abs(first.green[~first.theta].mean() - config.gamma) < 0.01
    np.testing.assert_allclose(first.phi, 0.6 * (first.q1 - 0.5) / 0.5)
    assert deterministic_seed(42, "x") == deterministic_seed(42, "x")
    assert deterministic_seed(42, "x") != deterministic_seed(42, "y")


@pytest.mark.parametrize("gamma", [0.25, 0.5, 0.75])
def test_randomized_null_calibration_and_screening(gamma):
    rng = np.random.default_rng(99)
    green = rng.random(60000) < gamma
    p = randomized_pvalues(green, gamma, rng)
    assert kstest(p, "uniform").statistic < 0.008
    np.testing.assert_array_equal(p <= gamma, green)


def test_region_truth_is_not_realized_tokens():
    config = SimulationConfig(n=256, layout="single", prevalence=0.25, delta=0)
    sample = simulate(config, np.random.default_rng(5))
    assert sample.region_mask.sum() == 128
    assert sample.theta.sum() < 128
    assert not sample.phi.any()  # Regions remain truth even when evidence vanishes.


def test_spot_scan_against_scalar_reference():
    p = np.r_[np.linspace(0.0001, 0.003, 30), np.linspace(0.2, 0.99, 70)]
    config = SpotConfig(level=0.1)
    result = spot_from_pvalues(p, config)
    eps = np.clip((np.mean(p < 0.15) - 0.15) / 0.85, 0, 1)
    n = len(p)
    grid = np.linspace(0.005, 0.98, max(20, int(np.ceil(3.5 * np.log(n) ** 1.5))))
    chosen, fallback = grid[-1], True
    for u in grid:
        surrogate = (1 - eps) * n ** (-u) / max(np.mean(p < n ** (-u)), 1 / n)
        if surrogate <= 0.1:
            chosen, fallback = u, False
            break
    assert result.u == chosen
    assert result.fallback == fallback
    np.testing.assert_array_equal(result.selected, p < n ** (-chosen))


def test_spot_fallback_and_strict_ties():
    result = spot_from_pvalues(np.full(100, 0.5))
    assert result.fallback
    assert not result.selected.any()
    threshold = 100 ** (-0.98)
    p = np.r_[threshold, np.full(99, 0.8)]
    result = spot_from_pvalues(p)
    assert result.fallback
    assert not result.selected[0]
    oracle = spot_from_pvalues(p, oracle_fraction=1)
    assert not oracle.fallback
    assert oracle.fraction_estimate == 1
    with pytest.raises(ValueError):
        spot_from_pvalues([0.1])


def test_metrics_empty_sets_and_fdr_distinction():
    empty = mask_metrics([0, 0], [0, 0])
    assert empty["iou"] == 1 and empty["fdp"] == 0 and np.isnan(empty["recall"])
    assert mask_metrics([1, 0], [0, 0])["fdp"] == 1
    a = mask_metrics([1, 0], [0, 0])
    b = mask_metrics([1, 1], [1, 1])
    assert (a["fdp"] + b["fdp"]) / 2 == 0.5
    assert (a["fp"] + b["fp"]) / (a["discoveries"] + b["discoveries"]) == 1 / 3


def test_selection_intervals_and_delays():
    mask = bayesian_fdr([0.01, 0.09, 0.9], 0.05)
    np.testing.assert_array_equal(mask, [1, 1, 0])
    np.testing.assert_array_equal(intervals([0, 1, 1, 0, 1]), [[1, 3], [4, 5]])
    assert intervals([]).shape == (0, 2)
    delays = onset_delays([0, 0, 1, 0, 0, 0], [0, 1, 1, 0, 1, 1])
    assert delays[0] == 1 and np.isnan(delays[1])
    with pytest.raises(ValueError):
        bayesian_fdr([np.nan], 0.05)
