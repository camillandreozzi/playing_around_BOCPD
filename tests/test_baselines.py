from itertools import product
from pathlib import Path

import numpy as np
import pytest

from bocpd_watermark import AolConfig, WiserConfig, aligator_scores, detect_aol, detect_wiser
from bocpd_watermark.calibration import choose_candidate
from bocpd_watermark.wiser import block_max_threshold, refine_interval


def test_aligator_matches_released_cpp_fixture():
    # Compiled directly from authors' pinned C++ source, without the Python binding.
    ref = np.loadtxt(Path(__file__).parent / 'data/aligator_reference.csv', delimiter=',', skiprows=1)
    np.testing.assert_allclose(aligator_scores(ref[:, 0]), ref[:, 1], rtol=0, atol=1e-14)
    np.testing.assert_allclose(aligator_scores(ref[:, 0], reverse=True), ref[:, 2], rtol=0, atol=1e-14)


def test_aol_circular_alignment_matches_explicit_author_wrapper():
    green = np.random.default_rng(4).integers(0, 2, 128)
    rotations, rotated, step = [], green.copy(), len(green) // 30
    for shift in range(0, len(green), step):
        f, b = aligator_scores(rotated), aligator_scores(rotated, reverse=True)
        valid = np.isfinite(f).astype(int) + np.isfinite(b)
        avg = np.divide(np.nan_to_num(f) + np.nan_to_num(b), valid,
                        out=np.full(len(green), np.nan), where=valid > 0)
        rotations.append(np.roll(avg, shift))
        rotated = np.roll(rotated, -step)
    result = detect_aol(green)
    np.testing.assert_allclose(result.scores, np.nanmean(rotations, axis=0), atol=1e-14)
    assert np.all(result.coverage > 0)
    np.testing.assert_array_equal(result.selected, result.scores > 0.65)


def test_aligator_forecast_does_not_use_current_or_future_values():
    first = np.zeros(128, dtype=int)
    second = first.copy()
    second[65:] = 1
    np.testing.assert_allclose(aligator_scores(first)[:66], aligator_scores(second)[:66], equal_nan=True)


@pytest.mark.parametrize('n', [1, 2, 16, 31, 32])
def test_aol_short_documents_abstain_without_undefined_scores(n):
    result = detect_aol(np.ones(n))
    assert np.isfinite(result.scores).all()
    assert not result.selected.any()


def test_baseline_constant_data_and_reproducibility():
    assert not detect_wiser(np.zeros(256)).selected.any()
    np.testing.assert_array_equal(detect_wiser(np.ones(256)).intervals, [[0, 256]])
    assert not detect_aol(np.zeros(256)).selected.any()
    assert detect_aol(np.ones(256)).selected.all()
    values = np.random.default_rng(6).integers(0, 2, 256)
    np.testing.assert_array_equal(detect_aol(values).scores, detect_aol(values).scores)
    for config in (WiserConfig(screen_level=0.99), WiserConfig(block_factor=0.5)):
        result = detect_wiser(values, config=config)
        assert result.selected.shape == values.shape


def test_wiser_exact_max_quantile_with_partial_block():
    n, b, gamma, alpha = 5, 2, 0.3, 0.2
    threshold = block_max_threshold(n, b, gamma, alpha)
    def tail(q):
        total = 0.0
        for values in product([0, 1], repeat=n):
            if max(sum(values[start:start+b]) for start in range(0, n, b)) > q:
                total += gamma**sum(values) * (1-gamma)**(n-sum(values))
        return total
    assert tail(threshold) <= alpha
    if threshold > 0:
        assert tail(threshold - 1) > alpha


def test_wiser_refinement_matches_exhaustive_objective():
    centered = np.array([-0.3, -0.3, 0.7, 0.7, -0.3, 0.7, -0.3, -0.3])
    choices = [(s, t) for s in range(5) for t in range(4, 9) if s < t]
    expected = max(choices, key=lambda pair: sum(centered[pair[0]:pair[1]]))
    assert refine_interval(centered, (0, 4), (4, 8)) == expected


def test_wiser_recovers_two_clear_runs_and_terminal_run():
    # n=324 gives complete blocks of length 18, including the terminal run.
    green = np.r_[np.zeros(64), np.ones(96), np.zeros(64), np.ones(100)]
    result = detect_wiser(green)
    np.testing.assert_array_equal(result.intervals, [[64, 160], [224, 324]])


def test_calibration_prefers_best_feasible_not_best_unconstrained():
    records = [
        {'candidate': 0, 'signal_iou': 0, 'signal_fdr': 0, 'null_fdr': 0},
        {'candidate': 1, 'signal_iou': 0.9, 'signal_fdr': 0.1, 'null_fdr': 0},
        {'candidate': 2, 'signal_iou': 0.6, 'signal_fdr': 0.02, 'null_fdr': 0.04},
        {'candidate': 3, 'signal_iou': 0.8, 'signal_fdr': 0.02, 'null_fdr': 0.2},
    ]
    assert choose_candidate(records, 0.05)['candidate'] == 2
    assert choose_candidate(records, 0.01)['candidate'] == 0


@pytest.mark.parametrize('values', [[], [0, 2], [np.nan], [[0, 1]]])
def test_bad_baseline_inputs(values):
    with pytest.raises(ValueError):
        detect_aol(values)
    with pytest.raises(ValueError):
        detect_wiser(values)


def test_baseline_parameter_validation():
    with pytest.raises(ValueError):
        AolConfig(circular_starts=0)
    with pytest.raises(ValueError):
        WiserConfig(rho=1)
