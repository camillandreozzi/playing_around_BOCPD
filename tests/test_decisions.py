from itertools import product

import numpy as np
import pytest

from bocpd_watermark.common import bayesian_fdr
from bocpd_watermark.decisions import (
    BFDR_LEVELS, DecisionContext, Rule, cost_threshold, decide_all, default_rules, mask_bfdr,
    mask_expected_iou, posterior_order, prefix_expected_iou, prefix_feasibility,
)


def brute_iou(mask, z):
    union = np.sum(mask | z)
    return 1.0 if union == 0 else np.sum(mask & z) / union


def test_rule_validation_and_names():
    with pytest.raises(ValueError):
        Rule("C")
    with pytest.raises(ValueError):
        Rule("E", 1.5)
    with pytest.raises(ValueError):
        Rule("D", 0.1)
    with pytest.raises(ValueError):
        Rule("G")
    names = [r.name for r in default_rules()]
    assert len(names) == len(set(names)) == 19
    assert names[:2] == ["A", "B"] and "F_q0.05" in names and "C_cost19" in names


@pytest.mark.parametrize("ratio,threshold", [(1, 0.5), (2, 2 / 3), (4, 0.8), (9, 0.9), (19, 0.95)])
def test_cost_thresholds_are_strict(ratio, threshold):
    assert np.isclose(cost_threshold(ratio), threshold)
    marginal = np.array([threshold, np.nextafter(threshold, 1), np.nextafter(threshold, 0)])
    selected = DecisionContext(marginal).decide(Rule("C", float(ratio))).selected
    assert selected.tolist() == [False, True, False]


@pytest.mark.parametrize("cost_fp,cost_fn", [(1, 1), (2, 1), (9, 1), (1, 3)])
def test_threshold_rules_minimise_expected_loss_by_enumeration(cost_fp, cost_fn):
    rng = np.random.default_rng(1)
    marginal = rng.random(8)
    losses = []
    for bits in product([False, True], repeat=8):
        d = np.array(bits)
        losses.append(np.sum(cost_fp * d * (1 - marginal) + cost_fn * (~d) * marginal))
    best = np.array(list(product([False, True], repeat=8)))[int(np.argmin(losses))]
    rule = Rule("B") if cost_fp == cost_fn else Rule("C", cost_fp / cost_fn)
    np.testing.assert_array_equal(DecisionContext(marginal).decide(rule).selected, best)


def test_all_positive_baseline():
    marginal = np.array([0.0, 0.2, 1.0])
    assert DecisionContext(marginal).decide(Rule("A")).selected.all()


def test_empty_predictions_when_posterior_has_no_signal():
    marginal = np.zeros(6)
    samples = np.zeros((10, 6), dtype=bool)
    decisions = decide_all(marginal, samples, [r for r in default_rules() if r.family != "A"])
    for decision in decisions.values():
        assert not decision.selected.any()
        assert decision.bfdr == 0.0
    assert decisions["D"].prefix_length == 0 and decisions["D"].expected_iou == 1.0
    assert decisions["F_q0.05"].expected_iou == 1.0


def test_extreme_certain_posterior_selects_everything():
    marginal = np.ones(5)
    samples = np.ones((7, 5), dtype=bool)
    decisions = decide_all(marginal, samples, default_rules())
    for name, decision in decisions.items():
        assert decision.selected.all(), name
    assert decisions["D"].expected_iou == 1.0 and decisions["E_q0.01"].bfdr == 0.0


def test_mixed_extremes_select_exactly_the_certain_tokens():
    marginal = np.array([1.0, 0.0, 1.0, 0.0])
    samples = np.tile(marginal.astype(bool), (4, 1))
    decisions = decide_all(marginal, samples, default_rules())
    for name in ("B", "C_cost19", "D", "E_q0.01", "F_q0.2"):
        assert decisions[name].selected.tolist() == [True, False, True, False], name


def test_ties_are_broken_by_position_deterministically():
    marginal = np.array([0.9, 0.95, 0.9, 0.9, 0.95])
    np.testing.assert_array_equal(posterior_order(marginal), [1, 4, 0, 2, 3])
    # Null probabilities are 0.05, 0.05, 0.1, 0.1, 0.1. The running mean stays
    # 0.05 for two tokens, so at q = 0.06 the first tied 0.1 token (position 0)
    # makes it 0.0667 and fails; at q = 0.07 exactly one of the 0.1 ties enters.
    assert DecisionContext(marginal).decide(Rule("E", 0.06)).selected.tolist() == [False, True, False, False, True]
    assert DecisionContext(marginal).decide(Rule("E", 0.07)).selected.tolist() == [True, True, False, False, True]


def test_expected_iou_ties_choose_the_shortest_prefix():
    # Perfectly correlated tokens: E[IoU] is 0.5 for both the empty set and both tokens.
    samples = np.array([[True, True], [False, False]])
    decision = DecisionContext(np.array([0.5, 0.5]), samples).decide(Rule("D"))
    assert decision.prefix_length == 0 and decision.expected_iou == 0.5


def test_joint_dependence_changes_the_expected_iou_decision():
    marginal = np.array([0.5, 0.5])
    correlated = np.array([[True, True], [False, False]])
    anticorrelated = np.array([[True, False], [False, True]])
    assert not DecisionContext(marginal, correlated).decide(Rule("D")).selected.any()
    assert DecisionContext(marginal, anticorrelated).decide(Rule("D")).selected.tolist() == [True, False]


def test_prefix_expected_iou_matches_direct_average():
    rng = np.random.default_rng(3)
    samples = rng.random((50, 7)) < np.linspace(0.05, 0.95, 7)
    samples[:5] = False  # some empty draws exercise IoU(empty, empty)
    marginal = samples.mean(axis=0)
    order = posterior_order(marginal)
    curve = prefix_expected_iou(samples, order)
    for k in range(8):
        mask = np.zeros(7, dtype=bool)
        mask[order[:k]] = True
        direct = np.mean([brute_iou(mask, z) for z in samples])
        assert np.isclose(curve[k], direct)
        assert np.isclose(mask_expected_iou(mask, samples), direct)


def test_expected_iou_is_not_ratio_of_expectations():
    samples = np.array([[False, False], [True, True]])
    mask = np.array([True, False])
    expected_iou = mask_expected_iou(mask, samples)
    hits = (samples & mask).sum(axis=1)
    ratio = hits.mean() / (mask.sum() + samples.sum(axis=1) - hits).mean()
    assert np.isclose(expected_iou, (0 + 0.5) / 2) and np.isclose(ratio, 1 / 3)
    # The empty prediction scores 1 on empty draws: E[IoU] = 0.5, while E[T]/E[union] = 0.
    assert np.isclose(mask_expected_iou(np.zeros(2, dtype=bool), samples), 0.5)


@pytest.mark.parametrize("seed", range(20))
def test_bfdr_rule_reproduces_existing_detector(seed):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(1, 40))
    marginal = rng.choice([0.0, 0.3, 0.5, 0.9, 0.99, 1.0], n) if seed % 2 else rng.random(n) ** 0.3
    for q in BFDR_LEVELS + (0.0, 0.5, 1.0):
        expected = bayesian_fdr(1 - marginal, q)
        np.testing.assert_array_equal(DecisionContext(marginal).decide(Rule("E", q)).selected, expected)


@pytest.mark.parametrize("seed", range(20))
def test_bfdr_feasibility_and_constrained_iou(seed):
    rng = np.random.default_rng(100 + seed)
    n = 15
    samples = rng.random((64, n)) < rng.random(n)
    marginal = samples.mean(axis=0)
    context = DecisionContext(marginal, samples)
    for q in BFDR_LEVELS:
        e, f = context.decide(Rule("E", q)), context.decide(Rule("F", q))
        feasible = prefix_feasibility(marginal, context.order, q)
        assert e.bfdr <= q + 1e-12 and f.bfdr <= q + 1e-12
        assert np.isclose(e.bfdr, mask_bfdr(e.selected, marginal))
        # E is the largest feasible prefix; F is a feasible prefix no longer than E.
        assert not feasible[e.prefix_length + 1:].any()
        assert f.prefix_length <= e.prefix_length and feasible[f.prefix_length]
        assert f.expected_iou >= np.max(context.prefix_eiou[feasible]) - 1e-12
        assert not (f.selected & ~e.selected).any()
    d = context.decide(Rule("D"))
    assert d.expected_iou >= context.decide(Rule("F", 0.2)).expected_iou - 1e-12


def test_constraint_can_bind_and_shrink_expected_iou_selection():
    # Token 0 is certain; token 1 has pi = 0.6, which E[IoU] wants but BFDR <= 0.1 forbids.
    samples = np.array([[True, True]] * 6 + [[True, False]] * 4)
    context = DecisionContext(samples.mean(axis=0), samples)
    assert context.decide(Rule("D")).selected.tolist() == [True, True]
    assert context.decide(Rule("F", 0.1)).selected.tolist() == [True, False]
    assert context.decide(Rule("F", 0.2)).selected.tolist() == [True, True]


def test_input_validation():
    with pytest.raises(ValueError):
        DecisionContext(np.array([0.5, 1.2]))
    with pytest.raises(ValueError):
        DecisionContext(np.array([0.5, 0.5])).decide(Rule("D"))
    with pytest.raises(ValueError):
        DecisionContext(np.array([0.5, 0.5]), np.zeros((3, 4), dtype=bool))
