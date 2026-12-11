import json

import numpy as np
import pandas as pd
import pytest

from bocpd_watermark import BayesianConfig
from bocpd_watermark.common import intervals
from bocpd_watermark.decision_study import (
    Q_GRID, _frontier, boundary_match, choose_wiser, gate_threshold, mask_rows, run_decision_study,
    synthetic_mask,
)
from bocpd_watermark.decisions import DecisionContext, Rule
from bocpd_watermark.posterior import posterior
from bocpd_watermark.wiser import WiserConfig


@pytest.mark.parametrize("proportion,segments", [(0.1, 1), (0.1, 3), (0.4, 1), (0.4, 3)])
def test_synthetic_segments_are_separated_and_sized(proportion, segments):
    starts = set()
    for seed in range(50):
        mask = synthetic_mask(400, proportion, segments, 10, np.random.default_rng(seed))
        spans = intervals(mask)
        assert mask.sum() == round(proportion * 400) and len(spans) == segments
        lengths = spans[:, 1] - spans[:, 0]
        assert lengths.max() - lengths.min() <= 1
        assert np.all(spans[1:, 0] - spans[:-1, 1] >= 10)
        starts.add(int(spans[0, 0]))
    assert len(starts) > 10  # positions are randomised
    with pytest.raises(ValueError):
        synthetic_mask(20, 0.9, 3, 10, np.random.default_rng(0))


@pytest.mark.parametrize("size", [19, 99, 4000])
@pytest.mark.parametrize("alpha", [0.01, 0.05])
def test_gate_threshold_uses_the_conformal_count(size, alpha):
    stats = np.random.default_rng(size).normal(size=size)
    threshold = gate_threshold(stats, alpha)
    allowed = int(np.floor(alpha * (size + 1))) - 1
    if allowed < 0:
        assert threshold == np.inf
    else:
        assert np.sum(stats > threshold) == allowed


def test_wiser_choice_obeys_the_same_count_rule():
    candidates = [WiserConfig(screen_level=a) for a in (0.01, 0.05, 0.2)]
    detections = np.zeros((99, 3), dtype=bool)
    detections[:2, 0] = True
    detections[:4, 1] = True
    detections[:20, 2] = True
    j, counts = choose_wiser(detections, candidates, 0.05)  # floor(0.05 * 100) - 1 = 4 rejections allowed
    assert j == 1 and counts.tolist() == [2, 4, 20]
    j, _ = choose_wiser(detections, candidates, 0.01)  # 0 allowed: none qualifies
    assert j is None


def test_boundary_matching():
    assert boundary_match(np.array([10, 50]), np.array([12, 49]), 5) == (2, 1.5)
    matched, mae = boundary_match(np.array([10, 50]), np.array([30]), 5)
    assert matched == 0 and np.isnan(mae)
    matched, mae = boundary_match(np.array([10]), np.array([]), 5)
    assert matched == 0 and np.isnan(mae)
    # One-to-one: two predictions cannot share one true boundary.
    assert boundary_match(np.array([10]), np.array([9, 11]), 5)[0] == 1


def test_mask_rows_conventions():
    truth = np.zeros(20, dtype=bool)
    truth[5:10] = True
    masks = np.zeros((3, 20), dtype=bool)
    masks[1, 5:10] = True
    masks[2, 8:14] = True
    empty, exact, shifted = mask_rows(masks, truth, truth, tolerance=2)
    assert empty["R"] == 0 and np.isnan(empty["precision"]) and empty["fdp"] == 0 and empty["iou"] == 0
    assert empty["boundary_missed"] == 2 and empty["boundary_f1"] == 0
    assert exact["iou"] == 1 and exact["f1"] == 1 and exact["boundary_f1"] == 1 and exact["boundary_mae"] == 0
    assert shifted["tp"] == 2 and shifted["fp"] == 4 and np.isclose(shifted["iou"], 2 / 9)
    assert np.isclose(shifted["fpr"], 4 / 15) and np.isclose(shifted["prop_error"], 1 / 20)
    null_truth = np.zeros(20, dtype=bool)
    rows = mask_rows(masks[:1], null_truth, null_truth, tolerance=2)
    assert rows[0]["iou"] == 1 and rows[0]["f1"] == 1 and np.isnan(rows[0]["recall"])


def test_frontier_matches_the_rules():
    rng = np.random.default_rng(4)
    truth = np.zeros(120, dtype=bool)
    truth[30:70] = True
    green = (rng.random(120) < np.where(truth, 0.65, 0.25)).astype(int)
    post = posterior(green, BayesianConfig(gamma=0.25), samples=128, rng=np.random.default_rng(5))
    context = DecisionContext(post.marginal, post.samples)
    frontier = _frontier(context, truth, context.prefix_eiou)
    for q in (0.01, 0.05, 0.2):
        g = int(np.flatnonzero(np.isclose(Q_GRID, q))[0])
        assert frontier["E_R"][g] == context.decide(Rule("E", q)).selected.sum()
        assert frontier["F_R"][g] == context.decide(Rule("F", q)).selected.sum()
        assert frontier["F_tp"][g] == (context.decide(Rule("F", q)).selected & truth).sum()


def test_small_study_end_to_end(tmp_path):
    spec = {"experiment": "synthetic", "seed": 3, "n": 60, "gamma": 0.25, "proportions": [0.4], "segments": [1, 2],
            "p1": [0.65], "min_separation": 5, "replicates": 2, "null_evaluation": 6, "null_calibration": 40,
            "samples": 16, "alphas": [0.05], "bootstrap": 50, "workers": 2, "factors": ["segments"],
            "examples": {"replicates_below": 1}, "cache_dir": str(tmp_path / "cache")}
    output = tmp_path / "run"
    run_decision_study(spec, output, progress=lambda *a, **k: None)
    metadata = json.loads((output / "metadata.json").read_text())
    assert metadata["status"] == "complete" and metadata["seed_checks"]["disjoint_from_evaluation"]
    rows = pd.read_csv(output / "per_document.csv.gz", keep_default_na=False, na_values=[""])
    documents = pd.read_csv(output / "documents.csv", keep_default_na=False, na_values=[""])
    assert len(documents) == 10 and set(documents["split"]) == {"mixed", "null"}
    assert documents["baseline_equals_E0.05"].all()
    # 19 rules x 2 settings + WISER default + one calibrated WISER, per document.
    assert len(rows) == 10 * (19 * 2 + 2)
    gated = rows[(rows["setting"] == "gate0.05") & (rows["gate_passed"] == 0)]
    assert (gated["R"] == 0).all()
    for name in ("summary_pooled.csv", "paired_differences.csv", "matched_fdr.csv", "detection.csv"):
        assert (output / "tables" / name).exists()
    # A second run reuses the cached posteriors and gives identical rows.
    again = tmp_path / "again"
    run_decision_study(spec, again, progress=lambda *a, **k: None)
    pd.testing.assert_frame_equal(rows, pd.read_csv(again / "per_document.csv.gz", keep_default_na=False,
                                                    na_values=[""]))
    with pytest.raises(FileExistsError):
        run_decision_study(spec, output, progress=lambda *a, **k: None)


def test_figures_render_from_a_small_study(tmp_path):
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    from bocpd_watermark.decision_plots import make_decision_figures
    spec = {"experiment": "synthetic", "seed": 5, "n": 60, "gamma": 0.25, "proportions": [0.4], "segments": [1, 2],
            "p1": [0.65], "min_separation": 5, "replicates": 2, "null_evaluation": 6, "null_calibration": 40,
            "samples": 16, "alphas": [0.01, 0.05], "bootstrap": 50, "workers": 2, "factors": ["segments", "p1"],
            "examples": {"replicates_below": 1}, "cache_dir": str(tmp_path / "cache")}
    output = tmp_path / "run"
    run_decision_study(spec, output, progress=lambda *a, **k: None)
    directory = make_decision_figures(output)
    for name in ("pareto_iou_fdr", "recall_fdr", "fdr_calibration", "precision_recall", "detection_power", "f_vs_e"):
        assert (directory / f"{name}.png").exists() and (directory / f"{name}.csv").exists()


def test_factor_levels_sort_numerically():
    from bocpd_watermark.decision_plots import _level_key
    assert sorted(["1024", "256", 8], key=_level_key) == [8, "256", "1024"]
    assert sorted(["single", "full", 2.0], key=_level_key) == [2.0, "full", "single"]
