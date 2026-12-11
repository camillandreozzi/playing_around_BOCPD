"""Decision-rule study: one cached offline posterior per document, many decisions.

Two experiments share this module.

* ``synthetic``: X_i | Z_i ~ Bernoulli(gamma) or Bernoulli(p1), with randomised,
  separated watermarked segments in documents of fixed length.
* ``benchmark``: the existing hazard-comparison evaluation documents, regenerated
  from their recorded seeds, with the benchmark's frozen operating points for the
  existing Bayesian detector and WISER as references.

The offline model, priors and recursions are unchanged: posteriors come from
``detect_offline`` through ``posterior.posterior``. Inference runs once per
evaluation document and is cached; every rule, gate and reference sees the same
cached posterior. Gate and WISER calibration uses separate null documents in
their own seed namespace. No parameter is selected on evaluation documents.
"""

from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import asdict, dataclass, field, replace
import gzip
import hashlib
from itertools import product
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from time import perf_counter

import numpy as np
import scipy
from scipy.optimize import linear_sum_assignment

from .bayes import BayesianConfig
from .benchmark import _case_id, experiment_configs
from .common import bayesian_fdr, intervals
from .decisions import BFDR_LEVELS, COST_RATIOS, DecisionContext, Rule, default_rules, mask_bfdr, mask_expected_iou
from .evidence import evidence_table
from .posterior import posterior
from .simulation import SimulationConfig, deterministic_seed, simulate
from .wiser import WiserConfig, block_max_threshold, detect_wiser

ROOT = Path(__file__).resolve().parents[2]
SETTING_NONE = "none"
Q_GRID = np.unique(np.r_[np.geomspace(1e-3, 0.6, 60), BFDR_LEVELS])
T_GRID = np.unique(np.r_[np.linspace(0.05, 0.95, 19), 0.97, 0.98, 0.99, 0.995, 0.999,
                         [r / (1 + r) for r in COST_RATIOS]])
WISER_SCREEN_GRID = np.geomspace(1e-4, 0.95, 120)
EXAMPLE_RULES = ("B", "C_cost9", "D", "E_q0.05", "F_q0.05", "E_q0.2", "F_q0.2")


def gate_name(alpha):
    return f"gate{alpha:g}"


# --------------------------------------------------------------------------- documents

@dataclass
class Document:
    doc_id: str
    split: str
    """'mixed' (some watermark) or 'null' (none); calibration documents are kept apart."""
    green: np.ndarray
    truth: np.ndarray
    """Primary truth: the watermarked region mask."""
    token_truth: np.ndarray
    """Realised token labels; equal to ``truth`` in the synthetic experiment."""
    seed: int
    strata: dict = field(default_factory=dict)


def synthetic_mask(n, proportion, segments, min_separation, rng):
    """Random separated segments covering round(proportion * n) tokens.

    Lengths differ by at most one token and are randomly permuted. The free
    unwatermarked tokens are a uniformly random composition over the K + 1 gaps,
    after reserving ``min_separation`` tokens in each of the K - 1 interior gaps.
    """
    total = int(round(proportion * n))
    if segments < 1 or total < segments:
        raise ValueError("need at least one watermarked token per segment")
    lengths = np.full(segments, total // segments)
    lengths[:total % segments] += 1
    lengths = rng.permutation(lengths)
    free = n - total - (segments - 1) * min_separation
    if free < 0:
        raise ValueError("segments and separations do not fit in the document")
    bars = np.sort(rng.choice(free + segments, size=segments, replace=False))
    gaps = np.diff(np.r_[-1, bars, free + segments]) - 1
    gaps[1:-1] += min_separation
    mask = np.zeros(n, dtype=bool)
    position = int(gaps[0])
    for length, gap in zip(lengths, gaps[1:]):
        mask[position:position + length] = True
        position += int(length + gap)
    assert position == n and mask.sum() == total
    return mask


def synthetic_configs(spec):
    return [{"config": f"rho{p:g}_K{k}_p{q:g}", "proportion": p, "segments": k, "p1": q}
            for p, k, q in product(spec["proportions"], spec["segments"], spec["p1"])]


def synthetic_documents(spec):
    seed, n, gamma = spec["seed"], spec["n"], spec["gamma"]
    documents = []
    for case in synthetic_configs(spec):
        for rep in range(spec["replicates"]):
            doc_seed = deterministic_seed(seed, "decision-synthetic", "evaluation", case["config"], rep)
            rng = np.random.default_rng(doc_seed)
            truth = synthetic_mask(n, case["proportion"], case["segments"], spec["min_separation"], rng)
            green = (rng.random(n) < np.where(truth, case["p1"], gamma)).astype(np.int64)
            documents.append(Document(f"{case['config']}_r{rep}", "mixed", green, truth, truth, doc_seed,
                                      {**case, "n": n, "replicate": rep}))
    for rep in range(spec["null_evaluation"]):
        doc_seed = deterministic_seed(seed, "decision-synthetic", "evaluation-null", rep)
        green = (np.random.default_rng(doc_seed).random(n) < gamma).astype(np.int64)
        truth = np.zeros(n, dtype=bool)
        documents.append(Document(f"null_r{rep}", "null", green, truth, truth, doc_seed,
                                  {"config": "null", "proportion": 0.0, "segments": 0, "p1": gamma,
                                   "n": n, "replicate": rep}))
    return documents


def synthetic_calibration(spec):
    """Null calibration documents keyed by length, {n: [green, ...]}, and their seeds."""
    seed, n, gamma = spec["seed"], spec["n"], spec["gamma"]
    greens, seeds = [], []
    for rep in range(spec["null_calibration"]):
        doc_seed = deterministic_seed(seed, "decision-synthetic", "calibration-null", rep)
        greens.append((np.random.default_rng(doc_seed).random(n) < gamma).astype(np.int64))
        seeds.append(doc_seed)
    return {n: greens}, seeds


def _segment_strata(mask):
    spans = intervals(mask)
    lengths = spans[:, 1] - spans[:, 0] if len(spans) else np.zeros(0)
    return {"segments": int(len(spans)), "region_fraction": float(mask.mean()),
            "mean_segment_length": float(lengths.mean()) if len(lengths) else 0.0}


def benchmark_spec(spec):
    return json.loads((ROOT / spec["benchmark_config"]).read_text())


def benchmark_documents(spec):
    """The existing benchmark's evaluation documents, from its recorded seeds."""
    bench = benchmark_spec(spec)
    base_seed = bench.get("seed", 20261207)
    documents = []
    for case in experiment_configs(bench):
        case_id = _case_id(case)
        for rep in range(bench.get("replicates", 200)):
            # Identical to run_benchmark: same seed, same simulator, same masks.
            doc_seed = deterministic_seed(base_seed, asdict(case), rep, "observations")
            sequence = simulate(case, np.random.default_rng(doc_seed))
            split = "null" if case.layout == "null" or not sequence.region_mask.any() else "mixed"
            strata = {"config": case_id, "n": case.n, "layout": case.layout, "prevalence": case.prevalence,
                      "delta": case.delta, "gamma": case.gamma, "replicate": rep,
                      **_segment_strata(sequence.region_mask)}
            documents.append(Document(f"{case_id}_r{rep}", split, sequence.green.astype(np.int64),
                                      sequence.region_mask, sequence.theta, doc_seed, strata))
    return documents


def benchmark_calibration(spec):
    bench = benchmark_spec(spec)
    calibration, seeds = {}, []
    for n, gamma in sorted({(c.n, c.gamma) for c in experiment_configs(bench)}):
        case = SimulationConfig(n=n, layout="null", prevalence=0.0, delta=0.0, gamma=gamma)
        greens = []
        for rep in range(spec["null_calibration"]):
            doc_seed = deterministic_seed(spec["seed"], "decision-benchmark", "gate-calibration", n, gamma, rep)
            greens.append(simulate(case, np.random.default_rng(doc_seed)).green.astype(np.int64))
            seeds.append(doc_seed)
        calibration[n] = greens
    return calibration, seeds


def benchmark_references(spec):
    """Frozen operating points of the existing benchmark for this experiment's references."""
    path = ROOT / spec["benchmark_results"] / "calibration_selected.csv"
    with path.open() as handle:
        rows = list(csv.DictReader(handle))
    references = {}
    for row in rows:
        if row["method"] not in ("bayes_offline", "wiser"):
            continue
        references[(row["method"], int(row["n"]), float(row["gamma"]), float(row["level"]))] = json.loads(row["parameters"])
    return references


# --------------------------------------------------------------------------- posteriors

def _source_hash(names=("bayes.py", "evidence.py", "posterior.py")):
    here = Path(__file__).parent
    return {name: hashlib.sha256((here / name).read_bytes()).hexdigest() for name in names}


def _posterior_task(args):
    green, config, capacity, samples, seed = args
    table = evidence_table(config, capacity)
    timer = perf_counter()
    post = posterior(green, config, table=table, samples=samples,
                     rng=np.random.default_rng(seed) if samples else None)
    elapsed = perf_counter() - timer
    packed = np.packbits(post.samples, axis=1) if samples else np.zeros((0, 0), dtype=np.uint8)
    return post.marginal, post.log_evidence, post.log_bayes_factor, post.baseline_selected, packed, elapsed


def _pool(workers):
    return ProcessPoolExecutor(max_workers=workers)


def compute_posteriors(greens, configs, capacity, samples, seeds, workers, progress=print, label=""):
    tasks = [(g, c, capacity, samples, s) for g, c, s in zip(greens, configs, seeds)]
    results = []
    with _pool(workers) as pool:
        for i, result in enumerate(pool.map(_posterior_task, tasks, chunksize=8)):
            results.append(result)
            if (i + 1) % 500 == 0:
                progress(f"  posteriors {label}: {i + 1}/{len(tasks)}", flush=True)
    return results


@dataclass
class CachedPosterior:
    marginal: np.ndarray
    log_evidence: float
    log_bayes_factor: float
    baseline_selected: np.ndarray
    packed: np.ndarray
    n: int
    seconds: float

    def samples(self):
        return np.unpackbits(self.packed, axis=1, count=self.n).astype(bool)


def cached_posteriors(name, documents, config_for, capacity, samples, seed, cache_dir, workers, progress=print):
    """Posteriors for evaluation documents; reused when the cache key matches."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    key_data = {"name": name, "samples": samples, "seed": seed, "capacity": capacity,
                "documents": hashlib.sha256(b"".join(d.green.tobytes() + str(d.doc_id).encode() for d in documents)).hexdigest(),
                "configs": sorted({json.dumps(asdict(config_for(d)), sort_keys=True) for d in documents}),
                "source": _source_hash()}
    key = hashlib.sha256(json.dumps(key_data, sort_keys=True).encode()).hexdigest()
    path = cache_dir / f"{name}_{key[:16]}.npz"
    if path.exists():
        progress(f"  reusing cached posteriors {path.name}", flush=True)
        data = np.load(path)
    else:
        seeds = [deterministic_seed(seed, name, "posterior-samples", d.doc_id) for d in documents]
        results = compute_posteriors([d.green for d in documents], [config_for(d) for d in documents],
                                     capacity, samples, seeds, workers, progress, name)
        lengths = np.array([len(d.green) for d in documents])
        data = {
            "doc_ids": np.array([d.doc_id for d in documents]), "lengths": lengths,
            "marginal": np.concatenate([r[0] for r in results]),
            "log_evidence": np.array([r[1] for r in results]), "log_bayes_factor": np.array([r[2] for r in results]),
            "baseline": np.concatenate([r[3] for r in results]),
            "packed": np.concatenate([r[4].ravel() for r in results]),
            "packed_shape": np.array([r[4].shape for r in results]), "seconds": np.array([r[5] for r in results]),
            "seeds": np.array(seeds, dtype=np.uint64), "key": np.array(key),
        }
        np.savez_compressed(path, **data)
        (cache_dir / f"{name}_{key[:16]}.json").write_text(json.dumps(key_data, indent=1) + "\n")
    offsets = np.r_[0, np.cumsum(data["lengths"])]
    shapes = data["packed_shape"]
    packed_offsets = np.r_[0, np.cumsum(shapes[:, 0] * shapes[:, 1])]
    out = {}
    for i, doc_id in enumerate(data["doc_ids"]):
        n = int(data["lengths"][i])
        out[str(doc_id)] = CachedPosterior(
            data["marginal"][offsets[i]:offsets[i + 1]], float(data["log_evidence"][i]),
            float(data["log_bayes_factor"][i]), data["baseline"][offsets[i]:offsets[i + 1]].astype(bool),
            data["packed"][packed_offsets[i]:packed_offsets[i + 1]].reshape(shapes[i]), n, float(data["seconds"][i]))
    return out, path


# --------------------------------------------------------------------------- calibration

def gate_threshold(null_statistics, alpha):
    """Reject when statistic > threshold. Allows at most floor(alpha (N + 1)) - 1
    calibration rejections, the split-conformal rule: P(reject | null) <= alpha
    for an exchangeable new null document with a continuous statistic."""
    stats = np.sort(np.asarray(null_statistics, dtype=float))
    allowed = int(np.floor(alpha * (len(stats) + 1))) - 1
    if allowed < 0:
        return np.inf
    return float(stats[len(stats) - allowed - 1])


def wiser_candidates(n, gamma, base=WiserConfig(), grid=WISER_SCREEN_GRID):
    """Distinct WISER screening thresholds, each represented by its largest screen level."""
    block = min(n, max(1, int(np.ceil(base.block_factor * np.sqrt(n)))))
    by_threshold = {}
    for level in grid:
        threshold = block_max_threshold(n, block, gamma, float(level))
        by_threshold[threshold] = max(by_threshold.get(threshold, 0.0), float(level))
    return [replace(base, screen_level=level) for _, level in sorted(by_threshold.items(), reverse=True)]


def _wiser_detect_task(args):
    green, gamma, candidates = args
    return np.array([detect_wiser(green, gamma, c).selected.any() for c in candidates])


def wiser_detection_matrix(greens, gamma, candidates, workers):
    with _pool(workers) as pool:
        return np.array(list(pool.map(_wiser_detect_task, [(g, gamma, candidates) for g in greens], chunksize=32)))


def choose_wiser(detections, candidates, alpha):
    """Largest screen level whose calibration rejections obey the same count rule as the gate."""
    allowed = int(np.floor(alpha * (len(detections) + 1))) - 1
    counts = detections.sum(axis=0)
    feasible = [j for j in range(len(candidates)) if counts[j] <= allowed]
    if not feasible:
        return None, counts
    return max(feasible, key=lambda j: candidates[j].screen_level), counts


def _null_bf_task(args):
    green, config, capacity = args
    return posterior(green, config, table=evidence_table(config, capacity)).log_bayes_factor


def calibrate(calibration, config_for_n, gamma_for_n, alphas, workers, progress=print):
    """Gate thresholds and WISER screen levels per document length, from nulls only."""
    gates, wiser, records = {}, {}, []
    for n, greens in calibration.items():
        config, gamma = config_for_n(n), gamma_for_n(n)
        timer = perf_counter()
        with _pool(workers) as pool:
            stats = np.array(list(pool.map(_null_bf_task, [(g, config, n) for g in greens], chunksize=32)))
        bf_seconds = perf_counter() - timer
        candidates = wiser_candidates(n, gamma)
        timer = perf_counter()
        detections = wiser_detection_matrix(greens, gamma, candidates, workers)
        wiser_seconds = perf_counter() - timer
        for alpha in alphas:
            threshold = gate_threshold(stats, alpha)
            gates[(n, alpha)] = threshold
            j, counts = choose_wiser(detections, candidates, alpha)
            wiser[(n, alpha)] = None if j is None else candidates[j]
            records.append({
                "n": n, "alpha": alpha, "null_calibration_documents": len(greens),
                "log_bf_threshold": threshold, "calibration_fpr_bf": float(np.mean(stats > threshold)),
                "wiser_screen_level": None if j is None else candidates[j].screen_level,
                "wiser_block_threshold": None if j is None else block_max_threshold(
                    n, min(n, max(1, int(np.ceil(candidates[j].block_factor * np.sqrt(n))))), gamma, candidates[j].screen_level),
                "calibration_fpr_wiser": None if j is None else float(counts[j] / len(greens)),
                "bf_seconds": bf_seconds, "wiser_seconds": wiser_seconds,
            })
        progress(f"  calibrated n={n}: " + ", ".join(
            f"alpha={r['alpha']} logBF>{r['log_bf_threshold']:.3f}, WISER screen={r['wiser_screen_level']}"
            for r in records if r["n"] == n), flush=True)
        wiser[(n, "candidates")] = candidates
        wiser[(n, "null_counts")] = detections.sum(axis=0)
    return gates, wiser, records


# --------------------------------------------------------------------------- evaluation

def boundaries(mask):
    """Positions t in 1..n-1 where the mask changes state."""
    return np.flatnonzero(np.diff(np.asarray(mask, dtype=np.int8))) + 1


def boundary_match(true_b, pred_b, tolerance):
    """Optimal one-to-one matching of boundaries within ``tolerance`` tokens.

    Returns (matched, mean absolute error of matched pairs). The penalty for an
    out-of-tolerance pair exceeds any feasible total, so the assignment first
    maximises the number of matches, then minimises their total distance.
    """
    if len(true_b) == 0 or len(pred_b) == 0:
        return 0, np.nan
    cost = np.abs(true_b[:, None] - pred_b[None, :]).astype(float)
    penalty = tolerance * min(len(true_b), len(pred_b)) + 1.0
    rows, cols = linear_sum_assignment(np.where(cost <= tolerance, cost, penalty))
    keep = cost[rows, cols] <= tolerance
    return int(keep.sum()), float(cost[rows, cols][keep].mean()) if keep.any() else np.nan


def mask_rows(masks, truth, token_truth, tolerance):
    """Token, region and boundary metrics for a stack of masks against one truth."""
    masks = np.asarray(masks, dtype=bool)
    n, positives = masks.shape[1], int(truth.sum())
    negatives = n - positives
    R = masks.sum(axis=1)
    tp = masks.astype(np.int64) @ truth.astype(np.int64)
    fp, fn = R - tp, positives - tp
    ttp = masks.astype(np.int64) @ token_truth.astype(np.int64)
    tpos = int(token_truth.sum())
    true_b = boundaries(truth)
    out = []
    for j in range(len(masks)):
        union = tp[j] + fp[j] + fn[j]
        pred_b = boundaries(masks[j])
        matched, mae = boundary_match(true_b, pred_b, tolerance)
        tunion = R[j] + tpos - ttp[j]
        out.append({
            "R": int(R[j]), "tp": int(tp[j]), "fp": int(fp[j]), "fn": int(fn[j]),
            "iou": tp[j] / union if union else 1.0,
            "f1": 2 * tp[j] / (2 * tp[j] + fp[j] + fn[j]) if union else 1.0,
            "precision": tp[j] / R[j] if R[j] else np.nan,
            "recall": tp[j] / positives if positives else np.nan,
            "fdp": fp[j] / max(R[j], 1),
            "fpr": fp[j] / negatives if negatives else np.nan,
            "fnr": fn[j] / positives if positives else np.nan,
            "prop_error": abs(int(R[j]) - positives) / n,
            "detected": int(R[j] > 0),
            "boundaries_true": len(true_b), "boundaries_pred": len(pred_b), "boundaries_matched": matched,
            "boundary_missed": len(true_b) - matched, "boundary_spurious": len(pred_b) - matched,
            "boundary_mae": mae,
            "boundary_f1": 2 * matched / (len(true_b) + len(pred_b)) if len(true_b) + len(pred_b) else 1.0,
            "token_iou": ttp[j] / tunion if tunion else 1.0,
            "token_fdp": (R[j] - ttp[j]) / max(R[j], 1),
            "token_recall": ttp[j] / tpos if tpos else np.nan,
        })
    return out


def _frontier(context, truth, eiou):
    """Ungated (R, TP) for E and F over Q_GRID and for posterior thresholds over T_GRID."""
    order, n = context.order, context.n
    hits = np.r_[0, np.cumsum(truth[order])]
    nulls = np.cumsum(1 - context.marginal[order])
    feasible = np.concatenate([np.ones((len(Q_GRID), 1), dtype=bool),
                               nulls[None, :] <= Q_GRID[:, None] * np.arange(1, n + 1)[None, :]], axis=1)
    k_e = n - np.argmax(feasible[:, ::-1], axis=1)  # last feasible prefix length
    k_f = np.argmax(np.where(feasible, eiou[None, :], -np.inf), axis=1)
    above = context.marginal[None, :] > T_GRID[:, None]
    return {"E_R": k_e, "E_tp": hits[k_e], "F_R": k_f, "F_tp": hits[k_f],
            "T_R": above.sum(axis=1), "T_tp": (above & truth[None, :]).sum(axis=1)}


def evaluate_document(args):
    """All rules, settings and references for one document from its cached posterior."""
    doc, post, gates, wiser_cal, references, rules, alphas, tolerance, wiser_candidates_n, gamma = args
    samples = post.samples()
    context = DecisionContext(post.marginal, samples)
    eiou = context.prefix_eiou
    decisions = {rule.name: context.decide(rule) for rule in rules}
    empty = np.zeros(post.n, dtype=bool)
    entries = []  # (method, family, parameter, setting, mask, eiou, bfdr, prefix, gate_passed)
    settings = [(SETTING_NONE, True)] + [(gate_name(a), post.log_bayes_factor > gates[(post.n, a)]) for a in alphas]
    for setting, passed in settings:
        for rule in rules:
            d = decisions[rule.name]
            if passed:
                entries.append((rule.name, rule.family, rule.parameter, setting, d.selected, d.expected_iou,
                                d.bfdr, d.prefix_length, passed))
            else:
                entries.append((rule.name, rule.family, rule.parameter, setting, empty, float(eiou[0]), 0.0, 0, passed))
    timer = perf_counter()
    wiser_default = detect_wiser(doc.green, gamma, WiserConfig()).selected
    wiser_seconds = perf_counter() - timer
    entries.append(("wiser_default", "WISER", None, SETTING_NONE, wiser_default, None, None, None, None))
    for a in alphas:
        config = wiser_cal[(post.n, a)]
        mask = empty if config is None else detect_wiser(doc.green, gamma, config).selected
        entries.append((f"wiser_cal{a:g}", "WISER", None, gate_name(a), mask, None, None, None, None))
    for (method, n, g, level), parameters in references.items():
        if n != post.n or g != gamma:
            continue
        if parameters.get("abstain"):
            mask = empty
        elif method == "bayes_offline":
            mask = bayesian_fdr(1 - post.marginal, parameters["level"])
        else:
            mask = detect_wiser(doc.green, gamma, WiserConfig(**parameters)).selected
        family = "existing" if method == "bayes_offline" else "WISER"
        entries.append((f"bench_{'bayes' if method == 'bayes_offline' else 'wiser'}_t{level:g}", family,
                        parameters.get("level"), SETTING_NONE, mask, None, None, None, None))
    metrics = mask_rows(np.array([e[4] for e in entries]), doc.truth, doc.token_truth, tolerance)
    rows = []
    for entry, metric in zip(entries, metrics):
        method, family, parameter, setting, mask, e_iou, bfdr, prefix, passed = entry
        if e_iou is None:
            e_iou = mask_expected_iou(mask, samples)
            bfdr = mask_bfdr(mask, post.marginal)
        rows.append({"doc_id": doc.doc_id, "split": doc.split, **doc.strata, "method": method, "family": family,
                     "parameter": parameter, "setting": setting,
                     "gate_passed": "" if passed is None else int(passed), "prefix_length": prefix,
                     "posterior_eiou": e_iou, "posterior_bfdr": bfdr, **metric})
    frontier = _frontier(context, doc.truth, eiou)
    wiser_roc = _wiser_detect_task((doc.green, gamma, wiser_candidates_n))
    document = {"doc_id": doc.doc_id, "split": doc.split, **doc.strata, "seed": doc.seed, "n": post.n,
                "positives": int(doc.truth.sum()), "token_positives": int(doc.token_truth.sum()),
                "greens": int(doc.green.sum()), "log_evidence": post.log_evidence,
                "log_bayes_factor": post.log_bayes_factor, "posterior_seconds": post.seconds,
                "wiser_default_seconds": wiser_seconds,
                "p_empty": float(eiou[0]), "max_marginal": float(post.marginal.max()),
                "baseline_equals_E0.05": bool(np.array_equal(post.baseline_selected, decisions["E_q0.05"].selected))
                if "E_q0.05" in decisions else None,
                **{f"gate_passed_{a:g}": int(post.log_bayes_factor > gates[(post.n, a)]) for a in alphas}}
    example = {"green": doc.green, "truth": doc.truth, "marginal": post.marginal,
               "log_bayes_factor": post.log_bayes_factor,
               "gates": np.array(json.dumps({f"{a:g}": bool(post.log_bayes_factor > gates[(post.n, a)]) for a in alphas})),
               **{f"mask_{name}": decisions[name].selected for name in EXAMPLE_RULES if name in decisions},
               "mask_wiser_default": wiser_default}
    return rows, frontier, wiser_roc, document, example


def marginal_bins(documents, posteriors, edges=np.linspace(0, 1, 21)):
    """Per (split, config, bin): tokens, summed pi, and true positives, for reliability plots."""
    totals = {}
    for doc in documents:
        pi = posteriors[doc.doc_id].marginal
        index = np.clip(np.searchsorted(edges, pi, side="right") - 1, 0, len(edges) - 2)
        key = (doc.split, doc.strata["config"])
        acc = totals.setdefault(key, np.zeros((len(edges) - 1, 3)))
        acc[:, 0] += np.bincount(index, minlength=len(edges) - 1)
        acc[:, 1] += np.bincount(index, weights=pi, minlength=len(edges) - 1)
        acc[:, 2] += np.bincount(index, weights=doc.truth.astype(float), minlength=len(edges) - 1)
    return [{"split": split, "config": config, "bin": b, "low": edges[b], "high": edges[b + 1],
             "tokens": int(acc[b, 0]), "sum_marginal": acc[b, 1], "positives": int(acc[b, 2])}
            for (split, config), acc in totals.items() for b in range(len(edges) - 1)]


# --------------------------------------------------------------------------- output helpers

def write_csv(path, rows, compress=False):
    if not rows:
        return
    fields = list(rows[0])
    for row in rows[1:]:
        for key in row:
            if key not in fields:
                fields.append(key)
    opener = gzip.open if compress else open
    with opener(path, "wt", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v, sort_keys=True) if isinstance(v, (dict, list)) else v
                             for k, v in row.items()})


def _git_state():
    try:
        revision = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True,
                                  cwd=ROOT).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True, check=True,
                                    cwd=ROOT).stdout)
    except (OSError, subprocess.CalledProcessError):
        revision, dirty = None, None
    return revision, dirty


def _rules(spec):
    return default_rules(spec.get("cost_ratios", COST_RATIOS), spec.get("levels", BFDR_LEVELS))


def run_decision_study(spec, output, *, progress=print):
    """Run one experiment end to end: calibration, cached posteriors, evaluation, tables."""
    from .decision_analysis import analyse

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if (output / "metadata.json").exists():
        raise FileExistsError(f"{output} already contains a run; choose a new output directory")
    experiment = spec["experiment"]
    workers = spec.get("workers") or max(1, (os.cpu_count() or 2) - 1)
    alphas = spec.get("alphas", [0.01, 0.05])
    rules = _rules(spec)
    tolerance = spec.get("boundary_tolerance", 10)
    revision, dirty = _git_state()
    metadata = {"spec": spec, "experiment": experiment, "rules": [r.name for r in rules], "alphas": alphas,
                "boundary_tolerance": tolerance, "q_grid": Q_GRID.tolist(), "t_grid": T_GRID.tolist(),
                "python": sys.version, "numpy": np.__version__, "scipy": scipy.__version__,
                "platform": platform.platform(), "git_revision": revision, "git_dirty": dirty,
                "source_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                  for p in sorted(Path(__file__).parent.glob("*.py"))},
                "status": "started", "timing_seconds": {}}

    def save():
        (output / "metadata.json").write_text(json.dumps(metadata, indent=1, default=str) + "\n")
    save()
    timer = perf_counter()
    if experiment == "synthetic":
        documents = synthetic_documents(spec)
        calibration, calibration_seeds = synthetic_calibration(spec)
        other_seeds = set()
        base = BayesianConfig(**{**spec.get("bayesian", {}), "gamma": spec["gamma"]})
        config_for = lambda doc: base  # noqa: E731
        config_for_n = lambda n: base  # noqa: E731
        gamma_for_n = lambda n: spec["gamma"]  # noqa: E731
        references = {}
        capacity = spec["n"]
    elif experiment == "benchmark":
        documents = benchmark_documents(spec)
        calibration, calibration_seeds = benchmark_calibration(spec)
        bench = benchmark_spec(spec)
        sequences = ROOT / spec["benchmark_results"] / "calibration_sequences.csv"
        with sequences.open() as handle:
            other_seeds = {int(r["seed"]) for r in csv.DictReader(handle)}
        gammas = {d.strata["n"]: d.strata["gamma"] for d in documents}
        configs = {g: BayesianConfig(**{**bench.get("bayesian", {}), "gamma": g}) for g in set(gammas.values())}
        config_for = lambda doc: configs[doc.strata["gamma"]]  # noqa: E731
        config_for_n = lambda n: configs[gammas[n]]  # noqa: E731
        gamma_for_n = lambda n: gammas[n]  # noqa: E731
        references = benchmark_references(spec)
        capacity = max(d.strata["n"] for d in documents)
    else:
        raise ValueError(f"unknown experiment {experiment!r}")
    metadata["timing_seconds"]["documents"] = perf_counter() - timer
    metadata["documents"] = {"evaluation": len(documents),
                             "mixed": sum(d.split == "mixed" for d in documents),
                             "null": sum(d.split == "null" for d in documents),
                             "null_calibration": {str(n): len(g) for n, g in calibration.items()}}
    eval_seeds = {d.seed for d in documents}
    calibration_seeds = set(calibration_seeds)
    if len(eval_seeds) != len(documents) or eval_seeds & calibration_seeds or calibration_seeds & other_seeds:
        raise RuntimeError("evaluation and calibration documents share seeds")
    metadata["seed_checks"] = {"evaluation_unique": len(eval_seeds), "calibration_unique": len(calibration_seeds),
                               "disjoint_from_evaluation": True,
                               "disjoint_from_existing_benchmark_calibration": bool(other_seeds) or None}
    progress(f"{experiment}: {len(documents)} evaluation documents; calibrating on separate nulls", flush=True)
    timer = perf_counter()
    gates, wiser_cal, calibration_records = calibrate(calibration, config_for_n, gamma_for_n, alphas, workers, progress)
    metadata["timing_seconds"]["calibration"] = perf_counter() - timer
    write_csv(output / "gate_calibration.csv", calibration_records)
    wiser_grid = []
    for n in calibration:
        for j, c in enumerate(wiser_cal[(n, "candidates")]):
            wiser_grid.append({"n": n, "candidate": j, "screen_level": c.screen_level,
                               "calibration_null_rejections": int(wiser_cal[(n, "null_counts")][j]),
                               "calibration_documents": len(calibration[n])})
    write_csv(output / "wiser_calibration.csv", wiser_grid)
    metadata["gate_thresholds"] = {f"n{n}_alpha{a:g}": t for (n, a), t in gates.items()}
    save()
    progress("Posterior inference (once per evaluation document)", flush=True)
    timer = perf_counter()
    posteriors, cache_path = cached_posteriors(
        experiment, documents, config_for, capacity, spec["samples"], spec["seed"],
        ROOT / spec.get("cache_dir", ".cache/decision_study"), workers, progress)
    metadata["timing_seconds"]["posteriors"] = perf_counter() - timer
    metadata["posterior_cache"] = str(cache_path.relative_to(ROOT)) if cache_path.is_relative_to(ROOT) else str(cache_path)
    save()
    progress("Evaluating decision rules", flush=True)
    timer = perf_counter()
    tasks = [(d, posteriors[d.doc_id], gates, wiser_cal, references, rules, alphas, tolerance,
              wiser_cal[(len(d.green), "candidates")], gamma_for_n(len(d.green))) for d in documents]
    rows, frontiers, rocs, document_rows, examples = [], [], [], [], {}
    chosen = spec.get("examples", [])
    if isinstance(chosen, dict):  # {"replicates_below": k}: the first k replicates of every configuration
        example_ids = {d.doc_id for d in documents if d.strata["replicate"] < chosen["replicates_below"]}
    else:
        example_ids = set(chosen)
    with _pool(workers) as pool:
        for i, (doc_rows, frontier, roc, document, example) in enumerate(pool.map(evaluate_document, tasks, chunksize=4)):
            rows.extend(doc_rows)
            frontiers.append(frontier)
            rocs.append(roc)
            document_rows.append(document)
            if document["doc_id"] in example_ids:
                examples[document["doc_id"]] = example
            if (i + 1) % 500 == 0:
                progress(f"  evaluated {i + 1}/{len(tasks)}", flush=True)
    metadata["timing_seconds"]["evaluation"] = perf_counter() - timer
    write_csv(output / "documents.csv", document_rows)
    write_csv(output / "per_document.csv.gz", rows, compress=True)
    lengths = sorted({len(d.green) for d in documents})
    np.savez_compressed(
        output / "frontier.npz", doc_ids=np.array([d.doc_id for d in documents]), q_grid=Q_GRID, t_grid=T_GRID,
        **{key: np.array([f[key] for f in frontiers]) for key in frontiers[0]})
    roc_out = {}
    for n in lengths:
        idx = [i for i, d in enumerate(documents) if len(d.green) == n]
        roc_out[f"n{n}_doc_ids"] = np.array([documents[i].doc_id for i in idx])
        roc_out[f"n{n}_detections"] = np.array([rocs[i] for i in idx])
        roc_out[f"n{n}_screen_levels"] = np.array([c.screen_level for c in wiser_cal[(n, "candidates")]])
        roc_out[f"n{n}_calibration_null_rejections"] = wiser_cal[(n, "null_counts")]
    np.savez_compressed(output / "wiser_roc.npz", **roc_out)
    example_dir = output / "examples"
    example_dir.mkdir(exist_ok=True)
    for doc_id, example in examples.items():
        np.savez_compressed(example_dir / f"{doc_id}.npz", **example)
    # Token-level marginal calibration uses the cached posteriors directly.
    write_csv(output / "marginal_bins.csv", marginal_bins(documents, posteriors))
    metadata["status"] = "analysing"
    save()
    progress("Aggregating", flush=True)
    timer = perf_counter()
    analyse(output, spec, progress=progress)
    metadata["timing_seconds"]["analysis"] = perf_counter() - timer
    metadata["status"] = "complete"
    metadata["rows"] = len(rows)
    save()
    return output
