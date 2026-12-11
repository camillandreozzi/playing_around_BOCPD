"""Numerical checks for the expected-IoU decision rules.

* ``exhaustive``: on small documents, exact E[IoU] for every one of the 2^n masks
  (from the exact joint posterior) against the posterior-ranked prefix search,
  with and without the BFDR constraint, and against the Monte Carlo prefix
  choice actually used in the experiments.
* ``convergence``: decision stability and Monte Carlo error of the E[IoU]
  estimates as the number of joint posterior draws grows.
* ``runtime``: single-process timings of inference, sampling and each rule.
"""

from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from .bayes import BayesianConfig, detect_offline
from .decision_study import ROOT, synthetic_documents, synthetic_mask
from .decisions import DecisionContext, Rule, iou_matrix, posterior_order, prefix_expected_iou
from .evidence import evidence_table
from .posterior import all_masks, exact_joint, sample_masks
from .simulation import deterministic_seed
from .wiser import WiserConfig, detect_wiser


def _exact_mask_eiou(candidates, support, probabilities, chunk=1024):
    """Exact E[IoU(d, Z)] for every candidate mask d."""
    z = support.astype(np.float32)
    z_sizes = support.sum(axis=1).astype(np.float32)
    out = np.empty(len(candidates))
    for start in range(0, len(candidates), chunk):
        block = candidates[start:start + chunk].astype(np.float32)
        hits = block @ z.T
        iou = iou_matrix(block.sum(axis=1)[:, None], hits, z_sizes[None, :])
        out[start:start + chunk] = iou @ probabilities
    return out


def _exhaustive_task(args):
    green, truth, config, levels, samples, seed, meta = args
    n = len(green)
    table = evidence_table(config, n)
    masks, probs, marginal = exact_joint(green, config, table=table)
    support = probs > 1e-15
    eiou = _exact_mask_eiou(masks, masks[support], probs[support] / probs[support].sum())
    order = posterior_order(marginal)
    weights = 1 << np.arange(n - 1, -1, -1)
    prefix_codes = np.r_[0, np.cumsum(weights[order])]
    prefix_eiou = eiou[prefix_codes]
    sizes = masks.sum(axis=1)
    null_sums = masks.astype(float) @ (1 - marginal)
    nulls_ranked = np.cumsum(1 - marginal[order])
    result = detect_offline(green, config, table=table, diagnostics=True)
    draws = sample_masks(green, result.diagnostics["segment_probability"], table.tail, samples,
                         np.random.default_rng(seed))
    mc_curve = prefix_expected_iou(draws, order)
    rows = []
    for q in [None] + list(levels):
        if q is None:
            feasible_all = np.ones(len(masks), dtype=bool)
            feasible_prefix = np.ones(n + 1, dtype=bool)
        else:
            feasible_all = null_sums <= q * np.maximum(sizes, 1)
            feasible_all[0] = True
            feasible_prefix = np.r_[True, nulls_ranked <= q * np.arange(1, n + 1)]
        best_index = int(np.argmax(np.where(feasible_all, eiou, -np.inf)))
        best = float(eiou[best_index])
        k = int(np.argmax(np.where(feasible_prefix, prefix_eiou, -np.inf)))
        k_mc = int(np.argmax(np.where(feasible_prefix, mc_curve, -np.inf)))
        best_mask = masks[best_index]
        rows.append({**meta, "rule": "D" if q is None else f"F_q{q:g}", "q": q,
                     "global_best_eiou": best, "prefix_best_eiou": float(prefix_eiou[k]),
                     "gap": best - float(prefix_eiou[k]), "relative_gap": (best - prefix_eiou[k]) / best if best else 0.0,
                     "prefix_is_global": bool(best - prefix_eiou[k] <= 1e-12),
                     "mc_prefix_eiou_exact": float(prefix_eiou[k_mc]), "mc_gap": best - float(prefix_eiou[k_mc]),
                     "mc_same_prefix": bool(k_mc == k), "global_size": int(best_mask.sum()), "prefix_size": k,
                     "global_is_contiguous": bool(np.sum(np.diff(np.r_[0, best_mask.astype(int), 0]) == 1) <= 1),
                     "global_truth_iou": _iou(best_mask, truth),
                     "prefix_truth_iou": _iou(np.isin(np.arange(n), order[:k]), truth)})
    return rows


def _iou(mask, truth):
    union = np.sum(mask | truth)
    return float(np.sum(mask & truth) / union) if union else 1.0


def exhaustive_check(spec, workers):
    tasks = []
    for n in spec["lengths"]:
        for p1 in spec["p1"]:
            for variant in spec["variants"]:
                config = BayesianConfig(**{**variant.get("bayesian", {}), "gamma": spec["gamma"]})
                for rep in range(spec["documents"]):
                    seed = deterministic_seed(spec["seed"], "exhaustive", n, p1, variant["name"], rep)
                    rng = np.random.default_rng(seed)
                    segments = int(rng.choice([0, 1, 2], p=[0.2, 0.5, 0.3]))
                    truth = (np.zeros(n, dtype=bool) if segments == 0 else
                             synthetic_mask(n, float(rng.uniform(0.2, 0.6)), segments, 1, rng))
                    green = (rng.random(n) < np.where(truth, p1, spec["gamma"])).astype(np.int64)
                    meta = {"n": n, "p1": p1, "variant": variant["name"], "replicate": rep, "segments": segments}
                    tasks.append((green, truth, config, spec["levels"], spec["samples"],
                                  deterministic_seed(spec["seed"], "exhaustive-draws", n, p1, variant["name"], rep), meta))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = [row for result in pool.map(_exhaustive_task, tasks, chunksize=4) for row in result]
    return pd.DataFrame(rows)


def _chunked_curve(draws, order, chunk=4096):
    total = np.zeros(len(order) + 1)
    for start in range(0, len(draws), chunk):
        part = draws[start:start + chunk]
        total += prefix_expected_iou(part, order) * len(part)
    return total / len(draws)


def _convergence_task(args):
    green, truth, config, sizes, repeats, reference, levels, seed, meta = args
    table = evidence_table(config, len(green))
    result = detect_offline(green, config, table=table, diagnostics=True)
    matrix = result.diagnostics["segment_probability"]
    marginal = result.watermark_probability
    order = posterior_order(marginal)
    n = len(green)
    nulls = np.cumsum(1 - marginal[order])
    feasible = {"D": np.ones(n + 1, dtype=bool)}
    for q in levels:
        feasible[f"F_q{q:g}"] = np.r_[True, nulls <= q * np.arange(1, n + 1)]
    ref_draws = sample_masks(green, matrix, table.tail, reference, np.random.default_rng(seed))
    ref_curve = _chunked_curve(ref_draws, order)
    del ref_draws
    hits = np.r_[0, np.cumsum(truth[order])]
    positives = truth.sum()

    def truth_iou(k):
        union = k + positives - hits[k]
        return hits[k] / union if union else 1.0

    ref_k = {rule: int(np.argmax(np.where(f, ref_curve, -np.inf))) for rule, f in feasible.items()}
    rows = []
    for size in sizes:
        for r in range(repeats):
            draws = sample_masks(green, matrix, table.tail, size,
                                 np.random.default_rng(deterministic_seed(seed, "convergence", size, r)))
            curve = prefix_expected_iou(draws, order)
            ranked = draws[:, order]
            z = ranked.sum(axis=1)
            for rule, f in feasible.items():
                k = int(np.argmax(np.where(f, curve, -np.inf)))
                kk = ref_k[rule]
                hit = ranked[:, :kk].sum(axis=1)
                per_draw = iou_matrix(float(kk), hit.astype(float), z.astype(float))
                rows.append({**meta, "rule": rule, "samples": size, "repeat": r, "k": k, "k_reference": kk,
                             "same_decision": bool(k == kk),
                             "regret": float(ref_curve[kk] - ref_curve[k]),
                             "estimate_error": float(curve[kk] - ref_curve[kk]),
                             "estimate_se": float(per_draw.std(ddof=1) / np.sqrt(size)) if size > 1 else np.nan,
                             "reference_eiou": float(ref_curve[kk]),
                             "truth_iou_change": float(truth_iou(k) - truth_iou(kk))})
    return rows


def convergence_check(spec, synthetic_spec, workers):
    documents = [d for d in synthetic_documents(synthetic_spec)
                 if (d.split == "mixed" and d.strata["replicate"] < spec["documents_per_config"])
                 or (d.split == "null" and d.strata["replicate"] < spec["null_documents"])]
    config = BayesianConfig(**{**synthetic_spec.get("bayesian", {}), "gamma": synthetic_spec["gamma"]})
    tasks = [(d.green, d.truth, config, spec["sizes"], spec["repeats"], spec["reference"], spec["levels"],
              deterministic_seed(spec["seed"], "convergence", d.doc_id),
              {"doc_id": d.doc_id, "config": d.strata["config"], "split": d.split}) for d in documents]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = [row for result in pool.map(_convergence_task, tasks, chunksize=1) for row in result]
    return pd.DataFrame(rows)


def _median_time(function, repeats):
    times = []
    for _ in range(repeats):
        start = perf_counter()
        value = function()
        times.append(perf_counter() - start)
    return float(np.median(times)), value


def runtime_check(spec):
    """Single-process timings. Evidence-table preparation is shared and reported apart."""
    rows = []
    for n in spec["lengths"]:
        config = BayesianConfig(gamma=spec["gamma"])
        start = perf_counter()
        table = evidence_table(config, n)
        preparation = perf_counter() - start
        for rep in range(spec["documents"]):
            rng = np.random.default_rng(deterministic_seed(spec["seed"], "runtime", n, rep))
            truth = synthetic_mask(n, 0.4, 3, 10, rng)
            green = (rng.random(n) < np.where(truth, 0.65, spec["gamma"])).astype(np.int64)
            r = spec["repeats"]
            t_plain, _ = _median_time(lambda: detect_offline(green, config, table=table), r)
            t_diag, result = _median_time(lambda: detect_offline(green, config, table=table, diagnostics=True), r)
            t_sample, draws = _median_time(lambda: sample_masks(
                green, result.diagnostics["segment_probability"], table.tail, spec["samples"],
                np.random.default_rng(rep)), r)
            t_context, context = _median_time(lambda: DecisionContext(result.watermark_probability, draws), r)
            t_curve, _ = _median_time(lambda: prefix_expected_iou(draws, context.order), r)
            context.prefix_eiou  # populate the shared curve once, as in the study
            row = {"n": n, "replicate": rep, "samples": spec["samples"], "evidence_table_seconds": preparation,
                   "offline_inference": t_plain, "offline_inference_with_diagnostics": t_diag,
                   "joint_sampling": t_sample, "ranking": t_context, "eiou_curve": t_curve}
            for rule in (Rule("A"), Rule("B"), Rule("C", 9.0), Rule("D"), Rule("E", 0.05), Rule("F", 0.05)):
                row[f"rule_{rule.name}"], _ = _median_time(lambda: context.decide(rule), r)
            row["wiser_default"], _ = _median_time(lambda: detect_wiser(green, spec["gamma"], WiserConfig()), r)
            rows.append(row)
    return pd.DataFrame(rows)


def _fresh_null_task(args):
    green, config, n = args
    from .posterior import posterior
    return posterior(green, config, table=evidence_table(config, n)).log_bayes_factor


def gate_validation(spec, workers):
    """Exceedance rate of the frozen gate thresholds on fresh nulls from a new seed namespace."""
    from .decision_study import benchmark_spec
    from .simulation import SimulationConfig, simulate
    rows = []
    for study in spec["studies"]:
        directory = ROOT / study
        meta = json.loads((directory / "metadata.json").read_text())
        study_spec = meta["spec"]
        gates = pd.read_csv(directory / "gate_calibration.csv")
        for n, part in gates.groupby("n"):
            n = int(n)
            if study_spec["experiment"] == "synthetic":
                gamma = study_spec["gamma"]
                config = BayesianConfig(**{**study_spec.get("bayesian", {}), "gamma": gamma})
                greens = [(np.random.default_rng(deterministic_seed(spec["seed"], study, "fresh-null", n, i)).random(n)
                           < gamma).astype(np.int64) for i in range(spec["documents"])]
            else:
                bench = benchmark_spec(study_spec)
                gamma = 0.5
                config = BayesianConfig(**{**bench.get("bayesian", {}), "gamma": gamma})
                case = SimulationConfig(n=n, layout="null", prevalence=0.0, delta=0.0, gamma=gamma)
                greens = [simulate(case, np.random.default_rng(deterministic_seed(spec["seed"], study, "fresh-null", n, i)))
                          .green.astype(np.int64) for i in range(spec["documents"])]
            with ProcessPoolExecutor(max_workers=workers) as pool:
                stats = np.array(list(pool.map(_fresh_null_task, [(g, config, n) for g in greens], chunksize=32)))
            for _, r in part.iterrows():
                hits = int(np.sum(stats > r["log_bf_threshold"]))
                low, high = _wilson(hits, len(stats))
                rows.append({"study": study, "n": n, "alpha": r["alpha"], "threshold": r["log_bf_threshold"],
                             "fresh_null_documents": len(stats), "rejections": hits, "fpr": hits / len(stats),
                             "fpr_low": low, "fpr_high": high})
    return pd.DataFrame(rows)


def _wilson(successes, trials, z=1.959964):
    p = successes / trials
    centre = (p + z * z / (2 * trials)) / (1 + z * z / trials)
    half = z * np.sqrt(p * (1 - p) / trials + z * z / (4 * trials * trials)) / (1 + z * z / trials)
    return float(centre - half), float(centre + half)


def summarise_checks(exhaustive, convergence, runtime):
    ex = exhaustive.groupby(["variant", "n", "rule"], as_index=False).agg(
        documents=("gap", "size"), prefix_is_global=("prefix_is_global", "mean"),
        mean_gap=("gap", "mean"), max_gap=("gap", "max"), mean_relative_gap=("relative_gap", "mean"),
        max_relative_gap=("relative_gap", "max"), mc_mean_gap=("mc_gap", "mean"), mc_max_gap=("mc_gap", "max"),
        mc_same_prefix=("mc_same_prefix", "mean"), global_contiguous=("global_is_contiguous", "mean"),
        global_truth_iou=("global_truth_iou", "mean"), prefix_truth_iou=("prefix_truth_iou", "mean"))
    conv = convergence.groupby(["rule", "samples"], as_index=False).agg(
        decisions=("regret", "size"), same_decision=("same_decision", "mean"), mean_regret=("regret", "mean"),
        p95_regret=("regret", lambda x: float(np.quantile(x, 0.95))), max_regret=("regret", "max"),
        rmse_estimate=("estimate_error", lambda x: float(np.sqrt(np.mean(np.square(x))))),
        mean_se=("estimate_se", "mean"), mean_abs_truth_iou_change=("truth_iou_change", lambda x: float(np.abs(x).mean())))
    run = runtime.drop(columns=["replicate"]).groupby(["n", "samples"], as_index=False).median()
    return ex, conv, run


def run_checks(spec, output, *, progress=print):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    workers = spec.get("workers") or max(1, (os.cpu_count() or 2) - 1)
    synthetic_spec = json.loads((ROOT / spec["synthetic_config"]).read_text())
    timings = {}
    progress("Exhaustive enumeration", flush=True)
    start = perf_counter()
    exhaustive = exhaustive_check(spec["exhaustive"], workers)
    timings["exhaustive"] = perf_counter() - start
    exhaustive.to_csv(output / "exhaustive.csv", index=False)
    progress("Monte Carlo convergence", flush=True)
    start = perf_counter()
    convergence = convergence_check(spec["convergence"], synthetic_spec, workers)
    timings["convergence"] = perf_counter() - start
    convergence.to_csv(output / "convergence.csv.gz", index=False)
    progress("Runtime", flush=True)
    runtime = runtime_check(spec["runtime"])
    runtime.to_csv(output / "runtime.csv", index=False)
    if "gate_validation" in spec:
        progress("Gate validation on fresh nulls", flush=True)
        start = perf_counter()
        gate_validation(spec["gate_validation"], workers).to_csv(output / "gate_validation.csv", index=False)
        timings["gate_validation"] = perf_counter() - start
    ex, conv, run = summarise_checks(exhaustive, convergence, runtime)
    ex.to_csv(output / "exhaustive_summary.csv", index=False)
    conv.to_csv(output / "convergence_summary.csv", index=False)
    run.to_csv(output / "runtime_summary.csv", index=False)
    (output / "metadata.json").write_text(json.dumps({"spec": spec, "timing_seconds": timings}, indent=1) + "\n")
    return output
