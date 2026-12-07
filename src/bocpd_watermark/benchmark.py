"""Reproducible paired Monte Carlo evaluation and numerical summaries."""

from dataclasses import asdict
import csv
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys
from time import perf_counter

import numpy as np
import scipy

from .bayes import BayesianConfig, detect_offline, detect_online
from .common import bayesian_fdr
from .evidence import evidence_table
from .metrics import bootstrap_mean, mask_metrics, onset_delays
from .simulation import SimulationConfig, deterministic_seed, simulate, randomized_pvalues
from .spot import SpotConfig, spot_from_pvalues


METHODS = ("bayes_offline", "bayes_online", "spot_estimated", "spot_oracle")


def write_csv(path, rows):
    if not rows:
        return
    with Path(path).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def experiment_configs(spec):
    if "cases" in spec:
        cases = [SimulationConfig(**case) for case in spec["cases"]]
    else:
        cases = []
        for n in spec["lengths"]:
            for layout in spec["layouts"]:
                if layout == "null":
                    cases.append(SimulationConfig(n=n, layout="null", prevalence=0, delta=0,
                                                  gamma=spec.get("gamma", 0.5)))
                    continue
                for prevalence in spec["prevalences"]:
                    for delta in spec["deltas"]:
                        cases.append(SimulationConfig(n=n, layout=layout, prevalence=prevalence,
                                                      delta=delta, gamma=spec.get("gamma", 0.5)))
    if not cases or len(set(cases)) != len(cases):
        raise ValueError("benchmark cases must be nonempty and unique")
    return cases


def _case_id(case):
    return f"{case.layout}_n{case.n}_pi{case.prevalence:g}_d{case.delta:g}_g{case.gamma:g}"


def summarize(rows, seed):
    groups = {}
    keys = ("case", "n", "layout", "prevalence", "delta", "gamma", "method", "level")
    for row in rows:
        key = tuple(row[name] for name in keys)
        groups.setdefault(key, []).append(row)
    summaries = []
    metrics = ("region_iou", "region_fdp", "region_recall", "token_iou", "token_fdp",
               "token_recall", "discoveries", "runtime_ms", "delay", "missed_region_fraction",
               "fraction_estimate", "fraction_error", "fraction_abs_error", "fallback")
    for key, group in groups.items():
        summary = dict(zip(keys, key))
        summary["replicates"] = len(group)
        for metric in metrics:
            rng = np.random.default_rng(deterministic_seed(seed, "bootstrap", key, metric))
            mean, low, high = bootstrap_mean([r[metric] for r in group], rng)
            label = metric.replace("_fdp", "_fdr")
            summary[label], summary[label + "_low"], summary[label + "_high"] = mean, low, high
        for target in ("region", "token"):
            summary[target + "_mfdr"] = sum(r[target + "_fp"] for r in group) / max(sum(r["discoveries"] for r in group), 1)
        total_regions = sum(r["region_count"] for r in group)
        summary["total_regions"] = total_regions
        summary["total_missed_regions"] = sum(r["missed_regions"] for r in group)
        summaries.append(summary)
    return summaries


def numerical_report(summaries, output):
    lines = [
        "SOFT RED–GREEN WATERMARK LOCALIZATION — NUMERICAL SUMMARY",
        "Region truth: positions within generating regions; token truth: realized watermark survival.",
        "FDR = mean replicate FDP; mFDR is pooled FP / pooled discoveries.",
        "IoU(empty, empty)=1. All-null cases are listed separately; null recall is undefined.",
        "Intervals shown below are 95% percentile bootstrap intervals over independent sequences.",
        "SPOT is adapted to randomized binary evidence; its fallback can select without passing its criterion.",
        "Bayesian levels and SPOT levels are not guarantees of equal achieved FDR.",
        "Runtime excludes shared evidence-table preparation, simulation, metrics and plotting.",
        "Online delay is conditional on detection, averaged within each document before aggregation.",
        "Only the online method's delay measures causal detection latency.",
        "", "PRIMARY OPERATING LEVEL: 0.05", "",
    ]
    primary = [row for row in summaries if np.isclose(row["level"], 0.05)]
    if not primary:
        primary = summaries
    for layout_null in (False, True):
        lines.append("ALL-NULL CONTROLS" if layout_null else "REGION EXPERIMENTS")
        for row in primary:
            if (row["layout"] == "null") != layout_null:
                continue
            lines.append(
                f"{row['case']} | {row['method']} | B={row['replicates']} | "
                f"IoU={row['region_iou']:.4f} [{row['region_iou_low']:.4f}, {row['region_iou_high']:.4f}] | "
                f"FDR={row['region_fdr']:.4f} [{row['region_fdr_low']:.4f}, {row['region_fdr_high']:.4f}] | "
                f"recall={row['region_recall']:.4f} | token IoU={row['token_iou']:.4f} | "
                f"token FDR={row['token_fdr']:.4f} | ms={row['runtime_ms']:.3f}"
            )
        lines.append("")
    lines += ["Full levels, uncertainty intervals, mFDR, delays, misses, fraction errors and fallback rates: summary.csv.",
              "Paired document-level measurements: replicates.csv. Figure data: figures/*.csv."]
    Path(output, "summary.txt").write_text("\n".join(lines) + "\n")


def run_benchmark(spec, output, *, progress=print):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if (output / "metadata.json").exists():
        raise FileExistsError(f"{output} already contains a run; choose a new output directory")
    cases = experiment_configs(spec)
    replicates = spec.get("replicates", 200)
    levels = spec.get("levels", [0.01, 0.05, 0.1, 0.2])
    if not isinstance(replicates, int) or replicates < 1:
        raise ValueError("replicates must be a positive integer")
    if not levels or len(set(levels)) != len(levels):
        raise ValueError("levels must be nonempty and unique")
    for level in levels:
        SpotConfig(level=level)
    base_seed = spec.get("seed", 20261207)
    configs = {case.gamma: BayesianConfig(**{**spec.get("bayesian", {}), "gamma": case.gamma}) for case in cases}
    tables, preparation = {}, {}
    for gamma, config in configs.items():
        max_n = max(case.n for case in cases if case.gamma == gamma)
        start = perf_counter()
        tables[gamma] = evidence_table(config, max_n)
        preparation[str(gamma)] = perf_counter() - start
    try:
        revision = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True, check=True).stdout)
    except (OSError, subprocess.CalledProcessError):
        revision, dirty = None, None
    metadata = {
        "spec": spec, "resolved_cases": [asdict(c) for c in cases],
        "bayesian": {str(g): asdict(c) for g, c in configs.items()},
        "python": sys.version, "numpy": np.__version__, "scipy": scipy.__version__,
        "platform": platform.platform(), "git_revision": revision, "git_dirty": dirty,
        "source_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in sorted(Path(__file__).parent.glob("*.py"))},
        "evidence_preparation_seconds": preparation, "status": "running",
        "oracle_fraction": "mean generating prevalence, not realized theta mean",
        "timing": "inference only; shared evidence preparation reported separately; SPOT includes p-value conversion",
        "ci": "95% percentile bootstrap of independent documents, 1000 resamples",
        "spot_reference": "https://arxiv.org/html/2608.14906v2#A3",
    }
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    rows = []
    start_run = perf_counter()
    for case in cases:
        config, table = configs[case.gamma], tables[case.gamma]
        case_id = _case_id(case)
        case_started = perf_counter()
        for rep in range(replicates):
            seed = deterministic_seed(base_seed, asdict(case), rep, "observations")
            jitter_seed = deterministic_seed(base_seed, asdict(case), rep, "randomized-pvalues")
            sequence = simulate(case, np.random.default_rng(seed))
            timer = perf_counter()
            p = randomized_pvalues(sequence.green, case.gamma, np.random.default_rng(jitter_seed))
            p_time = perf_counter() - timer
            timer = perf_counter()
            offline = detect_offline(sequence.green, config, table=table)
            offline_time = perf_counter() - timer
            timer = perf_counter()
            online = detect_online(sequence.green, config, table=table, p_values=p)
            online_time = perf_counter() - timer
            if rep == 0:
                cp_truth = np.r_[False, sequence.prevalence[1:] != sequence.prevalence[:-1]]
                selected_est = spot_from_pvalues(p, SpotConfig(level=0.05))
                selected_oracle = spot_from_pvalues(p, SpotConfig(level=0.05), oracle_fraction=sequence.oracle_fraction)
                # Examples are always replicate zero, selected independently of outcomes.
                np.savez_compressed(output / f"example_{case_id}.npz", green=sequence.green, region=sequence.region_mask,
                    theta=sequence.theta, phi=sequence.phi, p=p, cp_truth=cp_truth,
                    offline_phi=offline.phi_mean, online_phi=online.phi_mean,
                    offline_cp=offline.changepoint_probability, online_cp=online.changepoint_probability,
                    offline_selected=bayesian_fdr(1-offline.watermark_probability, 0.05),
                    online_selected=online.watermark_probability >= 0.95,
                    spot_estimated=selected_est.selected, spot_oracle=selected_oracle.selected)
            for level in levels:
                for method in METHODS:
                    timer = perf_counter()
                    fraction = fraction_error = fallback = surrogate = threshold = np.nan
                    if method == "bayes_offline":
                        selected = bayesian_fdr(1 - offline.watermark_probability, level)
                        runtime = offline_time + perf_counter() - timer
                    elif method == "bayes_online":
                        selected = online.watermark_probability >= 1 - level
                        runtime = online_time + perf_counter() - timer
                    else:
                        spot = spot_from_pvalues(p, SpotConfig(level=level),
                            oracle_fraction=sequence.oracle_fraction if method == "spot_oracle" else None)
                        runtime = p_time + perf_counter() - timer
                        selected, fraction = spot.selected, spot.fraction_estimate
                        fraction_error = fraction - sequence.oracle_fraction
                        fallback, surrogate, threshold = int(spot.fallback), spot.surrogate_fdr, spot.threshold_pvalue
                    region = mask_metrics(selected, sequence.region_mask)
                    token = mask_metrics(selected, sequence.theta)
                    delays = onset_delays(selected, sequence.region_mask)
                    detected = np.isfinite(delays)
                    row = {
                        "case": case_id, "n": case.n, "layout": case.layout, "prevalence": case.prevalence,
                        "delta": case.delta, "gamma": case.gamma, "method": method, "level": level,
                        "replicate": rep, "seed": seed, "jitter_seed": jitter_seed,
                        "oracle_fraction": sequence.oracle_fraction, "realized_fraction": float(sequence.theta.mean()),
                        "discoveries": region["discoveries"], "runtime_ms": 1000 * runtime,
                        "delay": float(delays[detected].mean()) if np.any(detected) else np.nan,
                        "missed_region_fraction": float(np.mean(~detected)) if delays.size else np.nan,
                        "region_count": len(delays), "missed_regions": int(np.sum(~detected)),
                        "fraction_estimate": fraction, "fraction_error": fraction_error,
                        "fraction_abs_error": abs(fraction_error), "fallback": fallback,
                        "surrogate_fdr": surrogate, "threshold_pvalue": threshold,
                    }
                    for target, metrics in (("region", region), ("token", token)):
                        row.update({f"{target}_{key}": value for key, value in metrics.items() if key != "discoveries"})
                    rows.append(row)
            if (rep + 1) % 50 == 0:
                progress(f"{case_id}: {rep + 1}/{replicates} replicates", flush=True)
        progress(f"Completed {case_id} ({perf_counter() - case_started:.1f}s)", flush=True)
        write_csv(output / "replicates.csv", rows)
    summary = summarize(rows, base_seed)
    write_csv(output / "summary.csv", summary)
    numerical_report(summary, output)
    metadata.update(status="complete", elapsed_seconds=perf_counter() - start_run, rows=len(rows))
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return summary
