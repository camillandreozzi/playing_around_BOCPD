"""Independent simulation calibration shared by every benchmark method.

Fit once per (n, gamma) on a fixed, diverse scenario panel. Evaluation labels
never enter this module. Select maximal mean non-null region IoU subject to
empirical non-null region FDR and all-null discovery probability <= target.
This is a held-out empirical operating-point choice, not an FDR theorem.
"""

from dataclasses import asdict
from itertools import product
from time import perf_counter

import numpy as np

from .aligator import AolConfig, detect_aol
from .bayes import detect_offline, detect_online
from .common import bayesian_fdr
from .metrics import mask_metrics
from .simulation import SimulationConfig, deterministic_seed, simulate
from .wiser import WiserConfig, detect_wiser


METHODS = ("bayes_offline", "bayes_online", "wiser", "aol")


def candidate_grid(gamma):
    levels = [0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.2, 0.3, 0.5]
    return {
        "bayes_offline": [{"abstain": True}] + [{"level": x} for x in levels],
        "bayes_online": [{"abstain": True}] + [{"level": x} for x in levels],
        "wiser": [{"abstain": True}] + [asdict(WiserConfig(block_factor=b, screen_level=a, rho=r))
                    for b, a, r in product([0.5, 1.0, 2.0], [0.01, 0.05, 0.2, 0.5, 0.9, 0.99], [0.25, 0.5])],
        "aol": [{"abstain": True}] + [{"threshold": float(x)} for x in np.linspace(gamma, 1, 21)],
    }


def choose_candidate(records, target):
    """First grid entry breaks exact ties; abstention is always feasible."""
    feasible = [r for r in records if r["signal_fdr"] <= target and r["null_fdr"] <= target]
    return max(feasible, key=lambda r: (r["signal_iou"], -r["signal_fdr"], -r["candidate"]))


def fit_calibration(n, gamma, config, table, levels, seed, *, null_replicates=100,
                    signal_replicates=200, progress=print, online_choices=None):
    if any(not isinstance(x, int) or x < 1 for x in (null_replicates, signal_replicates)):
        raise ValueError("calibration replicate counts must be positive integers")
    grid = candidate_grid(gamma)
    if online_choices is not None:
        if set(online_choices) != set(levels):
            raise ValueError("frozen online choices must cover every requested level")
        grid.pop("bayes_online")
    totals = {method: np.zeros((len(candidates), 3)) for method, candidates in grid.items()}
    manifest = []
    panel = [SimulationConfig(n=n, gamma=gamma, layout=l, prevalence=p, delta=d)
             for l, p, d in product(["single", "multiple", "short", "full"], [0.25, 0.5, 1.0], [0.5, 1.0, 2.0])]
    timer = perf_counter()
    for index in range(null_replicates + signal_replicates):
        is_null = index < null_replicates
        case = (SimulationConfig(n=n, gamma=gamma, layout="null", prevalence=0.0, delta=0.0)
                if is_null else panel[(index - null_replicates) % len(panel)])
        sample_seed = deterministic_seed(seed, "calibration", n, gamma, index)
        sample = simulate(case, np.random.default_rng(sample_seed))
        offline = detect_offline(sample.green, config, table=table)
        online = detect_online(sample.green, config, table=table) if online_choices is None else None
        aol = detect_aol(sample.green, gamma)
        manifest.append({"n": n, "gamma": gamma, "index": index, "seed": sample_seed,
                         "layout": case.layout, "prevalence": case.prevalence, "delta": case.delta})
        for method, candidates in grid.items():
            for j, candidate in enumerate(candidates):
                if candidate.get("abstain"):
                    continue  # Non-null IoU and both errors are zero.
                if method == "bayes_offline":
                    selected = bayesian_fdr(1 - offline.watermark_probability, candidate["level"])
                elif method == "bayes_online":
                    selected = online.watermark_probability >= 1 - candidate["level"]
                elif method == "aol":
                    selected = (aol.scores > candidate["threshold"]) & (aol.coverage > 0)
                else:
                    selected = detect_wiser(sample.green, gamma, WiserConfig(**candidate)).selected
                if is_null:
                    totals[method][j, 2] += bool(np.any(selected))
                else:
                    result = mask_metrics(selected, sample.region_mask)
                    totals[method][j, :2] += [result["iou"], result["fdp"]]
        if (index + 1) % 50 == 0:
            progress(f"Calibration n={n}: {index + 1}/{null_replicates + signal_replicates}", flush=True)
    records, choices = [], {}
    for method, candidates in grid.items():
        method_records = []
        for j, candidate in enumerate(candidates):
            values = totals[method][j] / [signal_replicates, signal_replicates, null_replicates]
            record = {"n": n, "gamma": gamma, "method": method, "candidate": j,
                      "parameters": candidate, "signal_iou": float(values[0]),
                      "signal_fdr": float(values[1]), "null_fdr": float(values[2])}
            records.append(record)
            method_records.append(record)
        for level in levels:
            choices[(method, level)] = dict(choose_candidate(method_records, level), level=level)
    if online_choices is not None:
        for level in levels:
            record = dict(online_choices[level])
            choices[("bayes_online", level)] = record
            records.append({key: value for key, value in record.items() if key != "level"})
    return choices, records, manifest, perf_counter() - timer
