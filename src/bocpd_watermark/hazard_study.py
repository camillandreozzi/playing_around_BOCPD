"""Separate duration-family selection, with untouched downstream test data."""

from dataclasses import asdict
import hashlib
from itertools import product
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from .bayes import BayesianConfig
from .benchmark import write_csv
from .calibration import choose_candidate
from .evidence import evidence_table
from .hazards import HazardConfig, batch_online_probabilities, hazard_grid
from .metrics import bootstrap_mean, mask_metrics, onset_delays
from .simulation import SimulationConfig, deterministic_seed, simulate


POSTERIOR_LEVELS = (0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.2, 0.3, 0.5)
FAMILIES = ("constant", "minimum", "negative_binomial", "weibull", "mixture")


def study_cases(n, gamma, count_null, count_signal):
    panel = [SimulationConfig(n=n, gamma=gamma, layout=l, prevalence=p, delta=d)
             for l, p, d in product(("single", "multiple", "short", "full"),
                                     (0.25, 0.5, 1.0), (0.5, 1.0, 2.0))]
    return ([SimulationConfig(n=n, gamma=gamma, layout="null", prevalence=0.0, delta=0.0)] * count_null
            + [panel[i % len(panel)] for i in range(count_signal)])


def sample_batches(cases, seed, split, batch_size):
    for start in range(0, len(cases), batch_size):
        samples, manifest = [], []
        for i, case in enumerate(cases[start:start+batch_size], start):
            sample_seed = deterministic_seed(seed, "hazard_study", split, case.n, case.gamma, i)
            samples.append(simulate(case, np.random.default_rng(sample_seed)))
            manifest.append({"split": split, "index": i, "seed": sample_seed, **asdict(case)})
        yield samples, manifest


def calibration_records(n, gamma, cases, seed, grid, table, batch_size, progress):
    totals = np.zeros((len(grid), len(POSTERIOR_LEVELS), 3))
    counts = [sum(c.layout != "null" for c in cases), sum(c.layout == "null" for c in cases)]
    manifest = []
    for samples, batch_manifest in sample_batches(cases, seed, "calibration", batch_size):
        scores = batch_online_probabilities(np.array([s.green for s in samples]), grid, table)
        truth = np.array([s.region_mask for s in samples])
        is_signal = np.any(truth, axis=1)
        for j, level in enumerate(POSTERIOR_LEVELS):
            selected = scores >= 1 - level
            tp = np.sum(selected & truth[None], axis=2)
            fp = np.sum(selected & ~truth[None], axis=2)
            iou = tp / np.maximum(truth.sum(axis=1)[None] + fp, 1)
            fdp = fp / np.maximum(tp + fp, 1)
            totals[:, j, 0] += iou[:, is_signal].sum(axis=1)
            totals[:, j, 1] += fdp[:, is_signal].sum(axis=1)
            totals[:, j, 2] += ((tp + fp)[:, ~is_signal] > 0).sum(axis=1)
        manifest.extend(batch_manifest)
        progress(f"Hazard calibration n={n}: {len(manifest)}/{len(cases)}", flush=True)
    records = []
    for family in FAMILIES:
        records.append({"n": n, "gamma": gamma, "family": family, "candidate": 0,
                        "parameters": {"abstain": True}, "signal_iou": 0., "signal_fdr": 0., "null_fdr": 0.})
    for i, hazard in enumerate(grid):
        for j, level in enumerate(POSTERIOR_LEVELS):
            iou, fdr, null = totals[i, j] / [counts[0], counts[0], counts[1]]
            records.append({"n": n, "gamma": gamma, "family": hazard.family,
                "candidate": 1 + i * len(POSTERIOR_LEVELS) + j,
                "parameters": {"hazard": hazard.parameters(), "level": level},
                "signal_iou": float(iou), "signal_fdr": float(fdr), "null_fdr": float(null)})
    return records, manifest


def validate_choices(cases, seed, choices, table, batch_size, progress):
    unique = {json.dumps(r["parameters"]["hazard"], sort_keys=True): HazardConfig(**r["parameters"]["hazard"])
              for r in choices if not r["parameters"].get("abstain")}
    # Include fixed h=.01 as a duration control, calibrated on the same split.
    keys, grid = list(unique), list(unique.values())
    rows, manifest = [], []
    for samples, batch_manifest in sample_batches(cases, seed, "validation", batch_size):
        scores = (batch_online_probabilities(np.array([s.green for s in samples]), grid, table)
                  if grid else None)
        for choice in choices:
            params = choice["parameters"]
            k = None if params.get("abstain") else keys.index(json.dumps(params["hazard"], sort_keys=True))
            for j, (sample, info) in enumerate(zip(samples, batch_manifest)):
                mask = (np.zeros(len(sample.green), dtype=bool) if k is None
                        else scores[k, j] >= 1 - params["level"])
                metric = mask_metrics(mask, sample.region_mask)
                delays = onset_delays(mask, sample.region_mask)
                finite = np.isfinite(delays)
                rows.append({**info, "family": choice["family"], "level": choice["level"],
                    "candidate": choice["candidate"], "parameters": params,
                    "region_iou": metric["iou"], "region_fdp": metric["fdp"],
                    "region_recall": metric["recall"], "discoveries": metric["discoveries"],
                    "delay": float(delays[finite].mean()) if np.any(finite) else np.nan,
                    "missed_region_fraction": float(np.mean(~finite)) if delays.size else np.nan})
        manifest.extend(batch_manifest)
        progress(f"Hazard validation n={cases[0].n}: {len(manifest)}/{len(cases)}", flush=True)
    return rows, manifest


def summarize_validation(rows, seed):
    groups = {}
    for row in rows:
        # Aggregate both per length and with equal document weight over lengths.
        for n in (row["n"], "pooled"):
            key = (n, row["family"], row["level"], "null" if row["layout"] == "null" else "signal")
            groups.setdefault(key, []).append(row)
    result = []
    for (n, family, level, population), group in groups.items():
        record = {"n": n, "family": family, "level": level, "population": population, "replicates": len(group)}
        for metric in ("region_iou", "region_fdp", "region_recall", "delay", "missed_region_fraction"):
            rng = np.random.default_rng(deterministic_seed(seed, "hazard_bootstrap", n, family, level, population, metric))
            mean, low, high = bootstrap_mean([r[metric] for r in group], rng)
            label = metric.replace("fdp", "fdr")
            record.update({label: mean, label + "_low": low, label + "_high": high})
        result.append(record)
    return result


def choose_family(summary, primary):
    scores = []
    for i, family in enumerate(FAMILIES):
        signal = next(r for r in summary if r["n"] == "pooled" and r["family"] == family
                      and r["level"] == primary and r["population"] == "signal")
        null = next(r for r in summary if r["n"] == "pooled" and r["family"] == family
                    and r["level"] == primary and r["population"] == "null")
        scores.append({"family": family, "candidate": i + 1, "signal_iou": signal["region_iou"],
                       "signal_fdr": signal["region_fdr"], "null_fdr": null["region_fdr"]})
    scores.insert(0, {"family": "abstain", "candidate": 0, "signal_iou": 0., "signal_fdr": 0., "null_fdr": 0.})
    return choose_candidate(scores, primary), scores


def run_hazard_study(spec, output, *, progress=print):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if (output / "metadata.json").exists():
        raise FileExistsError(f"{output} already contains a study")
    seed, gamma = spec.get("seed", 20261210), spec.get("gamma", 0.5)
    levels, primary = spec.get("levels", [0.01, 0.05, 0.1, 0.2]), spec.get("primary_level", 0.05)
    if primary not in levels or len(set(levels)) != len(levels) or any(not 0 < x < 1 for x in levels):
        raise ValueError("need unique levels in (0,1) including primary_level")
    lengths = spec.get("lengths", [256, 1024])
    if not lengths or len(set(lengths)) != len(lengths):
        raise ValueError("lengths must be nonempty and unique")
    for split in ("calibration", "validation"):
        if any(not isinstance(spec[split][k], int) or spec[split][k] < 1 for k in ("null_replicates", "signal_replicates")):
            raise ValueError("split counts must be positive integers")
    batch_size = spec.get("batch_size", 16)
    if not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("batch_size must be positive")
    config = BayesianConfig(**{**spec.get("bayesian", {}), "gamma": gamma})
    grid = hazard_grid()
    metadata = {"spec": spec, "bayesian": asdict(config), "status": "running",
        "hazards": [h.parameters() for h in grid], "posterior_levels": POSTERIOR_LEVELS,
        "source_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in sorted(Path(__file__).parent.glob("*.py"))},
        "selection_rule": "Within family/length/target maximize calibration signal IoU with signal FDR and null discovery probability <= target. Select one family at primary target using pooled validation IoU with both pooled errors <= primary target. Abstain if none feasible.",
        "validation_ci": "95% document bootstrap conditional on calibration; validation selects the family and is not final test performance",
        "initial_condition": "position zero begins a new regime; same convention for all duration models"}
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    timer = perf_counter()
    all_candidates, all_choices, all_manifest, all_rows = [], [], [], []
    for n in lengths:
        table = evidence_table(config, n)
        counts = spec["calibration"]
        cases = study_cases(n, gamma, counts["null_replicates"], counts["signal_replicates"])
        records, manifest = calibration_records(n, gamma, cases, seed, grid, table, batch_size, progress)
        choices = []
        for family in FAMILIES + ("fixed_100",):
            subset = [r for r in records if r["family"] == family] if family != "fixed_100" else [
                r for r in records if r["family"] == "constant" and (r["parameters"].get("abstain")
                    or r["parameters"]["hazard"] == {"family": "constant", "mean": 100})]
            for level in levels:
                choices.append({**choose_candidate(subset, level), "family": family, "level": level})
        all_candidates.extend(records)
        all_choices.extend(choices)
        all_manifest.extend(manifest)
        counts = spec["validation"]
        cases = study_cases(n, gamma, counts["null_replicates"], counts["signal_replicates"])
        rows, manifest = validate_choices(cases, seed, choices, table, batch_size, progress)
        all_rows.extend(rows)
        all_manifest.extend(manifest)
        write_csv(output / "calibration_candidates.csv", all_candidates)
        write_csv(output / "calibration_selected.csv", all_choices)
        write_csv(output / "sequences.csv", all_manifest)
        write_csv(output / "validation_replicates.csv", all_rows)
    summary = summarize_validation(all_rows, seed)
    winner, ranking = choose_family(summary, primary)
    selected = []
    for choice in all_choices:
        if choice["family"] == winner["family"] or (winner["family"] == "abstain" and choice["family"] == "constant"):
            params = choice["parameters"] if winner["family"] != "abstain" else {"abstain": True}
            selected.append({"n": choice["n"], "gamma": choice["gamma"], "method": "bayes_online",
                "candidate": choice["candidate"] if winner["family"] != "abstain" else 0,
                "parameters": params, "signal_iou": choice["signal_iou"] if winner["family"] != "abstain" else 0.,
                "signal_fdr": choice["signal_fdr"] if winner["family"] != "abstain" else 0.,
                "null_fdr": choice["null_fdr"] if winner["family"] != "abstain" else 0., "level": choice["level"]})
    artifact = {"format_version": 1, "study_seed": seed, "primary_level": primary,
                "family": winner["family"], "bayesian": asdict(config), "choices": selected,
                "source_sha256": metadata["source_sha256"],
                "selection_rule": metadata["selection_rule"]}
    (output / "selected_online.json").write_text(json.dumps(artifact, indent=2) + "\n")
    write_csv(output / "validation_summary.csv", summary)
    write_csv(output / "family_ranking.csv", ranking)
    lines = ["ONLINE HAZARD STUDY", metadata["selection_rule"],
             "Validation is for selection; final comparison uses fresh evaluation seeds.",
             f"Primary target: {primary}; selected family: {winner['family']}", "",
             "Pooled validation at primary target: family | signal IoU | signal FDR | null discovery probability"]
    lines += [f"{r['family']} | {r['signal_iou']:.4f} | {r['signal_fdr']:.4f} | {r['null_fdr']:.4f}" for r in ranking]
    lines += ["", "Frozen online choices (thresholds were fitted on calibration, not validation):"]
    lines += [f"n={r['n']}, target={r['level']}: {json.dumps(r['parameters'], sort_keys=True)}" for r in selected]
    (output / "summary.txt").write_text("\n".join(lines) + "\n")
    metadata.update(status="complete", elapsed_seconds=perf_counter() - timer,
                    selected_family=winner["family"], sequence_count=len(all_manifest))
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    make_hazard_figures(output, summary, ranking, all_choices, primary)
    progress(f"Hazard study complete: {winner['family']}; frozen parameters: {output / 'selected_online.json'}", flush=True)
    return artifact


def make_hazard_figures(output, summary, ranking, choices, primary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    directory = Path(output) / "figures"
    directory.mkdir(exist_ok=True)
    families = FAMILIES + ("fixed_100",)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), layout="constrained")
    for ax, metric, population, title in zip(axes, ("region_iou", "region_fdr", "region_fdr"),
            ("signal", "signal", "null"), ("Signal-region IoU", "Signal-region FDR", "All-null discovery probability")):
        rows = [next(r for r in summary if r["n"] == "pooled" and r["family"] == f
                     and r["level"] == primary and r["population"] == population) for f in families]
        y = np.array([r[metric] for r in rows])
        err = np.maximum(0, [[r[metric] - r[metric + "_low"] for r in rows],
                              [r[metric + "_high"] - r[metric] for r in rows]])
        ax.bar(np.arange(len(rows)), y, yerr=err, capsize=3, color="#2166ac")
        ax.set_xticks(np.arange(len(rows)), families, rotation=40, ha="right", fontsize=8)
        ax.set_title(title)
        if metric == "region_fdr":
            ax.axhline(primary, ls="--", color="black", label="Selection target")
            ax.legend(fontsize=8)
    fig.suptitle("Hazard-family validation after independent calibration; 95% bootstrap intervals")
    for suffix in ("png", "pdf"):
        fig.savefig(directory / f"family_comparison.{suffix}", dpi=180, bbox_inches="tight")
    plt.close(fig)
    write_csv(directory / "family_comparison.csv", [r for r in summary if r["n"] == "pooled" and r["level"] == primary])
    lengths = sorted({r["n"] for r in choices})
    fig, axes = plt.subplots(1, len(lengths), figsize=(7 * len(lengths), 4.5), squeeze=False, layout="constrained")
    curve_rows = []
    for ax, n in zip(axes.flat, lengths):
        r = np.arange(1, n + 1)
        for choice in choices:
            if choice["n"] != n or choice["level"] != primary or choice["parameters"].get("abstain"):
                continue
            h = HazardConfig(**choice["parameters"]["hazard"])(r)
            ax.plot(r, h, label=choice["family"])
            curve_rows.extend({"n": n, "family": choice["family"], "run_length": int(t), "hazard": float(v)} for t, v in zip(r, h))
        ax.set(title=f"Calibrated hazards, n={n}", xlabel="Previous run length", ylabel="P(regime ends)", yscale="symlog")
        ax.set_yscale("symlog", linthresh=0.001)
        ax.legend(fontsize=8)
    for suffix in ("png", "pdf"):
        fig.savefig(directory / f"hazard_curves.{suffix}", dpi=180, bbox_inches="tight")
    plt.close(fig)
    write_csv(directory / "hazard_curves.csv", curve_rows)
