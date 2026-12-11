"""Aggregation of a decision-rule study: macro/micro tables, paired bootstrap
differences, matched-FDR frontiers, calibration and document-level detection.

Localisation metrics are reported for mixed documents; all-null documents are
summarised separately (their only error is a false discovery). Bootstrap
intervals resample evaluation documents with replacement, using the same
resampling weights for every method in a group, so differences are paired.
They are conditional on the frozen calibration.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .decisions import BFDR_LEVELS
from .simulation import deterministic_seed

MACRO = ("iou", "f1", "precision", "recall", "fdp", "fpr", "fnr", "prop_error", "boundary_f1", "boundary_mae",
         "boundary_missed", "boundary_spurious", "detected", "R", "posterior_bfdr", "posterior_eiou",
         "token_iou", "token_fdp", "token_recall")
CI_METRICS = ("iou", "fdp", "recall", "precision", "f1", "detected")
FDR_TARGETS = (0.01, 0.025, 0.05, 0.10, 0.15, 0.20)
BFDR_BINS = np.array([0, 0.0025, 0.005, 0.01, 0.02, 0.03, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 1.0])
NA_VALUES = ["", "nan", "NaN", "None"]


def read_table(path, **kwargs):
    """Read a study CSV; the label 'null' (all-null documents) must not become NaN."""
    return pd.read_csv(path, keep_default_na=False, na_values=NA_VALUES, **kwargs)


def _weights(size, resamples, seed):
    """Multinomial bootstrap counts (resamples, size); shared by all methods in a group."""
    rng = np.random.default_rng(seed)
    return rng.multinomial(size, np.full(size, 1.0 / size), size=resamples).astype(float)


def _boot_mean(weights, matrix):
    """Bootstrap means of each column, ignoring NaN entries (undefined metrics)."""
    defined = np.isfinite(matrix)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (weights @ np.where(defined, matrix, 0.0)) / (weights @ defined)


def _ci(values):
    values = values[np.isfinite(values)]
    if not values.size:
        return np.nan, np.nan
    low, high = np.quantile(values, [0.025, 0.975])
    return float(low), float(high)


def _micro(group):
    tp, fp, fn, R = (group[c].sum() for c in ("tp", "fp", "fn", "R"))
    negatives = (group["n"] - group["tp"] - group["fn"]).sum()
    return {
        "micro_precision": tp / R if R else np.nan, "micro_recall": tp / (tp + fn) if tp + fn else np.nan,
        "micro_iou": tp / (tp + fp + fn) if tp + fp + fn else 1.0,
        "micro_f1": 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 1.0,
        "micro_fdr": fp / max(R, 1), "micro_fpr": fp / negatives if negatives else np.nan,
    }


def summarise(rows, group_columns, resamples, seed, label):
    """One row per (group, method, setting): macro means with CIs, micro, and conditional metrics."""
    out = []
    for key, group in rows.groupby(group_columns, sort=False, dropna=False):
        key = key if isinstance(key, tuple) else (key,)
        docs = group["doc_id"].unique()
        weights = _weights(len(docs), resamples, deterministic_seed(seed, label, [str(k) for k in key]))
        for (method, setting), sub in group.groupby(["method", "setting"], sort=False):
            sub = sub.set_index("doc_id").loc[docs]
            record = dict(zip(group_columns, key))
            record.update(method=method, family=sub["family"].iloc[0], parameter=sub["parameter"].iloc[0],
                          setting=setting, documents=len(sub))
            for metric in MACRO:
                record[metric] = float(sub[metric].mean())
                record[metric + "_defined"] = int(sub[metric].notna().sum())
            boot = _boot_mean(weights, sub[list(CI_METRICS)].to_numpy(dtype=float))
            for j, metric in enumerate(CI_METRICS):
                record[metric + "_low"], record[metric + "_high"] = _ci(boot[:, j])
            record.update(_micro(sub))
            hit = sub[sub["R"] > 0]
            record.update(discovering_documents=len(hit),
                          cond_iou=float(hit["iou"].mean()) if len(hit) else np.nan,
                          cond_precision=float(hit["precision"].mean()) if len(hit) else np.nan,
                          cond_recall=float(hit["recall"].mean()) if len(hit) else np.nan,
                          cond_fdp=float(hit["fdp"].mean()) if len(hit) else np.nan)
            out.append(record)
    return pd.DataFrame(out)


def comparisons(levels, alphas, methods):
    pairs = []
    settings = ["none"] + [f"gate{a:g}" for a in alphas]
    for s in settings:
        for q in levels:
            pairs.append((f"F_q{q:g}", s, f"E_q{q:g}", s))
        pairs += [("D", s, "E_q0.05", s), ("D", s, "B", s), ("F_q0.05", s, "B", s), ("F_q0.2", s, "D", s),
                  ("F_q0.05", s, "C_cost19", s), ("D", s, "C_cost9", s)]
    for m in ("B", "D", "E_q0.05", "F_q0.05", "F_q0.2"):
        for a in alphas:
            pairs.append((m, f"gate{a:g}", m, "none"))
    for a in alphas:
        for m in ("E_q0.05", "F_q0.05", "F_q0.2", "D"):
            pairs.append((m, f"gate{a:g}", f"wiser_cal{a:g}", f"gate{a:g}"))
    for m in ("E_q0.05", "F_q0.05", "D"):
        pairs.append((m, "none", "wiser_default", "none"))
    for t in (0.01, 0.05, 0.1, 0.2):
        if f"bench_bayes_t{t:g}" in methods:
            pairs += [(f"bench_bayes_t{t:g}", "none", f"bench_wiser_t{t:g}", "none"),
                      ("F_q0.05", "none", f"bench_bayes_t{t:g}", "none")]
    return [p for p in pairs if p[0] in methods and p[2] in methods]


def paired_differences(rows, group_columns, pairs, resamples, seed, metrics=("iou", "fdp", "recall", "f1", "R", "detected")):
    out = []
    for key, group in rows.groupby(group_columns, sort=False, dropna=False):
        key = key if isinstance(key, tuple) else (key,)
        tables = {m: group.pivot_table(index="doc_id", columns=["method", "setting"], values=m, dropna=False)
                  for m in metrics}
        docs = tables[metrics[0]].index
        weights = _weights(len(docs), resamples, deterministic_seed(seed, "paired", [str(k) for k in key]))
        for a, sa, b, sb in pairs:
            if (a, sa) not in tables[metrics[0]].columns or (b, sb) not in tables[metrics[0]].columns:
                continue
            record = dict(zip(group_columns, key))
            record.update(method_a=a, setting_a=sa, method_b=b, setting_b=sb, documents=len(docs),
                          masks_differ=float(np.mean(
                              (tables["R"][(a, sa)].to_numpy() != tables["R"][(b, sb)].to_numpy())
                              | (tables["iou"][(a, sa)].to_numpy() != tables["iou"][(b, sb)].to_numpy()))))
            for m in metrics:
                diff = (tables[m][(a, sa)] - tables[m][(b, sb)]).to_numpy(dtype=float)
                record[m + "_a"] = float(np.nanmean(tables[m][(a, sa)]))
                record[m + "_b"] = float(np.nanmean(tables[m][(b, sb)]))
                record[m + "_diff"] = float(np.nanmean(diff))
                record[m + "_diff_low"], record[m + "_diff_high"] = _ci(_boot_mean(weights, diff[:, None])[:, 0])
            out.append(record)
    return pd.DataFrame(out)


# --------------------------------------------------------------------------- frontiers

def _family_curves(frontier, family, index, positives, passed):
    R = frontier[f"{family}_R"][index] * passed[:, None]
    tp = frontier[f"{family}_tp"][index] * passed[:, None]
    P = positives[:, None]
    union = R + P - tp
    with np.errstate(invalid="ignore", divide="ignore"):
        iou = np.where(union > 0, tp / np.maximum(union, 1), 1.0)
        recall = np.where(P > 0, tp / np.maximum(P, 1), np.nan)
    fdp = (R - tp) / np.maximum(R, 1)
    return iou, fdp, recall, (R > 0).astype(float)


def frontier_tables(output, documents, alphas, resamples, seed, configs_column="config"):
    data = np.load(output / "frontier.npz")
    ids = list(data["doc_ids"])
    position = {d: i for i, d in enumerate(ids)}
    grids = {"E": data["q_grid"], "F": data["q_grid"], "T": data["t_grid"]}
    curves, matched = [], []
    settings = [("none", None)] + [(f"gate{a:g}", a) for a in alphas]
    groups = [("all", documents[documents["split"] == "mixed"])]
    groups += [(c, g) for c, g in documents[documents["split"] == "mixed"].groupby(configs_column)]
    for setting, alpha in settings:
        for group_name, docs in groups:
            index = np.array([position[d] for d in docs["doc_id"]])
            positives = docs["positives"].to_numpy(dtype=float)
            passed = (np.ones(len(docs)) if alpha is None else docs[f"gate_passed_{alpha:g}"].to_numpy(dtype=float))
            weights = _weights(len(docs), resamples, deterministic_seed(seed, "frontier", group_name, setting))
            boot = {}
            for family in ("E", "F", "T"):
                iou, fdp, recall, detected = _family_curves(data, family, index, positives, passed)
                R = data[f"{family}_R"][index] * passed[:, None]
                tp = data[f"{family}_tp"][index] * passed[:, None]
                for g, parameter in enumerate(grids[family]):
                    curves.append({"setting": setting, "group": group_name, "family": family,
                                   "parameter": float(parameter), "iou": float(iou[:, g].mean()),
                                   "fdr": float(fdp[:, g].mean()), "recall": float(np.nanmean(recall[:, g])),
                                   "detected": float(detected[:, g].mean()), "R": float(R[:, g].mean()),
                                   "micro_precision": float(tp[:, g].sum() / R[:, g].sum()) if R[:, g].sum() else np.nan,
                                   "micro_recall": float(tp[:, g].sum() / positives.sum())})
                boot[family] = (_boot_mean(weights, iou), _boot_mean(weights, fdp), iou.mean(0), fdp.mean(0))
            for target in FDR_TARGETS:
                best = {}
                for family, (b_iou, b_fdr, p_iou, p_fdr) in boot.items():
                    point = np.max(np.where(p_fdr <= target, p_iou, 0.0))
                    draws = np.max(np.where(b_fdr <= target, b_iou, 0.0), axis=1)
                    best[family] = (point, draws)
                for a, b in (("F", "E"), ("F", "T"), ("E", "T")):
                    diff = best[a][1] - best[b][1]
                    low, high = _ci(diff)
                    matched.append({"setting": setting, "group": group_name, "fdr_target": target,
                                    "family_a": a, "family_b": b, "iou_a": best[a][0], "iou_b": best[b][0],
                                    "iou_diff": best[a][0] - best[b][0], "iou_diff_low": low, "iou_diff_high": high,
                                    "documents": len(docs)})
    return pd.DataFrame(curves), pd.DataFrame(matched)


# --------------------------------------------------------------------------- calibration and detection

def bfdr_reliability(rows):
    out = []
    subset = rows[(rows["family"].isin(["E", "F"])) & (rows["setting"] == "none") & (rows["R"] > 0)]
    for split_name, part in (("mixed", subset[subset["split"] == "mixed"]), ("null", subset[subset["split"] == "null"]),
                             ("all", subset)):
        for family, fam in part.groupby("family"):
            index = np.clip(np.searchsorted(BFDR_BINS, fam["posterior_bfdr"], side="right") - 1, 0, len(BFDR_BINS) - 2)
            for b in range(len(BFDR_BINS) - 1):
                sel = fam[index == b]
                if not len(sel):
                    continue
                sd = sel["fdp"].std(ddof=1) if len(sel) > 1 else np.nan
                out.append({"split": split_name, "family": family, "low": BFDR_BINS[b], "high": BFDR_BINS[b + 1],
                            "decisions": len(sel), "documents": sel["doc_id"].nunique(),
                            "mean_predicted_bfdr": sel["posterior_bfdr"].mean(), "mean_realised_fdp": sel["fdp"].mean(),
                            "se": sd / np.sqrt(len(sel)) if len(sel) > 1 else np.nan})
    return pd.DataFrame(out)


def wilson(successes, trials, z=1.959964):
    if trials == 0:
        return np.nan, np.nan
    p = successes / trials
    centre = (p + z * z / (2 * trials)) / (1 + z * z / trials)
    half = z * np.sqrt(p * (1 - p) / trials + z * z / (4 * trials * trials)) / (1 + z * z / trials)
    return float(centre - half), float(centre + half)


def randomised_wiser(output, documents, alphas):
    """WISER randomised between the two screen levels that bracket alpha on the calibration nulls.

    The discrete screening thresholds rarely hit alpha exactly. The weight w is set
    on calibration nulls so that (1 - w) f_j + w f_{j+1} = alpha, with f the
    calibration rejection rates; evaluation rates are the matching mixtures. This
    is the expected behaviour of a test that flips a w-coin between the two levels.
    """
    calibration = read_table(output / "wiser_calibration.csv")
    roc = np.load(output / "wiser_roc.npz")
    meta = documents.set_index("doc_id")
    series = {}
    for a in alphas:
        values = {}
        for n, part in calibration.groupby("n"):
            part = part.sort_values("screen_level")
            rates = (part["calibration_null_rejections"] / part["calibration_documents"]).to_numpy()
            below = np.flatnonzero(rates <= a)
            j = int(below[-1]) if below.size else None
            detections = roc[f"n{n}_detections"]
            order = np.argsort(roc[f"n{n}_screen_levels"])
            detections = detections[:, order].astype(float)
            if j is None:
                mixture = detections[:, 0] * (a / rates[0])
            elif j + 1 < len(rates) and rates[j + 1] > rates[j]:
                w = (a - rates[j]) / (rates[j + 1] - rates[j])
                mixture = (1 - w) * detections[:, j] + w * detections[:, j + 1]
            else:
                mixture = detections[:, j]
            values.update(dict(zip(roc[f"n{n}_doc_ids"], mixture)))
        series[a] = pd.Series(values)
    return series


def detection_table(rows, documents, alphas, group_column="config", output=None):
    """Document-level detection: FPR on all-null documents, TPR on mixed ones."""
    detectors = []
    if output is not None:
        for a, values in randomised_wiser(output, documents, alphas).items():
            detectors.append((f"wiser_randomised{a:g}", values))
    for a in alphas:
        detectors.append((f"bayes_factor_gate{a:g}", documents.set_index("doc_id")[f"gate_passed_{a:g}"]))
        rule = rows[(rows["method"] == f"wiser_cal{a:g}")].set_index("doc_id")["detected"]
        detectors.append((f"wiser_cal{a:g}", rule))
    for method in ("wiser_default", "B", "C_cost19", "D", "E_q0.01", "E_q0.05", "F_q0.05", "F_q0.2"):
        sel = rows[(rows["method"] == method) & (rows["setting"] == "none")]
        if len(sel):
            detectors.append((f"{method}_any_discovery", sel.set_index("doc_id")["detected"]))
    for method in sorted(m for m in rows["method"].unique() if m.startswith("bench_")):
        detectors.append((f"{method}_any_discovery", rows[rows["method"] == method].set_index("doc_id")["detected"]))
    meta = documents.set_index("doc_id")
    out = []
    for name, series in detectors:
        frame = meta.join(series.rename("hit"), how="inner")
        for (n, split), part in frame.groupby(["n", "split"]):
            groups = [("all", part)] + ([(g, p) for g, p in part.groupby(group_column)] if split == "mixed" else [])
            for group, p in groups:
                hits, trials = float(p["hit"].sum()), len(p)
                if name.startswith("wiser_randomised"):  # fractional decisions: normal interval
                    se = p["hit"].std(ddof=1) / np.sqrt(trials) if trials > 1 else np.nan
                    low, high = max(0.0, hits / trials - 1.96 * se), min(1.0, hits / trials + 1.96 * se)
                else:
                    low, high = wilson(hits, trials)
                out.append({"detector": name, "n": n, "split": split, "group": group, "documents": trials,
                            "detections": hits, "rate": hits / trials, "rate_low": low, "rate_high": high,
                            "quantity": "FPR" if split == "null" else "TPR"})
    return pd.DataFrame(out)


def detection_differences(output, documents, alphas, resamples, seed):
    """Paired bootstrap of TPR(Bayes-factor gate) - TPR(WISER) on mixed documents, per alpha and length."""
    randomised = randomised_wiser(output, documents, alphas)
    rows = read_table(output / "per_document.csv.gz", usecols=["doc_id", "method", "detected"])
    out = []
    mixed = documents[documents["split"] == "mixed"].set_index("doc_id")
    for a in alphas:
        calibrated = rows[rows["method"] == f"wiser_cal{a:g}"].set_index("doc_id")["detected"]
        for (n, group), part in [((n, "all"), p) for n, p in mixed.groupby("n")] + \
                [((n, g), p) for (n, g), p in mixed.groupby(["n", "config"])]:
            bf = part[f"gate_passed_{a:g}"].to_numpy(dtype=float)
            weights = _weights(len(part), resamples, deterministic_seed(seed, "detection", a, int(n), str(group)))
            for name, other in (("wiser_cal", calibrated), ("wiser_randomised", randomised[a])):
                diff = bf - other.reindex(part.index).to_numpy(dtype=float)
                low, high = _ci(_boot_mean(weights, diff[:, None])[:, 0])
                out.append({"alpha": a, "n": n, "group": group, "comparison": f"bayes_factor_gate - {name}",
                            "documents": len(part), "tpr_difference": float(diff.mean()), "low": low, "high": high})
    return pd.DataFrame(out)


def roc_table(output, documents):
    out = []
    data = np.load(output / "wiser_roc.npz")
    for n, docs in documents.groupby("n"):
        null = docs[docs["split"] == "null"]["log_bayes_factor"].to_numpy()
        mixed = docs[docs["split"] == "mixed"]["log_bayes_factor"].to_numpy()
        thresholds = np.unique(np.r_[null, mixed, np.inf])
        for t in thresholds[::max(1, len(thresholds) // 400)]:
            out.append({"n": n, "detector": "bayes_factor", "threshold": t,
                        "fpr": float(np.mean(null > t)), "tpr": float(np.mean(mixed > t))})
        ids = list(data[f"n{n}_doc_ids"])
        split = docs.set_index("doc_id").loc[ids, "split"].to_numpy()
        detections = data[f"n{n}_detections"]
        for j, level in enumerate(data[f"n{n}_screen_levels"]):
            out.append({"n": n, "detector": "wiser", "threshold": float(level),
                        "fpr": float(detections[split == "null", j].mean()),
                        "tpr": float(detections[split == "mixed", j].mean())})
    return pd.DataFrame(out)


def marginal_calibration(output):
    bins = read_table(output / "marginal_bins.csv")
    out = []
    for split_name, part in (("mixed", bins[bins["split"] == "mixed"]), ("all", bins)):
        agg = part.groupby(["bin", "low", "high"], as_index=False)[["tokens", "sum_marginal", "positives"]].sum()
        for _, r in agg.iterrows():
            low, high = wilson(r["positives"], r["tokens"])
            out.append({"split": split_name, "low": r["low"], "high": r["high"], "tokens": int(r["tokens"]),
                        "mean_marginal": r["sum_marginal"] / r["tokens"] if r["tokens"] else np.nan,
                        "empirical_rate": r["positives"] / r["tokens"] if r["tokens"] else np.nan,
                        "rate_low": low, "rate_high": high})
    return pd.DataFrame(out)


def reproduction_check(output, spec, rows):
    """Compare re-derived existing-detector and WISER masks with the stored benchmark."""
    from .decision_study import ROOT
    stored = read_table(ROOT / spec["benchmark_results"] / "replicates.csv")
    stored = stored[stored["method"].isin(["bayes_offline", "wiser"])].copy()
    stored["method"] = np.where(stored["method"] == "bayes_offline", "bench_bayes_t", "bench_wiser_t")
    stored["method"] = stored["method"] + stored["level"].map(lambda x: f"{x:g}")
    stored["doc_id"] = stored["case"] + "_r" + stored["replicate"].astype(str)
    mine = rows[rows["method"].str.startswith("bench_")]
    merged = stored.merge(mine, on=["doc_id", "method"], suffixes=("_stored", ""))
    out = []
    for method, part in merged.groupby("method"):
        out.append({"method": method, "documents": len(part),
                    "discoveries_equal": int((part["discoveries"] == part["R"]).sum()),
                    "region_iou_max_abs_diff": float((part["region_iou"] - part["iou"]).abs().max()),
                    "region_fdp_max_abs_diff": float((part["region_fdp"] - part["fdp"]).abs().max()),
                    "token_iou_max_abs_diff": float((part["token_iou_stored"] - part["token_iou"]).abs().max())})
    return pd.DataFrame(out)


# --------------------------------------------------------------------------- driver

def analyse(output, spec, *, progress=print):
    output = Path(output)
    resamples = spec.get("bootstrap", 2000)
    seed = spec["seed"]
    alphas = spec.get("alphas", [0.01, 0.05])
    levels = spec.get("levels", list(BFDR_LEVELS))
    factors = spec["factors"]
    rows = read_table(output / "per_document.csv.gz", low_memory=False)
    documents = read_table(output / "documents.csv")
    tables = output / "tables"
    tables.mkdir(exist_ok=True)
    mixed = rows[rows["split"] == "mixed"]
    progress("  summaries", flush=True)
    pooled = summarise(rows, ["split"], resamples, seed, "pooled")
    pooled.to_csv(tables / "summary_pooled.csv", index=False)
    summarise(rows, ["split", "config"], resamples, seed, "config").to_csv(tables / "summary_by_config.csv", index=False)
    by_factor = []
    for factor in factors:
        frame = summarise(mixed, [factor], max(200, resamples // 4), seed, f"factor-{factor}")
        frame.insert(0, "factor", factor)
        frame = frame.rename(columns={factor: "level"})
        by_factor.append(frame)
    pd.concat(by_factor).to_csv(tables / "summary_by_factor.csv", index=False)
    progress("  paired differences", flush=True)
    pairs = comparisons(levels, alphas, set(rows["method"]))
    diffs = [paired_differences(mixed, ["split"], pairs, resamples, seed)]
    diffs.append(paired_differences(mixed, ["config"], pairs, max(200, resamples // 4), seed))
    diffs.append(paired_differences(rows[rows["split"] == "null"], ["split"], pairs, resamples, seed,
                                    metrics=("fdp", "R", "detected", "iou", "recall", "f1")))
    pd.concat(diffs).to_csv(tables / "paired_differences.csv", index=False)
    progress("  frontiers", flush=True)
    curves, matched = frontier_tables(output, documents, alphas, resamples, seed)
    curves.to_csv(tables / "frontier_curves.csv", index=False)
    matched.to_csv(tables / "matched_fdr.csv", index=False)
    progress("  calibration and detection", flush=True)
    calibration = pooled[pooled["family"].isin(["E", "F"]) | pooled["method"].str.startswith("bench_bayes")]
    calibration.to_csv(tables / "fdr_calibration.csv", index=False)
    all_docs = summarise(rows.assign(scope="all_documents"), ["scope"], resamples, seed, "all-docs")
    all_docs.to_csv(tables / "summary_all_documents.csv", index=False)
    bfdr_reliability(rows).to_csv(tables / "bfdr_reliability.csv", index=False)
    marginal_calibration(output).to_csv(tables / "marginal_calibration.csv", index=False)
    detection_table(rows, documents, alphas, output=output).to_csv(tables / "detection.csv", index=False)
    roc_table(output, documents).to_csv(tables / "roc.csv", index=False)
    detection_differences(output, documents, alphas, resamples, seed).to_csv(tables / "detection_differences.csv",
                                                                             index=False)
    if spec["experiment"] == "benchmark":
        reproduction_check(output, spec, rows).to_csv(tables / "reproduction_check.csv", index=False)
    (tables / "README.md").write_text(TABLE_README)
    return tables


TABLE_README = """# Tables

All rates are means over evaluation documents unless prefixed `micro_`.
Bootstrap intervals (`_low`, `_high`) are 95% percentile intervals over documents,
paired across methods within a group, conditional on the frozen calibration.

| File | Contents |
|---|---|
| `summary_pooled.csv` | per split (mixed / null), method and setting: macro means with CIs, micro metrics, metrics conditional on R > 0 |
| `summary_by_config.csv` | the same per configuration |
| `summary_by_factor.csv` | mixed documents, per level of each stratification factor |
| `summary_all_documents.csv` | mixed and null documents pooled (FDR over all documents) |
| `paired_differences.csv` | method_a minus method_b, paired bootstrap CIs; pooled mixed, per configuration, and null documents |
| `frontier_curves.csv` | E and F over a fine BFDR grid, T = posterior thresholding over a threshold grid; mean IoU, FDR, recall |
| `matched_fdr.csv` | best mean IoU with empirical FDR <= target for each family, and paired differences |
| `fdr_calibration.csv` | E, F and existing-detector rows of the pooled summary: nominal q against empirical FDR |
| `bfdr_reliability.csv` | posterior BFDR of the chosen set against realised FDP, binned (R > 0 only) |
| `marginal_calibration.csv` | posterior marginal pi against the empirical watermark frequency, binned |
| `detection.csv` | document-level FPR (null) and TPR (mixed), Wilson intervals; `wiser_randomised` mixes the two WISER screen levels bracketing alpha on the calibration nulls (expected rates, normal intervals) |
| `detection_differences.csv` | paired bootstrap of the TPR difference, Bayes-factor gate minus WISER (calibrated and randomised) |
| `roc.csv` | Bayes-factor and WISER detection curves on the evaluation documents (display only) |
| `reproduction_check.csv` | benchmark only: re-derived masks against the stored benchmark replicates |

Metric conventions: IoU(empty, empty) = 1 and F1(empty, empty) = 1; precision is
undefined (NaN) when R = 0 and is averaged over defined documents only;
FDP = FP / max(R, 1); FPR has the number of unwatermarked tokens as denominator.
Boundary metrics match true and predicted change points one-to-one within the
tolerance in `metadata.json` (Hungarian assignment); unmatched true boundaries
are `boundary_missed`, unmatched predicted ones `boundary_spurious`;
`boundary_f1 = 2 matched / (true + predicted)`, 1 when both are empty;
`boundary_mae` averages matched pairs only.
"""
