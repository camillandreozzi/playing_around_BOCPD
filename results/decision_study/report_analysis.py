"""Supplementary tables for results/decision_study/report.md.

Post-processing only: it reads the saved per-document results and the cached
posteriors in .cache/decision_study, regenerates the evaluation documents from
their recorded seeds to recover the truth masks, and checks both against the
saved results before using them. No posterior inference or sampling is rerun,
and nothing outside report_tables/ and report_figures/ is written.

    python3 results/decision_study/report_analysis.py
"""

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / "src"))

from bocpd_watermark.common import intervals  # noqa: E402
from bocpd_watermark.decision_analysis import read_table  # noqa: E402
from bocpd_watermark.decision_study import benchmark_documents, synthetic_documents  # noqa: E402

OUT = HERE / "report_tables"
RESAMPLES, SEED = 2000, 20261211
FDR_TARGETS = (0.01, 0.025, 0.05, 0.10, 0.15)
BOUNDARY = 10
COLUMNS = ["iou", "fdp", "recall", "detected", "R", "tp", "posterior_bfdr", "posterior_eiou"]


def ci(values):
    low, high = np.nanquantile(values, [0.025, 0.975], axis=0)
    return low, high


def boot_weights(size, seed=SEED):
    return np.random.default_rng(seed).multinomial(size, np.full(size, 1 / size), size=RESAMPLES) / size


def save(name, frame):
    frame.to_csv(OUT / f"{name}.csv", index=False)
    print(f"\n### {name}\n{frame.round(4).to_csv(index=False)}")


class Study:
    def __init__(self, name):
        self.name, self.dir = name, HERE / name
        meta = json.loads((self.dir / "metadata.json").read_text())
        self.spec = meta["spec"]
        rows = read_table(self.dir / "per_document.csv.gz", usecols=["doc_id", "method", "setting", *COLUMNS])
        rows = rows.astype({"doc_id": "category", "method": "category", "setting": "category"})
        self.table = {key: pd.DataFrame(part[COLUMNS].to_numpy(dtype=float), index=part["doc_id"].astype(str), columns=COLUMNS)
                      for key, part in rows.groupby(["method", "setting"], observed=True)}
        del rows
        self.documents = read_table(self.dir / "documents.csv").set_index("doc_id")
        cache = np.load(ROOT / meta["posterior_cache"])
        offsets, marginal = np.r_[0, np.cumsum(cache["lengths"])], cache["marginal"]
        self.pi = {str(d): marginal[offsets[i]:offsets[i + 1]] for i, d in enumerate(cache["doc_ids"])}
        generate = synthetic_documents if name == "synthetic" else benchmark_documents
        self.truth = {}
        for doc in generate(self.spec):
            saved = self.documents.loc[doc.doc_id]
            assert int(doc.green.sum()) == saved["greens"] and int(doc.truth.sum()) == saved["positives"]
            self.truth[doc.doc_id] = doc.truth
        self.mixed = self.documents.index[self.documents["split"] == "mixed"]
        self.null = self.documents.index[self.documents["split"] == "null"]
        self.config = self.documents["config"]
        for rule, threshold in (("B", 0.5), ("C_cost9", 0.9)):  # cached posteriors reproduce the saved decisions
            saved = self.get(rule, "none", "R", self.documents.index)
            mine = np.array([(self.pi[d] > threshold).sum() for d in self.documents.index])
            assert np.array_equal(saved, mine), rule

    def get(self, method, setting, column, docs):
        return self.table[(method, setting)].loc[docs, column].to_numpy()

    def prefix(self, doc):
        """Hits and IoU of every prefix k = 0..n of the posterior ranking."""
        order = np.argsort(1 - self.pi[doc], kind="stable")
        truth = self.truth[doc]
        hits = np.r_[0, np.cumsum(truth[order])]
        k = np.arange(len(truth) + 1)
        union = k + truth.sum() - hits
        return k, hits, np.where(union > 0, hits / np.maximum(union, 1), 1.0)


# --------------------------------------------------------------------------- paired comparisons of prespecified rules

def rule_pairs(s):
    pairs = [(f"F_q{q}", f"E_q{q}") for q in ("0.01", "0.025", "0.05", "0.1", "0.15", "0.2")]
    pairs += [("C_cost2", "F_q0.2"), ("C_cost4", "F_q0.1"), ("C_cost9", "F_q0.05"), ("C_cost2", "E_q0.2"),
              ("C_cost4", "E_q0.1"), ("D", "B"), ("B", "E_q0.05"), ("D", "E_q0.05"), ("D", "A"), ("B", "A"),
              ("C_cost4", "E_q0.05"), ("C_cost2", "E_q0.05"), ("F_q0.1", "E_q0.05"), ("F_q0.2", "E_q0.05")]
    weights, out = boot_weights(len(s.mixed)), []
    for setting in ("none", "gate0.05"):
        for a, b in pairs:
            row = {"study": s.name, "setting": setting, "a": a, "b": b}
            for metric in ("iou", "fdp", "recall", "detected"):
                x, y = s.get(a, setting, metric, s.mixed), s.get(b, setting, metric, s.mixed)
                low, high = ci(weights @ (x - y))
                row.update({f"{metric}_a": x.mean(), f"{metric}_b": y.mean(), f"{metric}_diff": (x - y).mean(),
                            f"{metric}_low": low, f"{metric}_high": high})
            row["null_fpr_a"] = s.get(a, setting, "detected", s.null).mean()
            row["null_fpr_b"] = s.get(b, setting, "detected", s.null).mean()
            out.append(row)
    return pd.DataFrame(out)


# --------------------------------------------------------------------------- matched realised FDR, interpolated

def families(s):
    """Per-document (IoU, FDP) over parameter grids; T uses a fine threshold grid on the cached marginals."""
    data = np.load(s.dir / "frontier.npz")
    position = {d: i for i, d in enumerate(data["doc_ids"])}
    index = np.array([position[d] for d in s.mixed])
    positives = s.documents.loc[s.mixed, "positives"].to_numpy(float)[:, None]
    grids = {f: (data[f"{f}_R"][index].astype(float), data[f"{f}_tp"][index].astype(float), data["q_grid"]) for f in "EF"}
    thresholds = np.r_[np.linspace(0.02, 0.98, 193), 1 - np.geomspace(0.0195, 1e-4, 60)]
    R = np.array([[(s.pi[d] > t).sum() for t in thresholds] for d in s.mixed], dtype=float)
    tp = np.array([[(s.truth[d] & (s.pi[d] > t)).sum() for t in thresholds] for d in s.mixed], dtype=float)
    grids["T"] = (R, tp, thresholds)
    return {f: (tp / (R + positives - tp), (R - tp) / np.maximum(R, 1), grid) for f, (R, tp, grid) in grids.items()}


def at_fdr(iou, fdr, target):
    """IoU where the family's FDR curve crosses ``target``; NaN outside its range."""
    order = np.argsort(fdr, kind="stable")
    return np.interp(target, fdr[order], iou[order], left=np.nan, right=np.nan)


def matched(s, curves):
    weights, out = boot_weights(len(s.mixed)), []
    boot = {f: (weights @ iou, weights @ fdp) for f, (iou, fdp, _) in curves.items()}
    for target in FDR_TARGETS:
        point = {f: at_fdr(iou.mean(0), fdp.mean(0), target) for f, (iou, fdp, _) in curves.items()}
        draws = {f: np.array([at_fdr(i, r, target) for i, r in zip(*boot[f])]) for f in curves}
        row = {"study": s.name, "fdr": target, **{f"iou_{f}": point[f] for f in "EFT"}}
        for a, b in (("F", "E"), ("T", "F"), ("T", "E")):
            low, high = ci(draws[a] - draws[b])
            row.update({f"{a}-{b}": point[a] - point[b], f"{a}-{b}_low": low, f"{a}-{b}_high": high})
        iou, fdp, grid = curves["T"]
        row["threshold_T"] = at_fdr(grid, fdp.mean(0), target)
        out.append(row)
    return pd.DataFrame(out)


def split_half(s, curves, splits=200):
    """Choose each family's parameter on one half (largest realised FDR <= target), score it on the other."""
    rng, out = np.random.default_rng(SEED), []
    for target in (0.05, 0.10, 0.15):
        results = {f: [] for f in curves}
        for _ in range(splits):
            order = rng.permutation(len(s.mixed))
            a, b = order[:len(order) // 2], order[len(order) // 2:]
            for f, (iou, fdp, _) in curves.items():
                fdr = fdp[a].mean(0)
                ok = np.flatnonzero(fdr <= target)
                j = ok[np.argmax(fdr[ok])]
                results[f].append((iou[b, j].mean(), fdp[b, j].mean()))
        for f, values in results.items():
            values = np.array(values)
            out.append({"study": s.name, "fdr_target": target, "family": f, "heldout_iou": values[:, 0].mean(),
                        "heldout_fdr": values[:, 1].mean(),
                        "share_iou_above_F": np.mean(values[:, 0] > np.array(results["F"])[:, 0])})
    return pd.DataFrame(out)


def wiser_matched(s, curves):
    """Bayesian rules at WISER's own realised FDR, paired over documents."""
    weights, out = boot_weights(len(s.mixed)), []
    methods = [("wiser_default", "none")] + ([(f"bench_wiser_t{t}", "none") for t in ("0.05", "0.1", "0.2")]
                                             if s.name == "benchmark" else [])
    for method, setting in methods:
        w_iou, w_fdp = s.get(method, setting, "iou", s.mixed), s.get(method, setting, "fdp", s.mixed)
        row = {"study": s.name, "wiser": method, "wiser_fdr": w_fdp.mean(), "wiser_iou": w_iou.mean()}
        target = weights @ w_fdp
        draws = {}
        for f, (iou, fdp, _) in curves.items():
            row[f"iou_{f}"] = at_fdr(iou.mean(0), fdp.mean(0), w_fdp.mean())
            draws[f] = np.array([at_fdr(i, r, t) for i, r, t in zip(weights @ iou, weights @ fdp, target)])
            low, high = ci(draws[f] - weights @ w_iou)
            row.update({f"{f}-WISER": row[f"iou_{f}"] - w_iou.mean(), f"{f}-WISER_low": low, f"{f}-WISER_high": high})
        out.append(row)
    return pd.DataFrame(out)


# --------------------------------------------------------------------------- headroom: what a better cut-off could add

def headroom(s, curves):
    best = np.array([s.prefix(d)[2].max() for d in s.mixed])
    iou_T = curves["T"][0]
    out = [{"study": s.name, "quantity": "select every token (A)", "iou": s.get("A", "none", "iou", s.mixed).mean()}]
    for method in ("wiser_default", "bench_wiser_t0.1", "E_q0.05", "F_q0.05", "E_q0.2", "F_q0.2", "D", "B"):
        if (method, "none") in s.table:
            out.append({"study": s.name, "quantity": method, "iou": s.get(method, "none", "iou", s.mixed).mean()})
    j = int(np.argmax(iou_T.mean(0)))
    out.append({"study": s.name, "quantity": f"best fixed threshold in hindsight (pi > {curves['T'][2][j]:.2f})",
                "iou": iou_T.mean(0)[j]})
    out.append({"study": s.name, "quantity": "best cut of each document's ranking (uses truth)", "iou": best.mean()})
    return pd.DataFrame(out)


def headroom_by_config(s):
    out = []
    for config, docs in s.config.loc[s.mixed].groupby(s.config.loc[s.mixed]).groups.items():
        out.append({"study": s.name, "config": config, "best_cut": np.mean([s.prefix(d)[2].max() for d in docs]),
                    **{m: s.get(m, "none", "iou", docs).mean() for m in ("A", "B", "D", "E_q0.05", "F_q0.2", "wiser_default")}})
    return pd.DataFrame(out)


# --------------------------------------------------------------------------- FDR: where the departures come from

def fdr_decomposition(s):
    out = []
    groups = [("all mixed", s.mixed)] + list(s.config.loc[s.mixed].groupby(s.config.loc[s.mixed]).groups.items())
    for family in "EF":
        for q in (0.01, 0.025, 0.05, 0.1, 0.15, 0.2):
            rule = f"{family}_q{q:g}"
            for name, docs in groups:
                fdp, bfdr = s.get(rule, "none", "fdp", docs), s.get(rule, "none", "posterior_bfdr", docs)
                R, tp = s.get(rule, "none", "R", docs), s.get(rule, "none", "tp", docs)
                hit = R > 0
                boot = boot_weights(len(docs)) @ (fdp - bfdr)
                low, high = ci(boot)
                out.append({"study": s.name, "rule": rule, "q": q, "group": name, "share_selecting": hit.mean(),
                            "posterior_bfdr": bfdr.mean(), "fdr": fdp.mean(), "unspent": q - bfdr.mean(),
                            "miscalibration": (fdp - bfdr).mean(), "mis_low": low, "mis_high": high,
                            "bfdr_given_selected": bfdr[hit].mean() if hit.any() else np.nan,
                            "fdp_given_selected": fdp[hit].mean() if hit.any() else np.nan,
                            "median_fdp_given_selected": np.median(fdp[hit]) if hit.any() else np.nan,
                            "share_fdp_above_2q": np.mean(fdp[hit] > 2 * q) if hit.any() else np.nan,
                            "token_fdr": (R - tp).sum() / max(R.sum(), 1)})
    return pd.DataFrame(out)


def false_positive_location(s, level=0.1):
    out = []
    for config, docs in s.config.loc[s.mixed].groupby(s.config.loc[s.mixed]).groups.items():
        counts = dict(near=0, between=0, outside=0)
        for d in docs:
            pi, truth = s.pi[d], s.truth[d]
            order = np.argsort(1 - pi, kind="stable")
            nulls = np.cumsum((1 - pi)[order])
            k = int(np.flatnonzero(np.r_[True, nulls <= level * np.arange(1, len(pi) + 1)])[-1])
            selected = np.zeros(len(pi), dtype=bool)
            selected[order[:k]] = True
            assert k == s.get_fast[f"E_q{level:g}"][d]
            spans = intervals(truth)
            fp = np.flatnonzero(selected & ~truth)
            if not fp.size:
                continue
            edges = spans.ravel()
            near = np.min(np.abs(fp[:, None] + 0.5 - edges[None, :]), axis=1) < BOUNDARY
            between = (fp >= spans[0, 0]) & (fp < spans[-1, 1])
            counts["near"] += int(near.sum())
            counts["between"] += int((~near & between).sum())
            counts["outside"] += int((~near & ~between).sum())
        total = sum(counts.values())
        if not total:  # the fully watermarked layout has no unwatermarked token to select
            continue
        out.append({"study": s.name, "config": config, "false_positives": total,
                    "within_10_of_an_edge": counts["near"] / total,
                    "deeper_gap_between_segments": counts["between"] / total,
                    "elsewhere": counts["outside"] / total})
    return pd.DataFrame(out)


def token_calibration(s):
    out = []
    groups = [("all mixed", list(s.mixed)), ("null", list(s.null))]
    groups += list(s.config.loc[s.mixed].groupby(s.config.loc[s.mixed]).groups.items())
    for name, docs in groups:
        pi = np.concatenate([s.pi[d] for d in docs])
        z = np.concatenate([s.truth[d] for d in docs]).astype(float)
        bins = np.minimum((pi * 20).astype(int), 19)
        n = np.bincount(bins, minlength=20)
        gap = np.abs(np.bincount(bins, pi, 20) - np.bincount(bins, z, 20))
        high = pi > 0.9
        spans = [intervals(s.truth[d]) for d in docs]
        lengths = np.concatenate([x[:, 1] - x[:, 0] for x in spans]) if any(len(x) for x in spans) else np.array([np.nan])
        out.append({"study": s.name, "group": name, "mean_segment_length": lengths.mean(), "true_fraction": z.mean(),
                    "mean_pi": pi.mean(), "ece": gap.sum() / n.sum(), "tokens_pi>0.9": int(high.sum()),
                    "mean_pi|pi>0.9": pi[high].mean() if high.any() else np.nan,
                    "true_rate|pi>0.9": z[high].mean() if high.any() else np.nan})
    return pd.DataFrame(out)


def expected_iou_calibration(s):
    out = []
    for rule in ("A", "B", "D", "E_q0.05", "F_q0.05", "F_q0.2"):
        predicted, realised = s.get(rule, "none", "posterior_eiou", s.mixed), s.get(rule, "none", "iou", s.mixed)
        p0, r0 = s.get(rule, "none", "posterior_eiou", s.null), s.get(rule, "none", "iou", s.null)
        out.append({"study": s.name, "rule": rule, "predicted_mixed": predicted.mean(), "realised_mixed": realised.mean(),
                    "predicted_null": p0.mean(), "realised_null": r0.mean()})
    return pd.DataFrame(out)


# --------------------------------------------------------------------------- gate and regimes

def gate_effect(s):
    out, weights = [], boot_weights(len(s.mixed))
    for rule in ("B", "C_cost2", "C_cost4", "D", "E_q0.05", "F_q0.05", "F_q0.1", "F_q0.2", "E_q0.2"):
        base = {m: s.get(rule, "none", m, s.mixed) for m in ("iou", "recall", "fdp", "detected")}
        for setting in ("none", "gate0.05", "gate0.01"):
            now = {m: s.get(rule, setting, m, s.mixed) for m in base}
            row = {"study": s.name, "rule": rule, "setting": setting, "null_fpr": s.get(rule, setting, "detected", s.null).mean()}
            for m in base:
                low, high = ci(weights @ (now[m] - base[m]))
                row.update({m: now[m].mean(), f"{m}_change": (now[m] - base[m]).mean(), f"{m}_low": low, f"{m}_high": high})
            lost = (base["detected"] > 0) & (now["detected"] == 0)
            row.update(documents_lost=lost.mean(), iou_of_lost=base["iou"][lost].mean() if lost.any() else np.nan,
                       fdp_of_lost=base["fdp"][lost].mean() if lost.any() else np.nan)
            out.append(row)
    return pd.DataFrame(out)


def regimes(s):
    out = []
    pairs = [("F_q0.05", "E_q0.05"), ("F_q0.1", "E_q0.1"), ("F_q0.2", "E_q0.2"), ("D", "B"), ("B", "E_q0.05"),
             ("C_cost2", "F_q0.2")]
    entropy = {d: float(np.mean(-(p * np.log2(p) + (1 - p) * np.log2(1 - p))))
               for d in s.mixed for p in [np.clip(s.pi[d], 1e-12, 1 - 1e-12)]}
    e = pd.Series(entropy)
    tercile = pd.qcut(e, 3, labels=["low", "middle", "high"])
    groups = [("config", c, d) for c, d in s.config.loc[s.mixed].groupby(s.config.loc[s.mixed]).groups.items()]
    groups += [("posterior_entropy", f"{t} ({e[tercile == t].min():.2f}-{e[tercile == t].max():.2f} bits)",
                tercile.index[tercile == t]) for t in ("low", "middle", "high")]
    for kind, name, docs in groups:
        weights = boot_weights(len(docs))
        row = {"study": s.name, "kind": kind, "group": name, "documents": len(docs),
               "mean_entropy_bits": e.loc[docs].mean()}
        for a, b in pairs:
            diff = s.get(a, "none", "iou", docs) - s.get(b, "none", "iou", docs)
            low, high = ci(weights @ diff)
            ra, rb = s.get(a, "none", "R", docs), s.get(b, "none", "R", docs)
            # All rules cut the same ranking, so the overlap of two masks is min/max of their sizes.
            agreement = np.where(np.maximum(ra, rb) > 0, np.minimum(ra, rb) / np.maximum(np.maximum(ra, rb), 1), 1.0)
            row.update({f"{a}-{b}": diff.mean(), f"{a}-{b}_low": low, f"{a}-{b}_high": high,
                        f"{a}~{b}_mask_iou": agreement.mean()})
        out.append(row)
    return pd.DataFrame(out)


def fdr_spread(s):
    out = []
    for rule in ("C_cost2", "F_q0.2", "C_cost4", "F_q0.1", "C_cost9", "F_q0.05"):
        values = [s.get(rule, "none", "fdp", docs).mean() for docs in s.config.loc[s.mixed].groupby(s.config.loc[s.mixed]).groups.values()]
        out.append({"study": s.name, "rule": rule, "fdr_pooled": s.get(rule, "none", "fdp", s.mixed).mean(),
                    "fdr_min_config": min(values), "fdr_max_config": max(values)})
    return pd.DataFrame(out)


def numerical_checks():
    ex = read_table(HERE / "checks" / "exhaustive.csv")
    out = []
    for (variant, kind), part in ex.groupby(["variant", ex["rule"].str[0]]):
        out.append({"variant": variant, "rule": kind, "comparisons": len(part), "prefix_optimal": part["prefix_is_global"].mean(),
                    "max_gap": part["gap"].max(), "max_relative_gap": part["relative_gap"].max(),
                    "mc_same_prefix": part["mc_same_prefix"].mean(), "mc_mean_gap": part["mc_gap"].mean(),
                    "mc_max_gap": part["mc_gap"].max(), "truth_iou_global": part["global_truth_iou"].mean(),
                    "truth_iou_prefix": part["prefix_truth_iou"].mean()})
    run = read_table(HERE / "checks" / "runtime_summary.csv")
    extra = (run["offline_inference_with_diagnostics"] - run["offline_inference"] + run["joint_sampling"] + run["eiou_curve"])
    cost = pd.DataFrame({"n": run["n"], "inference_ms": 1e3 * run["offline_inference"], "extra_for_D_F_ms": 1e3 * extra,
                         "overhead": extra / run["offline_inference"], "wiser_ms": 1e3 * run["wiser_default"]})
    conv = read_table(HERE / "checks" / "convergence.csv.gz")
    at = conv[conv["samples"] == 256]
    noise = at.groupby("rule").agg(same_prefix=("same_decision", "mean"), mean_regret=("regret", "mean"), max_regret=("regret", "max"),
                                   mean_truth_iou_change=("truth_iou_change", "mean"),
                                   mean_abs_truth_iou_change=("truth_iou_change", lambda x: np.abs(x).mean())).reset_index()
    return pd.DataFrame(out), cost, noise


# --------------------------------------------------------------------------- figures and the segment-length association

def segment_association(decomposition, calibration):
    """Overconfidence of the selected set (realised FDP - posterior BFDR) against segment length, rule E at q = 0.1."""
    rows = decomposition[(decomposition["rule"] == "E_q0.1") & (decomposition["group"] != "all mixed")]
    lengths = calibration[["study", "group", "mean_segment_length", "true_fraction"]]
    rows = rows.merge(lengths, on=["study", "group"])
    rows["segments"] = rows["group"].map(segments_of)
    return rows[rows["true_fraction"] < 1].sort_values(["mean_segment_length", "segments", "group"])


def segments_of(config):
    return 3 if "K3" in config else 2 if "multiple" in config else 8 if "short" in config else 1


def label_of(config, length):
    length, part = int(round(length)), config.split("_")
    if config.startswith("rho"):
        return f"{part[1][1]} × {length} tokens, $p_1$ = {part[2][1:]} (synthetic)"
    return f"{segments_of(config)} × {length} tokens, prevalence {part[2][2:]}, δ = {part[3][1:]}"


def regime_table(regime):
    """The balanced benchmark grid: one 128-token segment, n = 256, prevalence x boost, ordered by effect phi."""
    grid = regime[regime["group"].str.startswith("single_n256")].copy()
    grid["prevalence"] = grid["group"].str.extract(r"_pi([0-9.]+)_")[0].astype(float)
    grid["delta"] = grid["group"].str.extract(r"_d([0-9.]+)_")[0].astype(float)
    grid["phi"] = grid["prevalence"] * (1 / (1 + np.exp(-grid["delta"])) - 0.5) / 0.5
    return grid.sort_values("phi")


def figures(regime, association):
    import matplotlib.pyplot as plt
    from bocpd_watermark.decision_plots import FAMILY_COLORS, INK, INK2, AXIS, SURFACE, _save, _style
    _style()
    directory = HERE / "report_figures"
    panels = [("F_q0.2-E_q0.2", "F − E, both at q = 0.2"), ("D-B", "D − B"), ("B-E_q0.05", "B − E at q = 0.05")]
    fig, axes = plt.subplots(1, 3, figsize=(9.5, 3.0), sharey=True, layout="constrained")
    for ax, (column, title) in zip(axes, panels):
        ax.axhline(0, color=AXIS, linewidth=1)
        ax.errorbar(regime["phi"], regime[column], yerr=[regime[column] - regime[f"{column}_low"], regime[f"{column}_high"] - regime[column]],
                    color=INK, marker="o", markersize=5.5, linewidth=0, elinewidth=1.1)
        ax.set_title(title)
        ax.set_xlabel("Effective strength φ")
        ax.set_xlim(0, 0.82)
    axes[0].set_ylabel("IoU difference (95% CI)")
    fig.suptitle("Where the rules differ: IoU differences by signal strength (one 128-token segment, n = 256, no gate)\n"
                 "φ = prevalence × (green probability when watermarked − γ) / (1 − γ)", fontsize=9.5)
    _save(fig, directory, "regimes_by_strength", regime[["group", "prevalence", "delta", "phi"] + [f"{c}{x}" for c, _ in panels for x in ("", "_low", "_high")]])

    shown = association[association["share_selecting"] >= 0.2].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(7.2, 4.6), layout="constrained")
    y = np.arange(len(shown))[::-1]
    ax.axvline(0, color=AXIS, linewidth=1)
    for single in (False, True):
        part = (shown["segments"] == 1) == single
        ax.errorbar(shown.loc[part, "miscalibration"], y[part], xerr=[(shown["miscalibration"] - shown["mis_low"])[part], (shown["mis_high"] - shown["miscalibration"])[part]],
                    color=FAMILY_COLORS["E"], marker="o", markersize=6, linewidth=0, elinewidth=1.2,
                    mfc=SURFACE if single else FAMILY_COLORS["E"], label="one segment" if single else "several segments")
    ax.set_yticks(y, [label_of(g, n) for g, n in zip(shown["group"], shown["mean_segment_length"])], fontsize=7.5, color=INK2)
    ax.set_xlabel("Realised FDP − posterior BFDR of the selected set (95% CI)")
    ax.set_title("Posterior overconfidence by watermark segment layout (rule E, q = 0.1)", loc="left")
    ax.legend(loc="lower right")
    _save(fig, directory, "overconfidence_by_segment", shown)


def main():
    OUT.mkdir(exist_ok=True)
    tables = {}

    def add(name, frame):
        tables.setdefault(name, []).append(frame)

    for name in ("synthetic", "benchmark"):
        s = Study(name)
        s.get_fast = {r: dict(zip(s.mixed, s.get(r, "none", "R", s.mixed))) for r in ("E_q0.1",)}
        curves = families(s)
        add("rule_pairs", rule_pairs(s))
        add("matched_fdr_interpolated", matched(s, curves))
        add("matched_fdr_split_half", split_half(s, curves))
        add("wiser_matched_fdr", wiser_matched(s, curves))
        add("headroom", headroom(s, curves))
        add("headroom_by_config", headroom_by_config(s))
        add("fdr_decomposition", fdr_decomposition(s))
        add("false_positive_location", false_positive_location(s))
        add("token_calibration", token_calibration(s))
        add("expected_iou_calibration", expected_iou_calibration(s))
        add("gate_effect", gate_effect(s))
        add("regimes", regimes(s))
        add("fdr_spread", fdr_spread(s))
    tables = {name: pd.concat(frames, ignore_index=True) for name, frames in tables.items()}
    tables["segment_association"] = segment_association(tables["fdr_decomposition"], tables["token_calibration"])
    tables["regimes_by_strength"] = regime_table(tables["regimes"])
    for name, frame in tables.items():
        save(name, frame)
    figures(tables["regimes_by_strength"], tables["segment_association"])
    for name, frame in zip(("exhaustive_totals", "runtime_overhead", "monte_carlo_noise"), numerical_checks()):
        save(name, frame)


if __name__ == "__main__":
    main()
