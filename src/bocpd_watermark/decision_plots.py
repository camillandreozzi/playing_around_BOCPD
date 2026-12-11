"""Static figures (PNG and PDF) for the decision-rule study, each with its data as CSV.

Colour carries rule family only: E (BFDR discovery maximisation) blue, F
(constrained expected IoU) orange, posterior thresholding (B, C) aqua. Single
operating points (D, WISER, all-positive A) use neutral inks with distinct
markers and direct labels. Grids and axes are solid hairlines.
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .decision_analysis import read_table

INK, INK2, GRID, AXIS, SURFACE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#ffffff"
FAMILY_COLORS = {"E": "#257de0", "F": "#f47230", "T": "#00b894"}
FAMILY_LABELS = {"E": "E: max discoveries, BFDR ≤ q", "F": "F: max E[IoU], BFDR ≤ q",
                 "T": "B/C: posterior threshold"}
SETTING_LABELS = {"none": "No global gate", "gate0.05": "Bayes-factor gate, α = 0.05",
                  "gate0.01": "Bayes-factor gate, α = 0.01"}
POINTS = {  # method -> (label, colour, marker, filled)
    "D": ("D: max E[IoU]", INK, "*", True),
    "wiser_default": ("WISER (defaults)", INK2, "s", True),
    "wiser_cal0.05": ("WISER, FPR-calibrated α = 0.05", INK2, "s", False),
    "wiser_cal0.01": ("WISER, FPR-calibrated α = 0.01", INK2, "D", False),
}
KEY_RULES = [("B", "T", "^", True), ("C_cost9", "T", "v", True), ("E_q0.05", "E", "o", True),
             ("F_q0.05", "F", "D", True), ("F_q0.2", "F", "D", False), ("D", None, "*", True),
             ("wiser_default", None, "s", True)]


def _style():
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5, "axes.edgecolor": AXIS,
        "axes.linewidth": 0.6, "axes.labelcolor": INK, "axes.titlecolor": INK, "axes.grid": True,
        "grid.color": GRID, "grid.linewidth": 0.5, "grid.linestyle": "-", "xtick.color": INK2,
        "ytick.color": INK2, "xtick.major.width": 0.5, "ytick.major.width": 0.5, "legend.frameon": False,
        "legend.fontsize": 7.5, "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.6,
        "savefig.facecolor": SURFACE, "figure.facecolor": SURFACE, "axes.axisbelow": True,
    })


def _save(fig, directory, name, data=None):
    directory.mkdir(parents=True, exist_ok=True)
    fig.savefig(directory / f"{name}.png", dpi=200, bbox_inches="tight")
    fig.savefig(directory / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)
    if data is not None:
        data.to_csv(directory / f"{name}.csv", index=False)


def _method_color(method, family):
    if family in FAMILY_COLORS:
        return FAMILY_COLORS[family]
    return POINTS.get(method, (None, INK2))[1]


def _rule_label(method):
    names = {"B": "B: π > 0.5", "D": "D: max E[IoU]", "A": "A: all tokens", "wiser_default": "WISER (defaults)"}
    if method in names:
        return names[method]
    if method.startswith("C_cost"):
        r = float(method[6:])
        return f"C: π > {r / (1 + r):.3g} (cost {r:g})"
    if method[:2] in ("E_", "F_"):
        return f"{method[0]}: q = {method[3:]}"
    if method.startswith("wiser_cal"):
        return f"WISER, FPR α = {method[9:]}"
    if method.startswith("bench_bayes_t"):
        return f"existing Bayes (bench. target {method[13:]})"
    if method.startswith("bench_wiser_t"):
        return f"WISER (bench. target {method[13:]})"
    return method


def _family_lines(ax, curves, metric, xmetric="fdr", label_ends=True, xmax=None):
    ends = []
    for family in ("T", "E", "F"):
        # Trace each family along its parameter: q upwards, posterior threshold downwards.
        c = curves[curves["family"] == family].sort_values("parameter", ascending=family != "T")
        if not len(c):
            continue
        ax.plot(c[xmetric], c[metric], color=FAMILY_COLORS[family], label=FAMILY_LABELS[family], zorder=3)
        visible = c if xmax is None else c[c[xmetric] <= xmax]
        if label_ends and len(visible):
            end = visible.loc[visible[xmetric].idxmax()]
            ends.append([family if family != "T" else "B/C", float(end[xmetric]), float(end[metric])])
    if ends:
        low, high = ax.get_ylim()
        gap = 0.06 * (high - low)
        ends.sort(key=lambda e: e[2])
        for i in range(1, len(ends)):
            ends[i][2] = max(ends[i][2], ends[i - 1][2] + gap)
        for label, x, y in ends:
            ax.annotate(label, (x, y), xytext=(4, 0), textcoords="offset points", fontsize=7.5, color=INK,
                        va="center", annotation_clip=False)


def _rule_points(ax, summary, setting, metric, xmetric="fdp", wiser=True):
    rows = summary[summary["setting"] == setting]
    families = {"E": "o", "F": "D", "T": "^"}
    for family, marker in families.items():
        fam = rows[rows["family"].isin(["B", "C"])] if family == "T" else rows[rows["family"] == family]
        ax.scatter(fam[xmetric], fam[metric], s=22, marker=marker, color=FAMILY_COLORS[family],
                   edgecolor=SURFACE, linewidth=0.8, zorder=4)
    existing = rows[rows["method"] == "E_q0.05"]
    if len(existing):
        r = existing.iloc[0]
        ax.scatter([r[xmetric]], [r[metric]], s=70, facecolor="none", edgecolor=INK, linewidth=0.9, zorder=5)
        ax.annotate("existing rule\n(E, q = 0.05)", (r[xmetric], r[metric]), xytext=(6, -14),
                    textcoords="offset points", fontsize=7, color=INK2)
    candidates = ["D"] + (["wiser_default"] if setting == "none" else [f"wiser_cal{setting[4:]}"])
    for method in candidates if wiser else ["D"]:
        r = rows[rows["method"] == method]
        if not len(r):
            r = summary[(summary["method"] == method)]
            if not len(r):
                continue
        r = r.iloc[0]
        label, color, marker, filled = POINTS[method]
        ax.scatter([r[xmetric]], [r[metric]], s=60 if marker == "*" else 28, marker=marker,
                   facecolor=color if filled else SURFACE, edgecolor=color, linewidth=1.0, zorder=5, label=label)
        ax.annotate(label.split(":")[0] if method == "D" else "WISER", (r[xmetric], r[metric]),
                    xytext=(-4, 6) if method == "D" else (5, -9), textcoords="offset points", fontsize=7.5,
                    color=INK, ha="right" if method == "D" else "left")


def _xmax(summary, xmetric="fdp"):
    points = summary[(summary["family"] != "A") & summary[xmetric].notna()][xmetric]
    return float(min(0.6, max(0.05, points.max() * 1.15))) if len(points) else 0.5


def plot_frontier(output, directory, metric="iou", name="pareto_iou_fdr"):
    curves = read_table(output / "tables" / "frontier_curves.csv")
    summary = read_table(output / "tables" / "summary_pooled.csv")
    summary = summary[summary["split"] == "mixed"]
    settings = [s for s in ("none", "gate0.05", "gate0.01") if s in set(curves["setting"])]
    fig, axes = plt.subplots(1, len(settings), figsize=(3.6 * len(settings), 3.4), sharey=True, layout="constrained")
    axes = np.atleast_1d(axes)
    xmax = _xmax(summary)
    for ax, setting in zip(axes, settings):
        c = curves[(curves["setting"] == setting) & (curves["group"] == "all")]
        _family_lines(ax, c, metric, xmax=xmax)
        _rule_points(ax, summary, setting, metric)
        ax.set_xlim(0, xmax)
        ax.set_title(SETTING_LABELS.get(setting, setting))
        ax.set_xlabel("Empirical FDR (mean FDP, mixed documents)")
    axes[0].set_ylabel({"iou": "Mean IoU (mixed documents)", "recall": "Mean recall (mixed documents)"}[metric])
    a = summary[(summary["method"] == "A") & (summary["setting"] == "none")]
    handles, labels = axes[0].get_legend_handles_labels()
    seen = dict(zip(labels, handles))
    for ax in axes[1:]:
        for h, l in zip(*ax.get_legend_handles_labels()):
            seen.setdefault(l, h)
    if len(a):
        seen[f"A (select all), off scale: {'IoU' if metric == 'iou' else metric} {a.iloc[0][metric]:.2f}, "
             f"FDR {a.iloc[0]['fdp']:.2f}"] = \
            plt.Line2D([], [], linestyle="none")
    fig.legend(seen.values(), seen.keys(), loc="outside lower center", ncol=3)
    fig.suptitle(("Localisation vs. reliability" if metric == "iou" else "Recovered watermark vs. incorrect attribution")
                 + " (one posterior, different decisions; lines = fine parameter grids, markers = prespecified rules)",
                 fontsize=9.5)
    _save(fig, directory, name, curves[curves["group"] == "all"])


def plot_frontier_by_config(output, directory, metric="iou", setting="none"):
    curves = read_table(output / "tables" / "frontier_curves.csv")
    summary = read_table(output / "tables" / "summary_by_config.csv")
    summary = summary[(summary["split"] == "mixed")]
    groups = sorted(g for g in curves["group"].unique() if g != "all")
    cols = 4
    rows = int(np.ceil(len(groups) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.0 * cols, 2.5 * rows), layout="constrained", squeeze=False)
    for ax, group in zip(axes.flat, groups):
        c = curves[(curves["setting"] == setting) & (curves["group"] == group)]
        s = summary[summary["config"] == group]
        xmax = _xmax(s)
        _family_lines(ax, c, metric, label_ends=False)
        _rule_points(ax, s, setting, metric)
        ax.set_xlim(0, xmax)
        ax.set_title(group, fontsize=8)
    for ax in axes.flat[len(groups):]:
        ax.set_visible(False)
    for ax in axes[-1]:
        ax.set_xlabel("Empirical FDR")
    for ax in axes[:, 0]:
        ax.set_ylabel("Mean IoU" if metric == "iou" else "Mean recall")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(dict(zip(labels, handles)).values(), dict(zip(labels, handles)).keys(),
               loc="outside lower center", ncol=4)
    fig.suptitle(f"IoU–FDR frontier by configuration ({SETTING_LABELS[setting].lower()}; mixed documents)",
                 fontsize=9.5)
    _save(fig, directory, f"pareto_{metric}_by_config", curves[(curves["setting"] == setting) & (curves["group"] != "all")])


def plot_precision_recall(output, directory):
    curves = read_table(output / "tables" / "frontier_curves.csv")
    summary = read_table(output / "tables" / "summary_pooled.csv")
    summary = summary[summary["split"] == "mixed"]
    settings = [s for s in ("none", "gate0.05") if s in set(curves["setting"])]
    fig, axes = plt.subplots(1, len(settings), figsize=(3.6 * len(settings), 3.4), sharey=True, layout="constrained")
    axes = np.atleast_1d(axes)
    for ax, setting in zip(axes, settings):
        c = curves[(curves["setting"] == setting) & (curves["group"] == "all")]
        _family_lines(ax, c, "micro_precision", xmetric="micro_recall")
        _rule_points(ax, summary, setting, "micro_precision", xmetric="micro_recall")
        ax.set_title(SETTING_LABELS[setting])
        ax.set_xlabel("Micro recall (pooled watermarked tokens)")
        ax.set_xlim(0, 1)
        ax.set_ylim(max(0.0, c["micro_precision"].min() - 0.05) if len(c) else 0, 1.0)
    axes[0].set_ylabel("Micro precision (pooled selections)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(dict(zip(labels, handles)).values(), dict(zip(labels, handles)).keys(),
               loc="outside lower center", ncol=3)
    fig.suptitle("Precision–recall trade-off (mixed documents)", fontsize=9.5)
    _save(fig, directory, "precision_recall", curves[curves["group"] == "all"])


def plot_fdr_calibration(output, directory):
    calibration = read_table(output / "tables" / "fdr_calibration.csv")
    all_docs = read_table(output / "tables" / "summary_all_documents.csv")
    reliability = read_table(output / "tables" / "bfdr_reliability.csv")
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.3), layout="constrained")
    panels = [(axes[0], calibration[(calibration["split"] == "mixed")], "Mixed documents"),
              (axes[1], all_docs, "All evaluation documents (mixed + null)")]
    rows = []
    for ax, frame, title in panels:
        top = 0.0
        for family, marker in (("E", "o"), ("F", "D")):
            for setting, fill, dodge in (("none", True, -0.0015), ("gate0.05", False, 0.0015)):
                f = frame[(frame["family"] == family) & (frame["setting"] == setting)].sort_values("parameter")
                if not len(f):
                    continue
                color = FAMILY_COLORS[family]
                dodge = dodge + (0.0008 if family == "F" else -0.0008)
                ax.errorbar(f["parameter"] + dodge, f["fdp"], yerr=[f["fdp"] - f["fdp_low"], f["fdp_high"] - f["fdp"]],
                            color=color, marker=marker, markersize=4.5, mfc=color if fill else SURFACE,
                            linewidth=1.2, capsize=2, elinewidth=0.8,
                            label=f"{family}, {SETTING_LABELS[setting].lower()}")
                top = max(top, f["fdp_high"].max(), f["parameter"].max())
                rows += [{"panel": title, "family": family, "setting": setting, "q": r["parameter"],
                          "empirical_fdr": r["fdp"], "low": r["fdp_low"], "high": r["fdp_high"]} for _, r in f.iterrows()]
        ax.plot([0, top * 1.05], [0, top * 1.05], color=AXIS, linewidth=1, zorder=1)
        ax.annotate("empirical = nominal", (top * 1.05, top * 1.05), xytext=(-2, 2), ha="right", va="bottom",
                    textcoords="offset points", fontsize=7, color=INK2)
        ax.set_xlabel("Nominal posterior BFDR level q")
        ax.set_ylabel("Empirical FDR (mean FDP)")
        ax.set_title(title)
    ax = axes[2]
    rel = reliability[reliability["split"] == "mixed"]
    for family, marker in (("E", "o"), ("F", "D")):
        f = rel[rel["family"] == family]
        ax.errorbar(f["mean_predicted_bfdr"], f["mean_realised_fdp"], yerr=1.96 * f["se"].fillna(0),
                    color=FAMILY_COLORS[family], marker=marker, markersize=4.5, linewidth=1.2, capsize=2,
                    elinewidth=0.8, label=FAMILY_LABELS[family])
    top = max(rel["mean_predicted_bfdr"].max(), rel["mean_realised_fdp"].max()) if len(rel) else 0.3
    ax.plot([0, top], [0, top], color=AXIS, linewidth=1, zorder=1)
    ax.set_xlabel("Posterior BFDR of the chosen set (binned)")
    ax.set_ylabel("Realised FDP (mean in bin)")
    ax.set_title("Predicted vs. realised, mixed documents, R > 0")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=4)
    fig.suptitle("Bayesian FDR calibration (posterior control is not frequentist FDR control)", fontsize=9.5)
    _save(fig, directory, "fdr_calibration", pd.DataFrame(rows))


def plot_marginal_calibration(output, directory):
    data = read_table(output / "tables" / "marginal_calibration.csv")
    fig, (ax, hist) = plt.subplots(2, 1, figsize=(4.2, 4.6), sharex=True, height_ratios=[3, 1], layout="constrained")
    for split, color, marker in (("mixed", FAMILY_COLORS["E"], "o"), ("all", INK2, "s")):
        d = data[(data["split"] == split) & (data["tokens"] > 0)]
        ax.errorbar(d["mean_marginal"], d["empirical_rate"],
                    yerr=[d["empirical_rate"] - d["rate_low"], d["rate_high"] - d["empirical_rate"]],
                    color=color, marker=marker, markersize=4, linewidth=1.2, capsize=1.5, elinewidth=0.8,
                    label={"mixed": "mixed documents", "all": "mixed + null documents"}[split])
        if split == "mixed":
            hist.bar((d["low"] + d["high"]) / 2, d["tokens"], width=0.045, color=color)
    ax.plot([0, 1], [0, 1], color=AXIS, linewidth=1, zorder=1)
    ax.set_ylabel("Empirical frequency of Z = 1")
    ax.set_title("Posterior marginal calibration of π = P(Z = 1 | X)")
    ax.legend(loc="upper left")
    hist.set_yscale("log")
    hist.set_ylabel("Tokens")
    hist.set_xlabel("Posterior marginal π (20 equal-width bins)")
    _save(fig, directory, "marginal_calibration", data)


def _level_key(value):
    """Numeric levels in numeric order (256 before 1024), then text levels alphabetically."""
    try:
        return (0, float(value), "")
    except (TypeError, ValueError):
        return (1, 0.0, str(value))


def plot_factors(output, directory, factors, name, title):
    data = read_table(output / "tables" / "summary_by_factor.csv")
    data = data[data["setting"] == "none"]
    factors = [f for f in factors if f in set(data["factor"])]
    if not factors:
        return
    metrics = [("iou", "Mean IoU"), ("fdp", "Empirical FDR"), ("recall", "Mean recall")]
    fig, axes = plt.subplots(len(metrics), len(factors), figsize=(3.0 * len(factors) + 0.8, 2.2 * len(metrics)),
                             layout="constrained", squeeze=False)
    rows = []
    for j, factor in enumerate(factors):
        f = data[data["factor"] == factor]
        levels = sorted(f["level"].unique(), key=_level_key)
        x = np.arange(len(levels))
        offsets = np.linspace(-0.25, 0.25, len(KEY_RULES))
        for i, (metric, label) in enumerate(metrics):
            ax = axes[i, j]
            for (method, family, marker, filled), dx in zip(KEY_RULES, offsets):
                m = f[f["method"] == method].set_index("level").reindex(levels)
                if m[metric].isna().all():
                    continue
                color = FAMILY_COLORS.get(family, INK if method == "D" else INK2)
                low = m.get(f"{metric}_low", m[metric])
                high = m.get(f"{metric}_high", m[metric])
                ax.errorbar(x + dx, m[metric], yerr=[m[metric] - low, high - m[metric]], color=color, marker=marker,
                            markersize=5 if marker != "*" else 7, mfc=color if filled else SURFACE, linewidth=0,
                            elinewidth=0.8, capsize=0, label=_rule_label(method))
                rows += [{"factor": factor, "level": lv, "method": method, "metric": metric, "mean": m.loc[lv, metric]}
                         for lv in levels]
            ax.set_xticks(x, [f"{v:g}" if isinstance(v, float) else str(v) for v in levels])
            if i == len(metrics) - 1:
                ax.set_xlabel(factor)
            if j == 0:
                ax.set_ylabel(label)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside right center")
    fig.suptitle(title, fontsize=9.5)
    _save(fig, directory, name, pd.DataFrame(rows))


def plot_detection(output, directory):
    detection = read_table(output / "tables" / "detection.csv")
    roc = read_table(output / "tables" / "roc.csv")
    gates = read_table(output / "gate_calibration.csv")
    alphas = sorted(gates["alpha"].unique())
    lengths = sorted(roc["n"].unique())
    many = len(lengths) > 1
    mixed = detection[detection["split"] == "mixed"]
    nulls = detection[(detection["split"] == "null") & (detection["group"] == "all")]
    keys = [(g, int(n)) for g, n in mixed[["group", "n"]].drop_duplicates().itertuples(index=False) if g != "all"]
    keys = sorted(keys, key=lambda k: (k[1], k[0]), reverse=True)
    keys += [("all", int(n)) for n in sorted(lengths, reverse=True)]
    null_keys = [("null", int(n)) for n in sorted(lengths, reverse=True)]
    labels = [(f"all mixed, n = {n}" if many else "all mixed") if g == "all" else g for g, n in keys]
    labels += [f"null documents, n = {n} (FPR)" if many else "null documents (FPR)" for _, n in null_keys]
    positions = list(range(len(keys) + len(null_keys)))[::-1]
    position = dict(zip(keys + null_keys, positions))
    fig = plt.figure(figsize=(11.5, 3.2 + 0.24 * len(positions)), layout="constrained")
    grid = fig.add_gridspec(1, len(alphas) + len(lengths), width_ratios=[1.5] * len(alphas) + [1] * len(lengths))
    detectors = [("bayes_factor_gate{a:g}", "Bayes-factor gate", FAMILY_COLORS["E"], "o", True),
                 ("wiser_cal{a:g}", "WISER, calibrated screen level", INK2, "s", True),
                 ("wiser_randomised{a:g}", "WISER, randomised to exact α", INK2, "D", False)]
    rows = []
    for k, alpha in enumerate(alphas):
        ax = fig.add_subplot(grid[0, k])
        for di, (pattern, label, color, marker, filled) in enumerate(detectors):
            name = pattern.format(a=alpha)
            for frame, split in ((mixed, "mixed"), (nulls, "null")):
                for _, r in frame[frame["detector"] == name].iterrows():
                    key = ("null" if split == "null" else r["group"], int(r["n"]))
                    if key not in position:
                        continue
                    y = position[key] + (1 - di) * 0.25
                    ax.errorbar([r["rate"]], [y], xerr=[[r["rate"] - r["rate_low"]], [r["rate_high"] - r["rate"]]],
                                color=color, marker=marker, markersize=4.5, linewidth=0, elinewidth=0.9,
                                mfc=color if filled else SURFACE, label=label if (k == 0 and split == "mixed"
                                                                                  and key == keys[0]) else None)
                    rows.append({"alpha": alpha, "detector": label, "split": split, "group": key[0], "n": key[1],
                                 "rate": r["rate"], "low": r["rate_low"], "high": r["rate_high"],
                                 "quantity": "FPR" if split == "null" else "TPR"})
        boundary = min(position[k_] for k_ in keys) - 0.5
        ax.axhline(boundary, color=AXIS, linewidth=0.8)
        for key in null_keys:
            ax.plot([alpha, alpha], [position[key] - 0.45, position[key] + 0.45], color=INK, linewidth=1.2,
                    linestyle=(0, (2, 1.5)))
        ax.annotate(f"α = {alpha:g}", (alpha, position[null_keys[-1]] - 0.45), xytext=(3, -2),
                    textcoords="offset points", fontsize=6.5, color=INK2, va="top")
        ax.set_yticks(positions, labels if k == 0 else [""] * len(labels), fontsize=7)
        ax.set_ylim(-0.8, len(positions) - 0.4)
        ax.set_xlim(-0.02, 1.02)
        ax.set_xlabel("Detection rate (TPR above the line, FPR below)")
        ax.set_title(f"Target document FPR α = {alpha:g}", fontsize=8.5)
    for k, n in enumerate(lengths):
        ax = fig.add_subplot(grid[0, len(alphas) + k])
        r = roc[(roc["n"] == n)]
        bf = r[r["detector"] == "bayes_factor"].sort_values("threshold", ascending=False)
        ax.plot(bf["fpr"], bf["tpr"], color=FAMILY_COLORS["E"], label="Bayes factor", drawstyle="steps-post")
        w = r[r["detector"] == "wiser"].sort_values("threshold")
        ax.plot(w["fpr"], w["tpr"], color=INK2, marker="s", markersize=3, label="WISER")
        for alpha in alphas:
            ax.axvline(alpha, color=AXIS, linewidth=0.8)
            ax.annotate(f"α={alpha:g}", (alpha, 0.02), xytext=(2, 0), textcoords="offset points", fontsize=6.5,
                        color=INK2, rotation=90, va="bottom")
        ax.set_xscale("log")
        ax.set_xlim(1e-3, 1)
        ax.set_ylim(0, 1.02)
        ax.set_xlabel("FPR, held-out null documents")
        if k == 0:
            ax.set_ylabel("TPR, mixed documents")
        ax.set_title(f"Detection curve, n = {n}" if many else "Detection curve", fontsize=8.5)
        if k == len(lengths) - 1:
            ax.legend(loc="center right")
    handles, names = fig.axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="outside lower center", ncol=3, frameon=False)
    fig.suptitle("Document-level detection at matched FPR: thresholds calibrated on separate null documents; "
                 "Wilson 95% intervals; curves are evaluation-set display only", fontsize=9)
    _save(fig, directory, "detection_power", pd.DataFrame(rows))


def plot_f_vs_e(output, directory):
    diffs = read_table(output / "tables" / "paired_differences.csv")
    matched = read_table(output / "tables" / "matched_fdr.csv")
    per_config = diffs[diffs["config"].notna() & (diffs["setting_a"] == "none")]
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.6 + 0.1 * per_config["config"].nunique()), layout="constrained",
                             width_ratios=[1.2, 1.2, 1])
    rows = []
    for ax, metric, label in ((axes[0], "iou", "IoU difference, F − E (same q)"),
                              (axes[1], "fdp", "FDP difference, F − E (same q)")):
        configs = sorted(per_config["config"].unique())
        for k, (q, fill) in enumerate(((0.1, False), (0.2, True))):
            d = per_config[(per_config["method_a"] == f"F_q{q:g}") & (per_config["method_b"] == f"E_q{q:g}")]
            d = d.set_index("config").reindex(configs)
            y = np.arange(len(configs)) + (k - 0.5) * 0.3
            ax.errorbar(d[f"{metric}_diff"], y, xerr=[d[f"{metric}_diff"] - d[f"{metric}_diff_low"],
                                                      d[f"{metric}_diff_high"] - d[f"{metric}_diff"]],
                        color=FAMILY_COLORS["F"], marker="D", markersize=4.5, mfc=FAMILY_COLORS["F"] if fill else SURFACE,
                        linewidth=0, elinewidth=0.9, label=f"q = {q:g}")
            rows += [{"config": c, "q": q, "metric": metric, "diff": d.loc[c, f"{metric}_diff"],
                      "low": d.loc[c, f"{metric}_diff_low"], "high": d.loc[c, f"{metric}_diff_high"],
                      "masks_differ": d.loc[c, "masks_differ"]} for c in configs]
        ax.axvline(0, color=AXIS, linewidth=1)
        ax.set_yticks(range(len(configs)), configs, fontsize=7)
        ax.set_xlabel(label)
    axes[0].legend(loc="upper center", bbox_to_anchor=(0.5, 1.12), ncol=2)
    axes[1].set_yticklabels([])
    for ax in axes[:2]:
        ax.xaxis.set_major_locator(plt.MaxNLocator(5))
    ax = axes[2]
    m = matched[(matched["group"] == "all") & (matched["setting"] == "none")]
    for (a, b), color, marker in ((("F", "E"), FAMILY_COLORS["F"], "D"), (("F", "T"), FAMILY_COLORS["T"], "^"),
                                  (("E", "T"), FAMILY_COLORS["E"], "o")):
        d = m[(m["family_a"] == a) & (m["family_b"] == b)].sort_values("fdr_target")
        ax.errorbar(d["fdr_target"], d["iou_diff"], yerr=[d["iou_diff"] - d["iou_diff_low"],
                                                          d["iou_diff_high"] - d["iou_diff"]],
                    color=color, marker=marker, markersize=4.5, linewidth=1.2, capsize=2, elinewidth=0.8,
                    label=f"{a if a != 'T' else 'B/C'} − {b if b != 'T' else 'B/C'}")
    ax.axhline(0, color=AXIS, linewidth=1)
    ax.set_xlabel("Empirical FDR budget")
    ax.set_ylabel("Best IoU difference within budget")
    ax.set_title("Matched empirical FDR (pooled, oracle grid choice)", fontsize=8)
    ax.legend(loc="best")
    fig.suptitle("Where does constrained E[IoU] (F) differ from BFDR discovery maximisation (E)? "
                 "Mixed documents, no gate, paired bootstrap 95% CIs", fontsize=9.5)
    _save(fig, directory, "f_vs_e", pd.DataFrame(rows))


def plot_example(path, directory, rules=("B", "C_cost9", "D", "E_q0.05", "F_q0.05", "E_q0.2", "F_q0.2")):
    data = dict(np.load(path))
    n = len(data["green"])
    x = np.arange(n)
    truth = data["truth"].astype(bool)
    names = [r for r in rules if f"mask_{r}" in data] + ["wiser_default"]
    fig, axes = plt.subplots(3, 1, figsize=(10, 2.0 + 0.28 * len(names) + 2.2), sharex=True, layout="constrained",
                             height_ratios=[0.6, 1.4, 0.28 * len(names) + 0.4])
    for ax in axes:
        ax.fill_between(x, 0, 1, where=truth, color="#e7e7e7", step="mid", transform=ax.get_xaxis_transform(),
                        linewidth=0, zorder=0)
        ax.grid(False)
    axes[0].vlines(x[data["green"] == 1], 0, 1, color=INK, linewidth=0.6)
    axes[0].set_yticks([])
    axes[0].set_ylabel("green\ntokens", rotation=0, ha="right", va="center")
    axes[1].plot(x, data["marginal"], color=INK, linewidth=1.2)
    axes[1].set_ylim(-0.02, 1.02)
    axes[1].set_ylabel("π = P(Z=1|X)")
    for t in (0.5, 0.9):
        axes[1].axhline(t, color=AXIS, linewidth=0.6)
    ax = axes[2]
    rows = []
    for i, name in enumerate(names):
        mask = data[f"mask_{name}"].astype(bool)
        family = "T" if name[0] in "BC" else name[0] if name[0] in "EF" else None
        color = FAMILY_COLORS.get(family, INK if name == "D" else INK2)
        y = len(names) - 1 - i
        ax.fill_between(x, y - 0.22, y + 0.22, where=mask, color=color, step="mid", linewidth=0)
        tp, R, P = int((mask & truth).sum()), int(mask.sum()), int(truth.sum())
        union = R + P - tp
        rows.append({"rule": name, "R": R, "tp": tp, "iou": tp / union if union else 1.0, "fdp": (R - tp) / max(R, 1)})
        ax.annotate(f"IoU {rows[-1]['iou']:.2f} · FDP {rows[-1]['fdp']:.2f}", (1.005, y),
                    xycoords=("axes fraction", "data"), fontsize=7, va="center", color=INK2)
    ax.set_yticks(range(len(names)), [_rule_label(nm) for nm in names][::-1], fontsize=7)
    ax.set_ylim(-0.6, len(names) - 0.4)
    ax.set_xlabel("Token position (grey band: true watermarked region)")
    title = path.stem
    gates = json.loads(str(data["gates"])) if "gates" in data else {}
    status = "; ".join(f"gate α={a}: {'pass' if v else 'fail (Setting II predicts nothing)'}" for a, v in gates.items())
    fig.suptitle(f"{title}: log Bayes factor {float(data['log_bayes_factor']):.2f}" + (f" ({status})" if status else "")
                 + " — masks shown without the gate", fontsize=9)
    _save(fig, directory, f"example_{title}", pd.DataFrame(rows))


def plot_examples(output, directory, chosen):
    paths = [output / "examples" / f"{doc}.npz" for doc in chosen]
    for path in paths:
        if path.exists():
            plot_example(path, directory / "examples")


def make_decision_figures(output):
    _style()
    output = Path(output)
    directory = output / "figures"
    spec = json.loads((output / "metadata.json").read_text())["spec"]
    plot_frontier(output, directory, "iou", "pareto_iou_fdr")
    plot_frontier(output, directory, "recall", "recall_fdr")
    plot_frontier_by_config(output, directory, "iou")
    plot_precision_recall(output, directory)
    plot_fdr_calibration(output, directory)
    plot_marginal_calibration(output, directory)
    plot_detection(output, directory)
    plot_f_vs_e(output, directory)
    if spec["experiment"] == "synthetic":
        plot_factors(output, directory, ["proportion", "segments"], "magnitude_dispersion",
                     "By watermark magnitude (proportion) and dispersion (number of segments); no gate, mixed documents")
        plot_factors(output, directory, ["p1"], "strength",
                     "By watermark strength (green probability p1 inside segments); entropy is not varied here")
    else:
        plot_factors(output, directory, ["layout", "prevalence", "segments", "n"], "magnitude_dispersion",
                     "By layout, within-region prevalence, number of regions and length; no gate, mixed documents")
        plot_factors(output, directory, ["delta"], "strength",
                     "By watermark strength (logit boost δ); entropy and text type are not available in this benchmark")
    plot_examples(output, directory, spec.get("figure_examples", []))
    return directory


# --------------------------------------------------------------------------- checks

def make_check_figures(output):
    _style()
    output = Path(output)
    directory = output / "figures"
    conv = read_table(output / "convergence_summary.csv")
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.1), layout="constrained")
    colors = {"D": INK, "F_q0.05": FAMILY_COLORS["F"], "F_q0.2": FAMILY_COLORS["F"]}
    fills = {"D": True, "F_q0.05": True, "F_q0.2": False}
    for rule, part in conv.groupby("rule"):
        kw = dict(color=colors.get(rule, INK2), marker="*" if rule == "D" else "D", markersize=5,
                  mfc=colors.get(rule, INK2) if fills.get(rule, True) else SURFACE, label=rule)
        axes[0].plot(part["samples"], part["same_decision"], **kw)
        axes[1].plot(part["samples"], part["mean_regret"], **kw)
        axes[1].plot(part["samples"], part["p95_regret"], color=kw["color"], linewidth=0.8, alpha=0.6)
        axes[2].plot(part["samples"], part["rmse_estimate"], **kw)
    s = np.array(sorted(conv["samples"].unique()), dtype=float)
    ref = conv[conv["samples"] == s[0]]["rmse_estimate"].mean()
    axes[2].plot(s, ref * np.sqrt(s[0] / s), color=AXIS, linewidth=1, label="reference slope 1/√S")
    axes[0].set_ylabel("Same prefix as S = 32,768 reference")
    axes[1].set_ylabel("E[IoU] regret vs. S = 32,768 reference\n(mean; thin line: 95th percentile)")
    axes[2].set_ylabel("RMSE of E[IoU] estimate at reference choice")
    for ax in axes:
        ax.set_xscale("log", base=2)
        ax.set_xlabel("Joint posterior draws S")
    axes[1].set_yscale("symlog", linthresh=1e-4)
    axes[1].set_ylim(bottom=0)
    axes[2].set_yscale("log")
    axes[0].legend()
    axes[2].legend()
    for ax in axes:
        ax.axvline(256, color=AXIS, linewidth=0.8)
    fig.suptitle("Monte Carlo convergence of the expected-IoU decisions (synthetic documents, n = 400)", fontsize=9.5)
    _save(fig, directory, "mc_convergence", conv)

    ex = read_table(output / "exhaustive_summary.csv")
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2), layout="constrained")
    rules = list(dict.fromkeys(ex["rule"]))
    for v, (variant, part) in enumerate(ex.groupby("variant")):
        for k, n in enumerate(sorted(part["n"].unique())):
            p = part[part["n"] == n].set_index("rule").reindex(rules)
            x = np.arange(len(rules)) + (k - 1) * 0.22
            color = [INK, INK2][v % 2]
            marker = ["o", "s", "D"][k % 3]
            axes[0].plot(x, p["prefix_is_global"], linestyle="none", marker=marker, color=color, markersize=4.5,
                         mfc=color if v == 0 else SURFACE, label=f"{variant}, n = {n}")
            axes[1].plot(x, p["max_gap"], linestyle="none", marker=marker, color=color, markersize=4.5,
                         mfc=color if v == 0 else SURFACE)
    for ax in axes:
        ax.set_xticks(range(len(rules)), rules, fontsize=7)
    axes[0].set_ylabel("Share of documents: prefix optimum = global optimum")
    axes[1].set_ylabel("Largest exact E[IoU] gap (global − prefix)")
    axes[0].legend(fontsize=6.5, ncol=2)
    fig.suptitle("Restricted (posterior-ranked prefix) vs. exhaustive search over all 2ⁿ masks", fontsize=9.5)
    _save(fig, directory, "exhaustive_vs_prefix", ex)

    run = read_table(output / "runtime_summary.csv")
    parts = [("offline_inference", "offline posterior (existing)"),
             ("offline_inference_with_diagnostics", "posterior + segment matrix"),
             ("joint_sampling", "256 joint draws"), ("eiou_curve", "E[IoU] prefix curve"),
             ("rule_E_q0.05", "rule E"), ("rule_F_q0.05", "rule F (curve cached)"),
             ("rule_B", "rule B (incl. E[IoU] of its mask)"),
             ("wiser_default", "WISER")]
    fig, ax = plt.subplots(figsize=(6, 3.2), layout="constrained")
    for k, n in enumerate(sorted(run["n"].unique())):
        r = run[run["n"] == n].iloc[0]
        ax.plot([1000 * r[c] for c, _ in parts], np.arange(len(parts)) + (k - 1) * 0.2, linestyle="none",
                marker=["o", "s", "D"][k % 3], color=["#a3a3a3", INK2, INK][k % 3],
                markersize=5, label=f"n = {n}")
    ax.set_yticks(range(len(parts)), [label for _, label in parts], fontsize=7.5)
    ax.invert_yaxis()
    ax.set_xscale("log")
    ax.set_xlabel("Median milliseconds per document (single process)")
    ax.legend()
    fig.suptitle("Computational cost of each step", fontsize=9.5)
    _save(fig, directory, "runtime", run)
    return directory
