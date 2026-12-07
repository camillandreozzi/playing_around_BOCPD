"""Static, exportable research figures and the numerical data behind them."""

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .benchmark import METHODS, write_csv


LABELS = {"bayes_offline": "Bayesian offline", "bayes_online": "Bayesian online",
          "spot_estimated": "SPOT adapted: estimated", "spot_oracle": "SPOT adapted: oracle"}
COLORS = dict(zip(METHODS, ("#2166ac", "#b35806", "#6a51a3", "#238b45")))


def read_summary(path):
    with Path(path).open() as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        for key, value in row.items():
            if key not in ("case", "layout", "method"):
                row[key] = float(value)
    return rows


def _save(fig, directory, name):
    fig.savefig(directory / f"{name}.png", dpi=180, bbox_inches="tight")
    fig.savefig(directory / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def _band(ax, mask, color="0.85", alpha=0.5):
    ax.fill_between(np.arange(len(mask)), 0, 1, where=mask, color=color, alpha=alpha,
                    transform=ax.get_xaxis_transform(), step="mid", linewidth=0)


def plot_examples(output, directory):
    examples = sorted(output.glob("example_single_*_pi0.5_d2_*.npz"))
    if not examples:
        examples = sorted(output.glob("example_*.npz"))[:1]
    for path in examples:
        data = dict(np.load(path))
        n = len(data["green"])
        x = np.arange(n)
        fig, axes = plt.subplots(3, 1, figsize=(11, 7.5), sharex=True, layout="constrained")
        for ax in axes:
            _band(ax, data["region"])
        axes[0].scatter(x, data["green"], c=np.where(data["green"], "#238b45", "#cb181d"), s=5, alpha=0.7)
        axes[0].set_yticks([0, 1], ["Red", "Green"])
        axes[0].set_title(f"Soft red–green example, n={n} — predetermined replicate 0; shading = true region")
        axes[1].plot(x, data["phi"], color="black", ls="--", label="True effective prevalence")
        axes[1].plot(x, data["offline_phi"], color=COLORS["bayes_offline"], label="Offline posterior mean")
        axes[1].plot(x, data["online_phi"], color=COLORS["bayes_online"], label="Online posterior mean")
        axes[1].set_ylabel("Effective prevalence")
        axes[1].set_ylim(0, 1)
        axes[1].legend(fontsize=8, ncol=3)
        fields = ("offline_selected", "online_selected", "spot_estimated", "spot_oracle")
        for j, (method, field) in enumerate(zip(METHODS, fields)):
            hits = x[data[field].astype(bool)]
            axes[2].scatter(hits, np.full(len(hits), j), marker="|", color=COLORS[method], s=70)
        axes[2].set_yticks(range(4), [LABELS[m] for m in METHODS])
        axes[2].set_ylim(-0.5, 3.5)
        axes[2].set_xlabel("Position (zero-based)")
        axes[2].set_title("Selected positions at nominal level 0.05")
        _save(fig, directory, f"localization_n{n}")
        write_csv(directory / f"localization_n{n}.csv", [
            {"position": int(t), **{key: float(value[t]) for key, value in data.items()}} for t in x
        ])
        fig, axes = plt.subplots(2, 1, figsize=(11, 5), sharex=True, layout="constrained")
        for ax, field, method in zip(axes, ("offline_cp", "online_cp"), METHODS[:2]):
            ax.plot(x, data[field], color=COLORS[method], label=LABELS[method])
            for boundary in np.flatnonzero(data["cp_truth"]):
                ax.axvline(boundary, ls="--", color="black", alpha=0.6)
            ax.set_ylim(0, 1)
            ax.set_ylabel("P(changepoint)")
            ax.legend(loc="upper right")
        axes[0].set_title("Changepoint posteriors; dashed lines = true regime starts")
        axes[1].set_xlabel("Position (zero-based)")
        _save(fig, directory, f"changepoints_n{n}")
        write_csv(directory / f"changepoints_n{n}.csv", [
            {"position": int(t), "true_boundary": int(data["cp_truth"][t]),
             "offline_probability": float(data["offline_cp"][t]),
             "online_probability": float(data["online_cp"][t])} for t in x
        ])


def plot_tradeoffs(rows, directory):
    chosen = [r for r in rows if r["layout"] == "null" or
              (r["layout"] == "single" and r["prevalence"] == 0.5 and r["delta"] == 2)]
    if not chosen:
        chosen = [r for r in rows if r["case"] == rows[0]["case"]]
    cases = list(dict.fromkeys(r["case"] for r in chosen))
    fig, axes = plt.subplots(len(cases), 1, figsize=(8, 3.3 * len(cases)), squeeze=False, layout="constrained")
    for ax, case in zip(axes.flat, cases):
        for method in METHODS:
            group = sorted([r for r in chosen if r["case"] == case and r["method"] == method], key=lambda r: r["level"])
            if not group:
                continue
            fdr = np.array([r["region_fdr"] for r in group])
            iou = np.array([r["region_iou"] for r in group])
            xerr = np.maximum(0, np.array([[r["region_fdr"]-r["region_fdr_low"] for r in group],
                                           [r["region_fdr_high"]-r["region_fdr"] for r in group]]))
            yerr = np.maximum(0, np.array([[r["region_iou"]-r["region_iou_low"] for r in group],
                                           [r["region_iou_high"]-r["region_iou"] for r in group]]))
            ax.errorbar(fdr, iou, xerr=xerr, yerr=yerr, marker="o", ms=4, lw=1,
                        capsize=2, color=COLORS[method], label=LABELS[method])
        ax.set(title=case, xlabel="Empirical region FDR", ylabel="Mean region IoU", xlim=(-0.02, 1.02), ylim=(-0.02, 1.02))
        ax.grid(alpha=0.2)
    axes.flat[0].legend(fontsize=8)
    fig.suptitle("Observed IoU–FDR tradeoffs; points = nominal levels 0.01, 0.05, 0.10, 0.20\nError bars: 95% bootstrap intervals")
    _save(fig, directory, "iou_fdr")
    write_csv(directory / "iou_fdr.csv", chosen)


def plot_heatmaps(rows, directory):
    primary = [r for r in rows if r["layout"] == "single" and np.isclose(r["level"], 0.05)]
    for n in sorted(set(r["n"] for r in primary)):
        group = [r for r in primary if r["n"] == n]
        ps, ds = sorted(set(r["prevalence"] for r in group)), sorted(set(r["delta"] for r in group))
        if len(ps) < 2 or len(ds) < 2:
            continue
        fig, axes = plt.subplots(2, 4, figsize=(13, 6), layout="constrained")
        for j, method in enumerate(METHODS):
            for i, metric in enumerate(("region_iou", "region_fdr")):
                values = np.full((len(ps), len(ds)), np.nan)
                for row in group:
                    if row["method"] == method:
                        values[ps.index(row["prevalence"]), ds.index(row["delta"])] = row[metric]
                ax = axes[i, j]
                im = ax.imshow(values, origin="lower", vmin=0, vmax=1, cmap="viridis" if i == 0 else "magma", aspect="auto")
                ax.set_xticks(range(len(ds)), ds)
                ax.set_yticks(range(len(ps)), ps)
                ax.set_xlabel("Boost δ")
                if j == 0:
                    ax.set_ylabel("Region prevalence π")
                ax.set_title(LABELS[method] + ("\nIoU" if i == 0 else "\nFDR"), fontsize=9)
                for y in range(len(ps)):
                    for x in range(len(ds)):
                        if np.isfinite(values[y, x]):
                            ax.text(x, y, f"{values[y, x]:.2f}", ha="center", va="center",
                                    color="white" if values[y, x] < 0.6 else "black", fontsize=9)
            fig.colorbar(im, ax=axes[1, j], shrink=0.6)
        fig.suptitle(f"Region recovery, n={int(n)}, nominal level 0.05 — mean over independent sequences")
        _save(fig, directory, f"heatmaps_n{int(n)}")
        write_csv(directory / f"heatmaps_n{int(n)}.csv", group)


def plot_runtime_delay(rows, directory):
    primary = [r for r in rows if np.isclose(r["level"], 0.05)]
    runtime = [r for r in primary if r["layout"] == "single" and r["prevalence"] == 0.5 and r["delta"] == 2]
    if runtime:
        fig, ax = plt.subplots(figsize=(7, 4.5), layout="constrained")
        for method in METHODS:
            group = sorted([r for r in runtime if r["method"] == method], key=lambda r: r["n"])
            ax.plot([r["n"] for r in group], [r["runtime_ms"] for r in group], "o-", color=COLORS[method], label=LABELS[method])
            ax.fill_between([r["n"] for r in group], [r["runtime_ms_low"] for r in group],
                            [r["runtime_ms_high"] for r in group], color=COLORS[method], alpha=0.2)
        ax.set(xlabel="Sequence length", ylabel="Mean inference time (ms, log scale)", yscale="log",
               title="Inference time; shared evidence preparation reported separately")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.2)
        _save(fig, directory, "runtime")
        write_csv(directory / "runtime.csv", runtime)
    delay = [r for r in primary if r["method"] == "bayes_online" and r["layout"] != "null"]
    if delay:
        fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True, layout="constrained")
        x = np.arange(len(delay))
        means = np.array([r["delay"] for r in delay])
        errors = np.maximum(0, np.array([[r["delay"] - r["delay_low"] for r in delay],
                                        [r["delay_high"] - r["delay"] for r in delay]]))
        axes[0].errorbar(x, means, yerr=errors, fmt="o", capsize=3, color=COLORS["bayes_online"])
        axes[0].set(ylabel="Delay (positions)", title="Online onset delay, conditional on detection; 95% bootstrap intervals")
        axes[1].bar(x, [r["missed_region_fraction"] for r in delay], color=COLORS["bayes_online"], alpha=0.8)
        axes[1].set(ylabel="Missed-region fraction", ylim=(0, 1))
        axes[1].set_xticks(x, [r["case"].replace("_", "\n") for r in delay], fontsize=7)
        _save(fig, directory, "online_delay")
        write_csv(directory / "online_delay.csv", delay)


def make_figures(output):
    output = Path(output)
    directory = output / "figures"
    directory.mkdir(exist_ok=True)
    rows = read_summary(output / "summary.csv")
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    plot_examples(output, directory)
    plot_tradeoffs(rows, directory)
    plot_heatmaps(rows, directory)
    plot_runtime_delay(rows, directory)
    return directory
