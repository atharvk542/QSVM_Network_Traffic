"""Figures, tables, and summary statistics for the paper.

Reads the JSON results written by ``experiments.py`` (plus the complexity
metrics from ``compute_complexity_metrics.py``) and writes every figure to
``results/figures/`` as both PNG and PDF.

Run from the project root::

    python analysis.py
"""

from __future__ import annotations

import json
from itertools import permutations
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scipy.stats  # noqa: E402
from matplotlib.colors import Normalize  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

plt.rcParams.update({
    "font.size": 12,
    "axes.titlesize": 14,
    "axes.labelsize": 12,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "figure.titlesize": 16,
    "figure.titleweight": "bold",
})


RESULTS_PATH = "results/sample_efficiency.json"
FIGURES_DIR = Path("results/figures")

# Kernel type used for every main-paper result (projected kernel, no KTA).
MAIN_KERNEL = "projected_nokta"

OBS_STYLES = {
    "ZZZ_adj":   {"color": "#1f77b4", "label": "Z+ZZ-adj (baseline)", "ls": "-",  "marker": "o"},
    "XYZ":       {"color": "#ff7f0e", "label": "X+Y+Z",               "ls": "--", "marker": "s"},
    "XYZ_ZZadj": {"color": "#2ca02c", "label": "X+Y+Z+ZZ-adj",        "ls": "-.", "marker": "^"},
    "XYZ_ZZall": {"color": "#d62728", "label": "X+Y+Z+ZZ-all",        "ls": ":",  "marker": "D"},
}

CLASSICAL_STYLES = {
    "rbf_svm":       {"color": "#9467bd", "label": "RBF-SVM",       "ls": "--", "marker": "o"},
    "linear_svm":    {"color": "#8c564b", "label": "Linear-SVM",    "ls": "--", "marker": "s"},
    "random_forest": {"color": "#e377c2", "label": "Random Forest", "ls": "-.", "marker": "D"},
}

QUANTUM_BASELINE_STYLES = {
    "fidelity": {
        "color": "#7f7f7f", "label": "Fidelity kernel (CMI)", "ls": "--", "marker": "s"
    },
    "iqp": {
        "color": "#bcbd22", "label": "IQP kernel (CMI)", "ls": ":", "marker": "D"
    },
    "projected_nokta_random": {
        "color": "#17becf", "label": "Projected XYZ+ZZ-adj (random grouping)",
        "ls": "-.", "marker": "v"
    },
}

PAPER_DATASETS = ["satellite", "nsl-kdd", "mammography", "unsw"]
OBS_ORDER = ["ZZZ_adj", "XYZ", "XYZ_ZZadj", "XYZ_ZZall"]
PAIR_KEY = ("dataset", "n_train", "random_state")  # how paired tests line up rows

_DS_LABEL = {
    "satellite":   "SATELLITE",
    "pendigits":   "PENDIGITS",
    "cardio":      "CARDIO",
    "mammography": "MAMMOGRAPHY",
    "unsw":        "UNSW",
    "nsl-kdd":     "NSL-KDD",
}

# Yellow annotation box used for statistics on every figure.
_STAT_BOX = dict(boxstyle="round,pad=0.3", facecolor="lightyellow", edgecolor="gray")


# ─────────────────────────────────────────────────────────────────────────────
# Small helpers
# ─────────────────────────────────────────────────────────────────────────────

def _ds_label(ds: str) -> str:
    return _DS_LABEL.get(ds, ds.upper())


def _sig_stars(p: float) -> str:
    """Conventional significance marker for a p-value."""
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return "ns"


def _save_figure(fig, filename: str, tight: bool = True) -> None:
    """Save ``fig`` as PNG and PDF in FIGURES_DIR, then close it."""
    path = FIGURES_DIR / filename
    kwargs = {"dpi": 150, "bbox_inches": "tight"} if tight else {"dpi": 150}
    fig.savefig(path, **kwargs)
    fig.savefig(path.with_suffix(".pdf"), **kwargs)
    plt.close(fig)
    print(f"Saved: {path}")


def _main_results(df: pd.DataFrame) -> pd.DataFrame:
    """Rows from the main projected-kernel (no-KTA) runs."""
    return df[df["kernel_type"] == MAIN_KERNEL]


def _row_of_axes(n: int):
    """1×n subplot row sized for the per-dataset figures."""
    fig, axes = plt.subplots(1, n, figsize=(3.8 * n, 4.5), sharey=False)
    if n == 1:
        axes = [axes]
    return fig, axes


def _mean_std(df, group_cols, val_col):
    g = df.groupby(group_cols)[val_col]
    return g.mean(), g.std().fillna(0)


def _plot_curve(ax, sub: pd.DataFrame, metric: str, style: Dict, label: str,
                ms: int = 5, band_alpha: Optional[float] = 0.12, **line_kwargs) -> None:
    """Mean of ``metric`` vs n_train (± 1 std band across seeds)."""
    means, stds = _mean_std(sub, "n_train", metric)
    xs = means.index.values
    ax.plot(xs, means.values, color=style["color"], ls=style["ls"],
            marker=style["marker"], ms=ms, label=label, **line_kwargs)
    if band_alpha is not None:
        ax.fill_between(xs, means - stds, means + stds, color=style["color"], alpha=band_alpha)


def _plot_fit_line(ax, x: np.ndarray, y: np.ndarray, pad: float = 0.0, **style) -> None:
    """Least-squares line through (x, y) drawn across the data range."""
    m, b = np.polyfit(x, y, 1)
    xline = np.linspace(x.min() - pad, x.max() + pad, 200)
    ax.plot(xline, m * xline + b, "k--", **style)


def _style_dataset_axis(ax, ds: str, xlabel: str, ylabel: str) -> None:
    ax.set_title(_ds_label(ds), fontsize=14, fontweight="bold")
    ax.set_xlabel(xlabel, fontsize=12)
    ax.set_ylabel(ylabel, fontsize=12)
    ax.grid(True, alpha=0.25)


def _dataset_legend_handles() -> List[Line2D]:
    return [
        Line2D([0], [0], marker="o", color="gray", ls="none", ms=7, label="Primary datasets"),
        Line2D([0], [0], marker="^", color="gray", ls="none", ms=7, label="Secondary datasets"),
    ]


# ─────────────────────────────────────────────────────────────────────────────
# Loading
# ─────────────────────────────────────────────────────────────────────────────

def load_data(path: str) -> pd.DataFrame:
    """Flatten the sample-efficiency results JSON into one row per run."""
    with open(path) as f:
        raw = json.load(f)
    return pd.DataFrame([{
        "dataset":           r["dataset"],
        "kernel_type":       r.get("kernel_type", "fidelity"),
        "observable_set":    r.get("observable_set", "none"),
        "grouping_strategy": r.get("grouping_strategy", "conditional_mi"),
        "random_state":      r["random_state"],
        "n_train":           r.get("n_train_samples"),
        "f1":                r["test_f1"],
        "auc":               r["test_roc_auc"],
        "effective_rank":    r.get("effective_rank"),
        "concentration":     r.get("concentration"),
        "spectral_decay":    r.get("spectral_decay"),
        "train_time_s":      r["train_time_s"],
    } for r in raw])


def _load_gamma_condition_records(path: str) -> pd.DataFrame | None:
    """
    Load matched_gamma.json / optimized_gamma.json with normalized columns
    (dataset, observable_set, n_train, random_state, f1), so all three
    bandwidth conditions can share the same pooling and boxplot code.
    """
    p = Path(path)
    if not p.exists():
        return None
    with open(p) as f:
        raw = json.load(f)
    return pd.DataFrame([{
        "dataset":        r["dataset"],
        "observable_set": r["observable_set"],
        "n_train":        r["n_train_samples"],
        "random_state":   r["random_state"],
        "f1":             r["test_f1"],
    } for r in raw])


# ─────────────────────────────────────────────────────────────────────────────
# Figures 1–2: metric vs. training size
# ─────────────────────────────────────────────────────────────────────────────

def _observable_metric_curves(df: pd.DataFrame, metric: str, ylabel: str,
                              title: str, filename: str) -> None:
    """One panel per paper dataset; one line per observable set (mean ± std over seeds)."""
    proj = _main_results(df)
    fig, axes = _row_of_axes(len(PAPER_DATASETS))

    for ax, ds in zip(axes, PAPER_DATASETS):
        ds_proj = proj[proj["dataset"] == ds]
        for obs in OBS_ORDER:
            sub = ds_proj[ds_proj["observable_set"] == obs]
            if not sub.empty:
                _plot_curve(ax, sub, metric, OBS_STYLES[obs], OBS_STYLES[obs]["label"])

        ax.set_xscale("log")
        _style_dataset_axis(ax, ds, "Training samples", ylabel if ax == axes[0] else "")
        ax.legend(fontsize=10, frameon=False)

    fig.suptitle(title, fontsize=16, y=1.01)
    fig.tight_layout()
    _save_figure(fig, filename)


def fig1_observable_f1_curves(df: pd.DataFrame) -> None:
    """Paper Fig. 3: test F1 vs. training size, per dataset and observable set."""
    _observable_metric_curves(df, "f1", "Test F1",
                              "F1 vs. Training Size by Observable Set",
                              "fig1_observable_f1_curves.png")


def fig2_observable_auc_curves(df: pd.DataFrame) -> None:
    """Same layout as fig1 but for ROC-AUC (not used in the paper)."""
    _observable_metric_curves(df, "auc", "ROC-AUC",
                              "ROC-AUC vs. Training Size by Observable Set",
                              "fig2_observable_auc_curves.png")


# ─────────────────────────────────────────────────────────────────────────────
# Kernel diagnostics
# ─────────────────────────────────────────────────────────────────────────────

def fig3_kernel_metrics_vs_obs(df: pd.DataFrame) -> None:
    """
    Bar chart grid: rows = (effective rank, concentration, spectral decay),
    columns = datasets, one bar per observable set (mean ± std over n and seeds).
    """
    proj = df[(df["kernel_type"] == MAIN_KERNEL) & df["effective_rank"].notna()]
    datasets = [ds for ds in PAPER_DATASETS if not proj[proj["dataset"] == ds].empty]

    metrics = [
        ("effective_rank", "Effective Rank"),
        ("concentration",  "Off-diag Kernel Variance"),
        ("spectral_decay", "Spectral Decay (λ₅/λ₁)"),
    ]

    n_ds = len(datasets)
    fig, axes = plt.subplots(len(metrics), n_ds,
                             figsize=(3.5 * n_ds, 4.0 * len(metrics)), squeeze=False)
    colors = [OBS_STYLES[o]["color"] for o in OBS_ORDER]

    for row, (metric, ylabel) in enumerate(metrics):
        for col, ds in enumerate(datasets):
            ax = axes[row][col]
            ds_data = proj[proj["dataset"] == ds]

            means, stds, labels = [], [], []
            for obs in OBS_ORDER:
                sub = ds_data[ds_data["observable_set"] == obs][metric].dropna()
                if sub.empty:
                    continue
                means.append(sub.mean())
                stds.append(sub.std())
                labels.append(OBS_STYLES[obs]["label"])

            x = np.arange(len(means))
            ax.bar(x, means, yerr=stds, capsize=4, color=colors[:len(means)], alpha=0.8,
                   error_kw={"elinewidth": 1.5})
            ax.set_xticks(x)
            ax.set_xticklabels(labels, rotation=25, ha="right", fontsize=10)
            ax.set_ylabel(ylabel if col == 0 else "", fontsize=12)
            if row == 0:
                ax.set_title(_ds_label(ds), fontsize=14, fontweight="bold")
            ax.grid(axis="y", alpha=0.25)

    fig.suptitle("Kernel Metrics by Observable Set (mean across n and seeds)",
                 fontsize=16, y=1.01)
    fig.tight_layout()
    _save_figure(fig, "fig3_kernel_metrics_by_obs.png")


def fig4_effective_rank_vs_f1(df: pd.DataFrame) -> None:
    """
    Paper Fig. 8: effective rank vs. F1 after removing (dataset, n_train)
    means from both, i.e. controlling for dataset and training size.
    """
    proj = df[(df["kernel_type"] == MAIN_KERNEL)
              & df["effective_rank"].notna()
              & df["dataset"].isin(PAPER_DATASETS)].copy()

    grp_means = proj.groupby(["dataset", "n_train"])[["effective_rank", "f1"]].transform("mean")
    proj["er_resid"] = proj["effective_rank"] - grp_means["effective_rank"]
    proj["f1_resid"] = proj["f1"] - grp_means["f1"]

    rho, p = scipy.stats.spearmanr(proj["er_resid"], proj["f1_resid"])

    fig, ax = plt.subplots(figsize=(7, 5))
    for obs in OBS_ORDER:
        sub = proj[proj["observable_set"] == obs]
        if sub.empty:
            continue
        style = OBS_STYLES[obs]
        ax.scatter(sub["er_resid"], sub["f1_resid"], color=style["color"],
                   marker=style["marker"], s=40, alpha=0.65, label=style["label"])

    x = proj["er_resid"].values
    y = proj["f1_resid"].values
    if len(x) >= 3:
        _plot_fit_line(ax, x, y, lw=1.2, alpha=0.5, label="OLS fit")

    ax.annotate(f"Spearman ρ = {rho:.3f}  (p = {p:.3e})",
                xy=(0.04, 0.94), xycoords="axes fraction", fontsize=11, bbox=_STAT_BOX)
    ax.axhline(0, color="gray", ls="--", lw=0.8, alpha=0.6)
    ax.axvline(0, color="gray", ls="--", lw=0.8, alpha=0.6)

    ax.set_xlabel("Effective Rank (within-condition residual)", fontsize=12)
    ax.set_ylabel("F1 (within-condition residual)", fontsize=12)
    ax.set_title("Effective Rank vs. F1 (controlling for dataset and training size)", fontsize=14)
    ax.legend(fontsize=10, loc="lower right", frameon=False)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    _save_figure(fig, "fig4_effective_rank_vs_f1.png")


def fig4b_per_dataset_scatter(df: pd.DataFrame) -> None:
    """Paper Fig. 9: effective rank vs. F1, one panel per dataset (2×3 grid)."""
    proj = df[(df["kernel_type"] == MAIN_KERNEL) & df["effective_rank"].notna()].copy()

    datasets = sorted(proj["dataset"].unique())
    n_cols = 3
    n_rows = (len(datasets) + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4.5 * n_cols, 4.5 * n_rows), squeeze=False)

    handles, labels = [], []
    for idx, ds in enumerate(datasets):
        row, col = divmod(idx, n_cols)
        ax = axes[row][col]
        sub_ds = proj[proj["dataset"] == ds]

        for obs in OBS_ORDER:
            sub = sub_ds[sub_ds["observable_set"] == obs]
            if sub.empty:
                continue
            style = OBS_STYLES[obs]
            sc = ax.scatter(sub["effective_rank"], sub["f1"], color=style["color"],
                            marker=style["marker"], s=30, alpha=0.65, label=style["label"])
            if style["label"] not in labels:
                handles.append(sc)
                labels.append(style["label"])

        if len(sub_ds) >= 4:
            rho, p = scipy.stats.spearmanr(sub_ds["effective_rank"], sub_ds["f1"])
            if abs(rho) < 0.1:
                rho_color = "#666666"
            elif rho > 0:
                rho_color = "#1a7a1a"
            else:
                rho_color = "#b32424"
            ax.annotate(f"ρ={rho:.3f} p={p:.2e}", xy=(0.04, 0.94), xycoords="axes fraction",
                        fontsize=10, color=rho_color, fontweight="bold", bbox=_STAT_BOX)
            if p < 0.05:
                _plot_fit_line(ax, sub_ds["effective_rank"].values, sub_ds["f1"].values,
                               lw=1.0, alpha=0.5)

        _style_dataset_axis(ax, ds, "Effective Rank", "Test F1" if col == 0 else "")

    for idx in range(len(datasets), n_rows * n_cols):
        row, col = divmod(idx, n_cols)
        axes[row][col].set_visible(False)

    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=10,
               bbox_to_anchor=(0.5, 0.0))
    fig.suptitle(
        "Effective Rank vs. F1 per Dataset\n"
        "(CARDIO and PENDIGITS included for moderator analysis only — not primary evaluation sets)",
        fontsize=16, y=1.01
    )
    fig.tight_layout(rect=[0, 0.06, 1, 1])
    _save_figure(fig, "fig4b_per_dataset_scatter.png")


def fig5_f1_abs_heatmap(df: pd.DataFrame) -> None:
    """Paper Fig. 4: mean F1 per (dataset, observable set) as an annotated heatmap."""
    proj = _main_results(df)

    mat = np.array([
        [
            float(sub["f1"].mean()) if not sub.empty else np.nan
            for sub in (proj[(proj["dataset"] == ds) & (proj["observable_set"] == obs)]
                        for obs in OBS_ORDER)
        ]
        for ds in PAPER_DATASETS
    ])
    row_labels = [_ds_label(ds) for ds in PAPER_DATASETS]
    col_labels = [OBS_STYLES[o]["label"] for o in OBS_ORDER]

    fig, ax = plt.subplots(figsize=(9, 4.2))
    im = ax.imshow(mat, cmap="YlGn", vmin=np.nanmin(mat) - 0.01, vmax=np.nanmax(mat) + 0.01,
                   aspect="auto")

    ax.set_xticks(range(len(col_labels)))
    ax.set_xticklabels(col_labels, rotation=20, ha="right", fontsize=11)
    ax.set_yticks(range(len(row_labels)))
    ax.set_yticklabels(row_labels, fontsize=12)

    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            if not np.isnan(mat[i, j]):
                ax.text(j, i, f"{mat[i, j]:.3f}", ha="center", va="center",
                        fontsize=11, color="black")

    plt.colorbar(im, ax=ax, label="Mean F1", shrink=0.8)
    ax.set_title("Mean F1 by Observable Set and Dataset (within-quantum)", fontsize=14)
    fig.tight_layout()
    _save_figure(fig, "fig5_f1_abs_heatmap.png")


# ─────────────────────────────────────────────────────────────────────────────
# Boxplots with paired Wilcoxon tests against the baseline
# ─────────────────────────────────────────────────────────────────────────────

def _sorted_f1(source: pd.DataFrame, obs: str, pair_key=PAIR_KEY) -> np.ndarray:
    """F1 values for one observable set, sorted so paired tests line up across sets."""
    return (source[source["observable_set"] == obs]
            .dropna(subset=["f1"])
            .sort_values(list(pair_key))["f1"]
            .values)


def _pooled_f1_groups(source: pd.DataFrame, pair_key=PAIR_KEY):
    """Return ([F1 array per observable set], [labels]) in OBS_ORDER."""
    groups = [_sorted_f1(source, obs, pair_key) for obs in OBS_ORDER]
    labels = [OBS_STYLES[obs]["label"] for obs in OBS_ORDER]
    return groups, labels


def _annotate_boxplot_sig(ax, groups, y_frac: float = 0.98) -> None:
    """
    Paired Wilcoxon signed-rank test of each group against groups[0]
    (the ZZZ_adj baseline), written as ns/*/**/*** above each box.
    """
    if not groups or len(groups[0]) < 2:
        return
    base = groups[0]
    y_max = ax.get_ylim()[1]
    for j, grp in enumerate(groups[1:], start=1):
        if len(grp) < 2:
            continue
        n_min = min(len(base), len(grp))
        try:
            _, p = scipy.stats.wilcoxon(base[:n_min], grp[:n_min])
            ax.text(j + 1, y_max * y_frac, _sig_stars(p), ha="center", va="top", fontsize=11)
        except Exception:
            pass


def _draw_f1_boxplot(ax, groups, labels, ylabel: str, title: str = "") -> None:
    colors = [OBS_STYLES[o]["color"] for o in OBS_ORDER]
    bp = ax.boxplot(groups, patch_artist=True, medianprops={"color": "black", "lw": 2})
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.75)
    ax.set_xticklabels(labels, rotation=18, ha="right", fontsize=11)
    ax.set_ylabel(ylabel, fontsize=12)
    if title:
        ax.set_title(title, fontsize=13)
    ax.grid(axis="y", alpha=0.25)


def _single_boxplot_figure(source: pd.DataFrame, ylabel: str, title: str,
                           filename: str, title_fontsize: int = 13) -> None:
    groups, labels = _pooled_f1_groups(source)
    fig, ax = plt.subplots(figsize=(9, 5))
    _draw_f1_boxplot(ax, groups, labels, ylabel=ylabel)
    ax.set_title(title, fontsize=title_fontsize)
    _annotate_boxplot_sig(ax, groups)
    fig.tight_layout()
    _save_figure(fig, filename, tight=False)


def fig6_obs_f1_boxplot(df: pd.DataFrame) -> None:
    """Paper Fig. 5: F1 distribution per observable set, pooled over datasets, n, and seeds."""
    proj = df[(df["kernel_type"] == MAIN_KERNEL) & df["dataset"].isin(PAPER_DATASETS)]
    _single_boxplot_figure(
        proj, ylabel="Test F1",
        title="F1 Distribution by Observable Set (all datasets, n, seeds pooled)",
        filename="fig6_f1_boxplot_by_obs.png", title_fontsize=14,
    )


def fig10_optimized_gamma_boxplot(opt_path: str = "results/optimized_gamma.json") -> None:
    """
    Same boxplot as fig6, but each observable set uses its own
    validation-selected gamma (experiment C).
    """
    if not Path(opt_path).exists():
        print(f"\n  [skip] Figure 10 (optimized-gamma boxplot) — {opt_path} not found "
              f"(run `python experiments.py --optimized-gamma` first)")
        return
    _single_boxplot_figure(
        _load_gamma_condition_records(opt_path),
        ylabel="Test F1 (at validation-selected γ)",
        title="F1 by Observable Set, Optimized Bandwidth (γ)",
        filename="fig10_optimized_gamma_boxplot.png",
    )


def fig_matched_gamma_boxplot(matched_path: str = "results/matched_gamma.json") -> None:
    """
    Same boxplot as fig6, but every observable set uses the baseline's
    (Z+ZZ-adj) gamma (experiment A).
    """
    if not Path(matched_path).exists():
        print(f"\n  [skip] Figure (matched-gamma boxplot) — {matched_path} not found "
              f"(run `python experiments.py --matched-gamma` first)")
        return
    _single_boxplot_figure(
        _load_gamma_condition_records(matched_path),
        ylabel="Test F1 (matched γ)",
        title="F1 by Observable Set, Matched Bandwidth (γ)",
        filename="fig_matched_gamma_boxplot.png",
    )


def fig_gamma_conditions_combined(
    df: pd.DataFrame,
    matched_path: str = "results/matched_gamma.json",
    opt_path: str = "results/optimized_gamma.json",
) -> None:
    """
    Paper Fig. 6: three boxplot panels (convention / matched / optimized
    gamma) on a shared y-axis, so the significance pattern can be compared
    across bandwidth conditions at a glance.
    """
    matched = _load_gamma_condition_records(matched_path)
    opt = _load_gamma_condition_records(opt_path)
    if matched is None or opt is None:
        missing = matched_path if matched is None else opt_path
        print(f"\n  [skip] Combined gamma-conditions figure — {missing} not found")
        return

    conv = df[(df["kernel_type"] == MAIN_KERNEL) & df["dataset"].isin(PAPER_DATASETS)]
    conditions = [
        ("Convention γ", conv, "Test F1"),
        ("Matched γ", matched, "Test F1 (matched γ)"),
        ("Optimized γ", opt, "Test F1 (at validation-selected γ)"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 5), sharey=True)
    for ax, (title, source, ylabel) in zip(axes, conditions):
        groups, labels = _pooled_f1_groups(source)
        _draw_f1_boxplot(ax, groups, labels, ylabel=ylabel if ax == axes[0] else "", title=title)
        _annotate_boxplot_sig(ax, groups)

    fig.suptitle("F1 by Observable Set Across Bandwidth (γ) Conditions", fontsize=16, y=1.03)
    fig.tight_layout()
    _save_figure(fig, "fig_gamma_conditions_combined.png")


# ─────────────────────────────────────────────────────────────────────────────
# Quantum baselines
# ─────────────────────────────────────────────────────────────────────────────

def fig7_quantum_baseline_comparison(df: pd.DataFrame) -> None:
    """
    Best projected observable set (XYZ_ZZadj, CMI grouping) vs. three
    quantum baselines: fidelity kernel, IQP kernel, random-grouped projected.
    """
    fig, axes = _row_of_axes(len(PAPER_DATASETS))

    for ax, ds in zip(axes, PAPER_DATASETS):
        in_ds = df["dataset"] == ds

        best = df[(df["kernel_type"] == MAIN_KERNEL) & (df["observable_set"] == "XYZ_ZZadj") & in_ds]
        if not best.empty:
            _plot_curve(ax, best, "f1", OBS_STYLES["XYZ_ZZadj"], "Projected XYZ+ZZ-adj (CMI)",
                        band_alpha=0.15, lw=2)

        fid = df[(df["kernel_type"] == "fidelity") & in_ds]
        if not fid.empty:
            style = QUANTUM_BASELINE_STYLES["fidelity"]
            _plot_curve(ax, fid, "f1", style, style["label"], ms=4, band_alpha=0.10)

        iqp = df[(df["kernel_type"] == "iqp") & in_ds]
        if not iqp.empty:
            style = QUANTUM_BASELINE_STYLES["iqp"]
            _plot_curve(ax, iqp, "f1", style, style["label"], ms=4, band_alpha=None)

        if "grouping_strategy" in df.columns:
            rand = df[(df["kernel_type"] == MAIN_KERNEL)
                      & (df["grouping_strategy"] == "random")
                      & (df["observable_set"] == "XYZ_ZZadj")
                      & in_ds]
        else:
            rand = pd.DataFrame()
        if not rand.empty:
            style = QUANTUM_BASELINE_STYLES["projected_nokta_random"]
            _plot_curve(ax, rand, "f1", style, style["label"], ms=4, band_alpha=None)

        ax.set_xscale("log")
        _style_dataset_axis(ax, ds, "Training samples", "Test F1" if ax == axes[0] else "")
        ax.legend(fontsize=10, frameon=False)

    fig.suptitle("Best Observable Set vs Quantum Baselines", fontsize=16, y=1.01)
    fig.tight_layout()
    _save_figure(fig, "fig7_quantum_baseline_comparison.png")


# ─────────────────────────────────────────────────────────────────────────────
# Kernel-target alignment
# ─────────────────────────────────────────────────────────────────────────────

_KTA_OBS_SETS = set(OBS_ORDER)


def _mean_group_kta(record: dict) -> float:
    diags = record["kta_diagnostics"]
    return sum(d["kta_initial"] for d in diags) / len(diags)


def _kta_records(data: List[Dict], require_diagnostics: bool) -> pd.DataFrame:
    """One row per main-kernel run on a paper dataset, with its mean group KTA."""
    return pd.DataFrame([
        {
            "dataset":        r["dataset"],
            "observable_set": r["observable_set"],
            "n_train":        r["n_train_samples"],
            "random_state":   r["random_state"],
            "f1":             r["test_f1"],
            "kta":            _mean_group_kta(r),
        }
        for r in data
        if r["kernel_type"] == MAIN_KERNEL
        and r.get("observable_set") in _KTA_OBS_SETS
        and r["dataset"] in PAPER_DATASETS
        and (r.get("kta_diagnostics") or not require_diagnostics)
    ])


def plot_kta_and_f1_curves(data: List[Dict], save_path) -> None:
    """
    Two-row figure: KTA vs. training size (top) and F1 vs. training size
    (bottom), one column per paper dataset, shared legend below.
    """
    df = _kta_records(data, require_diagnostics=False)

    n_ds = len(PAPER_DATASETS)
    fig, axes = plt.subplots(2, n_ds, figsize=(3.8 * n_ds, 8.5), sharey=False)

    for col, ds in enumerate(PAPER_DATASETS):
        ax_kta, ax_f1 = axes[0][col], axes[1][col]
        ds_df = df[df["dataset"] == ds]

        for obs in OBS_ORDER:
            sub = ds_df[ds_df["observable_set"] == obs]
            if sub.empty:
                continue
            style = OBS_STYLES[obs]
            _plot_curve(ax_kta, sub, "kta", style, style["label"])
            _plot_curve(ax_f1, sub, "f1", style, style["label"])

        for ax in (ax_kta, ax_f1):
            ax.set_xscale("log")
            _style_dataset_axis(ax, ds, "Training samples", ax.get_ylabel())
            ax.xaxis.set_major_formatter(
                matplotlib.ticker.FuncFormatter(lambda x, _: f"{int(x):,}")
            )

        ax_kta.set_ylim(bottom=0)
        ax_kta.set_xlim(left=150)
        ax_kta.set_ylabel("Mean group KTA" if col == 0 else "", fontsize=12)
        ax_f1.set_ylabel("Test F1" if col == 0 else "", fontsize=12)

    handles = [
        plt.Line2D([0], [0], color=OBS_STYLES[obs]["color"], ls=OBS_STYLES[obs]["ls"],
                   marker=OBS_STYLES[obs]["marker"], ms=6, label=OBS_STYLES[obs]["label"])
        for obs in OBS_ORDER
    ]
    fig.legend(handles=handles, loc="lower center", ncol=4, fontsize=11,
               bbox_to_anchor=(0.5, 0.0))
    fig.suptitle("KTA and F1 vs. Training Size by Observable Set", fontsize=16, y=1.01)
    fig.tight_layout(rect=[0, 0.05, 1, 1])

    path = Path(save_path)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    fig.savefig(path.with_suffix(".pdf"), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {path}")


def fig8_kta_vs_f1_scatter(data: List[Dict]) -> None:
    """
    KTA vs. F1 scatter, one panel per paper dataset. Each point is one
    (seed, n_train, observable_set) run; Spearman ρ annotated per panel.
    """
    df = _kta_records(data, require_diagnostics=True)
    fig, axes = _row_of_axes(len(PAPER_DATASETS))
    labels_seen = set()

    for ax, ds in zip(axes, PAPER_DATASETS):
        ds_df = df[df["dataset"] == ds]

        for obs in OBS_ORDER:
            sub = ds_df[ds_df["observable_set"] == obs]
            if sub.empty:
                continue
            style = OBS_STYLES[obs]
            ax.scatter(sub["kta"], sub["f1"], color=style["color"], marker=style["marker"],
                       s=35, alpha=0.65, label=style["label"])
            labels_seen.add(style["label"])

        if len(ds_df) >= 4:
            rho, p = scipy.stats.spearmanr(ds_df["kta"], ds_df["f1"])
            ax.annotate(f"ρ={rho:.3f} {_sig_stars(p)}", xy=(0.05, 0.94),
                        xycoords="axes fraction", fontsize=11, bbox=_STAT_BOX)
            if p < 0.05:
                _plot_fit_line(ax, ds_df["kta"].values, ds_df["f1"].values, lw=1.0, alpha=0.5)

        _style_dataset_axis(ax, ds, "Mean Group KTA", "Test F1" if ax == axes[0] else "")

    shown = [o for o in OBS_ORDER if OBS_STYLES[o]["label"] in labels_seen]
    fig.legend(
        [plt.Line2D([0], [0], color=OBS_STYLES[o]["color"], ls="none",
                    marker=OBS_STYLES[o]["marker"], ms=7) for o in shown],
        [OBS_STYLES[o]["label"] for o in shown],
        loc="lower center", ncol=4, fontsize=10, bbox_to_anchor=(0.5, 0.0),
    )
    fig.suptitle("KTA vs. F1 by Observable Set and Dataset", fontsize=16, y=1.01)
    fig.tight_layout(rect=[0, 0.06, 1, 1])
    _save_figure(fig, "fig8_kta_vs_f1_scatter.png")


# ─────────────────────────────────────────────────────────────────────────────
# Table II and bandwidth sweep
# ─────────────────────────────────────────────────────────────────────────────

def _condition_sig_vs_baseline(source: pd.DataFrame, obs: str, pair_key=PAIR_KEY) -> str:
    """Paired Wilcoxon signed-rank test of ``obs`` against the ZZZ_adj baseline in ``source``."""
    if obs == "ZZZ_adj":
        return "—"
    baseline_vals = _sorted_f1(source, "ZZZ_adj", pair_key)
    obs_vals = _sorted_f1(source, obs, pair_key)
    if len(obs_vals) < 2 or len(baseline_vals) < 2:
        return "n/a"
    n_min = min(len(obs_vals), len(baseline_vals))
    try:
        _, p = scipy.stats.wilcoxon(baseline_vals[:n_min], obs_vals[:n_min])
        return _sig_stars(p)
    except Exception:
        return "n/a"


def _write_table2_latex(rows: List[Dict], path: Path) -> None:
    def cell(mean: float, sig: str) -> str:
        text = f"{mean:.4f}"
        if sig not in ("—", "n/a"):
            text += f"$^{{{sig}}}$"
        return text

    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Mean test F1 by observable set across bandwidth ($\gamma$) conditions.}",
        r"\label{tab:gamma-conditions}",
        r"\begin{tabular}{lccc}",
        r"\toprule",
        r"Observable Set & Convention $\gamma$ & Matched $\gamma$ & Optimized $\gamma$ \\",
        r"\midrule",
    ]
    for row in rows:
        lines.append(
            f"{row['label']} & {row['conv_mean']:.4f} & "
            f"{cell(row['matched_mean'], row['matched_sig'])} & "
            f"{cell(row['opt_mean'], row['opt_sig'])} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]

    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"Saved: {path}")


def _mean_or_nan(values: pd.Series) -> float:
    return float(values.mean()) if len(values) else float("nan")


def table2_matched_gamma(
    df: pd.DataFrame,
    matched_path: str = "results/matched_gamma.json",
    opt_path: str = "results/optimized_gamma.json",
) -> None:
    """
    Paper Table II: mean F1 per observable set under convention / matched /
    optimized gamma, pooled across datasets, n_train and seeds, with paired
    Wilcoxon tests against the baseline within each condition.

    Prints the table and writes a LaTeX booktabs version.
    """
    matched = _load_gamma_condition_records(matched_path)
    if matched is None:
        print(f"\n  [skip] Table II — {matched_path} not found "
              f"(run `python experiments.py --matched-gamma` first)")
        return

    opt = _load_gamma_condition_records(opt_path)
    if opt is None:
        print(f"\n  [skip] Table II optimized-gamma column — {opt_path} not found "
              f"(run `python experiments.py --optimized-gamma` first)")

    conv = df[(df["kernel_type"] == MAIN_KERNEL) & df["dataset"].isin(PAPER_DATASETS)]

    print("\n" + "=" * 122)
    print(f"{'Table II: Mean F1 by observable set across bandwidth (gamma) conditions':^122}")
    print("=" * 122)
    print(f"{'Observable Set':<24}{'Mean F1 (convention g)':<24}"
          f"{'Mean F1 (matched g)':<22}{'sig':<6}"
          f"{'Mean F1 (optimized g)':<24}{'sig':<6}")
    print("-" * 122)

    rows = []
    for obs in OBS_ORDER:
        conv_vals = conv[conv["observable_set"] == obs]["f1"]
        conv_mean = float(conv_vals.mean()) if not conv_vals.empty else float("nan")

        matched_mean = _mean_or_nan(matched[matched["observable_set"] == obs]["f1"].dropna())
        matched_sig = _condition_sig_vs_baseline(matched, obs)

        if opt is not None:
            opt_mean = _mean_or_nan(opt[opt["observable_set"] == obs]["f1"].dropna())
            opt_sig = _condition_sig_vs_baseline(opt, obs)
        else:
            opt_mean, opt_sig = float("nan"), "n/a"

        label = OBS_STYLES[obs]["label"]
        print(f"{label:<24}{conv_mean:<24.4f}{matched_mean:<22.4f}{matched_sig:<6}"
              f"{opt_mean:<24.4f}{opt_sig:<6}")
        rows.append({
            "label": label, "conv_mean": conv_mean,
            "matched_mean": matched_mean, "matched_sig": matched_sig,
            "opt_mean": opt_mean, "opt_sig": opt_sig,
        })

    print("=" * 122)

    if opt is not None:
        _write_table2_latex(rows, FIGURES_DIR / "table2_gamma_conditions.tex")


def fig9_bandwidth_sweep(sweep_path: str = "results/gamma_sweep.json") -> None:
    """
    Paper Fig. 7: bandwidth-alone sweep for X+Y+Z+ZZ-adj. One panel per
    dataset; x = gamma (log), y = test F1 (mean ± std over seeds and n_train).
    The dashed line marks the mean convention gamma used in the main results.
    """
    sweep_file = Path(sweep_path)
    if not sweep_file.exists():
        print(f"\n  [skip] Figure 9 (bandwidth sweep) — {sweep_path} not found "
              f"(run `python experiments.py --bandwidth-sweep` first)")
        return

    with open(sweep_file) as f:
        sweep = pd.DataFrame(json.load(f))

    datasets = [ds for ds in PAPER_DATASETS if ds in sweep["dataset"].unique()]
    if not datasets:
        print("  [skip] Figure 9 — no paper-dataset rows in gamma_sweep.json")
        return

    fig, axes = _row_of_axes(len(datasets))
    style = OBS_STYLES["XYZ_ZZadj"]
    curve_handle = vline_handle = None

    for ax, ds in zip(axes, datasets):
        sub = sweep[sweep["dataset"] == ds]
        # Group by the shared gamma_factor grid, not absolute gamma: the
        # convention gamma differs slightly per (n_train, seed), so absolute
        # gamma values would almost never pool across runs.
        grouped = sub.groupby("gamma_factor")["test_f1"]
        means = grouped.mean().sort_index()
        stds = grouped.std().fillna(0).sort_index()
        xs = sub.groupby("gamma_factor")["gamma"].mean().sort_index().values

        curve_handle, = ax.plot(xs, means.values, color=style["color"], ls=style["ls"],
                                marker=style["marker"], ms=5, label=style["label"])
        ax.fill_between(xs, means - stds, means + stds, color=style["color"], alpha=0.15)

        vline_handle = ax.axvline(float(sub["gamma_convention"].mean()), color="gray",
                                  ls="--", lw=1.2, alpha=0.8, label="Convention γ (main results)")

        ax.annotate(f"ΔF1 range: {float(means.max() - means.min()):.3f}",
                    xy=(0.04, 0.05), xycoords="axes fraction", fontsize=10, bbox=_STAT_BOX)

        ax.set_xscale("log")
        _style_dataset_axis(ax, ds, "γ (log scale)", "Test F1" if ax == axes[0] else "")

    fig.legend(handles=[curve_handle, vline_handle], loc="lower center", ncol=2,
               fontsize=10, frameon=False, bbox_to_anchor=(0.5, 0.0))
    fig.suptitle("Bandwidth-Alone Sweep — X+Y+Z+ZZ-adj (reference magnitude)",
                 fontsize=16, y=1.01)
    fig.tight_layout(rect=[0, 0.06, 1, 1])
    _save_figure(fig, "fig9_gamma_sweep.png")


# ─────────────────────────────────────────────────────────────────────────────
# Console summaries
# ─────────────────────────────────────────────────────────────────────────────

def print_noisy_validation_summary(path: str = "results/noisy_validation.json") -> None:
    """
    Print the exact-vs-noisy F1 comparison from the single noisy-simulation
    run (one dataset, one seed). Deliberately not a figure: with n=1 there is
    no meaningful error bar.
    """
    p = Path(path)
    if not p.exists():
        print(f"\n  [skip] Noisy-validation summary — {path} not found")
        return

    with open(p) as f:
        rec = json.load(f)

    sim_f1, noisy_f1 = rec["sim_f1"], rec["noisy_f1"]
    abs_drop = sim_f1 - noisy_f1
    rel_drop = abs_drop / sim_f1 if sim_f1 else float("nan")

    print("\n" + "=" * 80)
    print("Noisy-simulation validation (preliminary, n=1 — not a figure)")
    print("=" * 80)
    print(f"  Backend: {rec.get('fake_backend', '?')}   Groups: {rec.get('groups', '?')}")
    print(f"  Sim F1:   {sim_f1:.4f}")
    print(f"  Noisy F1: {noisy_f1:.4f}")
    print(f"  Absolute drop: {abs_drop:+.4f}   Relative drop: {rel_drop:+.2%}")
    print("=" * 80)


def print_summary_table(df: pd.DataFrame) -> None:
    """Mean F1 and effective rank tables, plus within-dataset rank–F1 correlations."""
    proj = _main_results(df)
    rbf = df[df["kernel_type"] == "rbf_svm"]

    print("\n" + "=" * 80)
    print(f"{'Mean F1 by Observable Set and Dataset (across all n and seeds)':^80}")
    print("=" * 80)
    header = f"{'Dataset':<14}" + "".join(f"{o:<14}" for o in OBS_ORDER) + f"{'RBF-SVM':<12}"
    print(header)
    print("-" * 80)

    for ds in PAPER_DATASETS:
        row = f"{_ds_label(ds):<14}"
        for obs in OBS_ORDER:
            vals = proj[(proj["dataset"] == ds) & (proj["observable_set"] == obs)]["f1"]
            row += f"{vals.mean():.4f}±{vals.std():.3f}  " if not vals.empty else f"{'---':<14}"
        rbf_vals = rbf[rbf["dataset"] == ds]["f1"]
        row += f"{rbf_vals.mean():.4f}" if not rbf_vals.empty else "---"
        print(row)
    print("=" * 80)

    print("\n" + "=" * 80)
    print(f"{'Mean Effective Rank by Observable Set and Dataset':^80}")
    print("=" * 80)
    print(header.replace("RBF-SVM", ""))
    print("-" * 80)

    proj_er = proj[proj["effective_rank"].notna()]
    for ds in PAPER_DATASETS:
        row = f"{_ds_label(ds):<14}"
        for obs in OBS_ORDER:
            vals = proj_er[(proj_er["dataset"] == ds)
                           & (proj_er["observable_set"] == obs)]["effective_rank"]
            row += f"{vals.mean():.2f}±{vals.std():.2f}     " if not vals.empty else f"{'---':<14}"
        print(row)
    print("=" * 80)

    print("\n" + "=" * 80)
    print("Within-dataset Spearman ρ (effective_rank vs F1, controlling for n_train)")
    print("=" * 80)
    for ds in PAPER_DATASETS:
        sub = proj_er[proj_er["dataset"] == ds].copy()
        if len(sub) < 4:
            print(f"  {_DS_LABEL.get(ds, ds):<14} insufficient data")
            continue
        grp_means = sub.groupby("n_train")[["effective_rank", "f1"]].transform("mean")
        sub["er_r"] = sub["effective_rank"] - grp_means["effective_rank"]
        sub["f1_r"] = sub["f1"] - grp_means["f1"]
        rho, p = scipy.stats.spearmanr(sub["er_r"], sub["f1_r"])
        print(f"  {_DS_LABEL.get(ds, ds):<14} ρ={rho:+.3f}  p={p:.3e}  {_sig_stars(p)}")
    print("=" * 80)


# ─────────────────────────────────────────────────────────────────────────────
# Dataset-geometry analyses (use compute_complexity_metrics.py outputs)
# ─────────────────────────────────────────────────────────────────────────────

def fig_intrinsic_dim_mechanism(
    complexity_csv: str = "results/figures/complexity_metrics.csv",
    complexity_json: str = "results/figures/complexity_metrics.json",
) -> None:
    """
    Two figures:
    - fig_intrinsic_dim_pca_curves.png — cumulative PCA variance per dataset.
    - fig_intrinsic_dim_scatter.png    — intrinsic-dimension fraction vs. mean ΔF1.
    """
    df = pd.read_csv(complexity_csv, index_col="dataset")
    with open(complexity_json) as f:
        cjson = json.load(f)

    delta_vals = df["mean_delta_F1"].values
    norm = Normalize(vmin=delta_vals.min(), vmax=delta_vals.max())
    cmap = plt.cm.YlOrRd

    # Panel A: PCA curves
    fig_a, ax_pca = plt.subplots(figsize=(7, 5))
    for ds in df.index:
        if ds not in cjson or "pca_explained_variance_ratio" not in cjson[ds]:
            continue
        cumvar = np.cumsum(cjson[ds]["pca_explained_variance_ratio"])
        color = cmap(norm(df.loc[ds, "mean_delta_F1"]))
        ax_pca.plot(np.arange(1, len(cumvar) + 1), cumvar, color=color, lw=2,
                    label=_ds_label(ds))
        idx = np.searchsorted(cumvar, 0.95)
        if idx < len(cumvar):
            ax_pca.scatter([idx + 1], [cumvar[idx]], color=color, s=60, zorder=5)

    ax_pca.axhline(0.95, color="gray", ls="--", lw=1.0, alpha=0.7, label="95% threshold")
    ax_pca.set_xlabel("Number of PCA Components", fontsize=12)
    ax_pca.set_ylabel("Cumulative Explained Variance", fontsize=12)
    ax_pca.set_title("Feature Variance Structure by Dataset", fontsize=14, fontweight="bold")
    ax_pca.set_ylim(0, 1.02)
    ax_pca.grid(True, alpha=0.25)
    ax_pca.legend(fontsize=10, loc="lower right")
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    fig_a.colorbar(sm, ax=ax_pca, shrink=0.7, pad=0.02,
                   label="Mean ΔF1 (XYZ gain over baseline)")
    fig_a.tight_layout()
    _save_figure(fig_a, "fig_intrinsic_dim_pca_curves.png")

    # Panel B: scatter
    fig_b, ax_sc = plt.subplots(figsize=(6, 5))
    primary = set(PAPER_DATASETS)
    for ds in df.index:
        x = df.loc[ds, "intrinsic_dim_frac"]
        y = df.loc[ds, "mean_delta_F1"]
        ax_sc.scatter(x, y, color=cmap(norm(y)), s=90,
                      marker="o" if ds in primary else "^",
                      edgecolors="black", linewidths=0.7, zorder=4)
        ax_sc.annotate(_ds_label(ds), xy=(x, y),
                       xytext=(5, 4), textcoords="offset points", fontsize=11)

    x_vals = df["intrinsic_dim_frac"].values
    y_vals = df["mean_delta_F1"].values
    _plot_fit_line(ax_sc, x_vals, y_vals, pad=0.02, lw=1.2, alpha=0.5)
    rho, p = scipy.stats.spearmanr(x_vals, y_vals)
    ax_sc.annotate(f"Spearman ρ = {rho:.3f}  (p = {p:.3f}, n={len(df)})",
                   xy=(0.05, 0.93), xycoords="axes fraction", fontsize=11, bbox=_STAT_BOX)
    ax_sc.legend(handles=_dataset_legend_handles(), fontsize=10, loc="lower right")
    ax_sc.set_xlabel("Intrinsic Dimensionality Fraction\n"
                     "(PCA components for 95% var / total features)", fontsize=12)
    ax_sc.set_ylabel("Mean ΔF1\n(XYZ+ZZ-adj vs Z+ZZ-adj baseline)", fontsize=12)
    ax_sc.set_title("Intrinsic Dimensionality Fraction vs. Observable Set Gain",
                    fontsize=14, fontweight="bold")
    ax_sc.grid(True, alpha=0.25)
    fig_b.tight_layout()
    _save_figure(fig_b, "fig_intrinsic_dim_scatter.png")


def _exact_permutation_p(x: np.ndarray, y: np.ndarray, rho: float) -> float:
    """Two-sided exact permutation p-value for Spearman ρ (enumerates all n! orderings)."""
    count = total = 0
    for perm in permutations(range(len(x))):
        r, _ = scipy.stats.spearmanr(x, y[list(perm)])
        total += 1
        if abs(r) >= abs(rho) - 1e-12:
            count += 1
    return count / total


def fig_n3_vs_er_f1_correlation(
    df: pd.DataFrame,
    complexity_csv: str = "results/figures/complexity_metrics.csv",
) -> None:
    """
    Paper Fig. 10: N3 (local class overlap) vs. each dataset's Spearman
    correlation between effective rank and F1.
    """
    proj = df[(df["kernel_type"] == MAIN_KERNEL) & df["effective_rank"].notna()].copy()

    er_f1_rho: Dict[str, float] = {}
    for ds in sorted(proj["dataset"].unique()):
        sub = proj[proj["dataset"] == ds]
        if len(sub) >= 4:
            er_f1_rho[ds], _ = scipy.stats.spearmanr(sub["effective_rank"], sub["f1"])

    if len(er_f1_rho) < 3:
        print(f"  [skip] only {len(er_f1_rho)} datasets with enough data for ER-F1 rho")
        return

    cdf = pd.read_csv(complexity_csv, index_col="dataset")
    if "N3" not in cdf.columns:
        print("  [skip] N3 missing from complexity_metrics.csv")
        return

    datasets = [ds for ds in sorted(er_f1_rho.keys()) if ds in cdf.index]
    if len(datasets) < 3:
        print(f"  [skip] only {len(datasets)} datasets present in both sources")
        return

    x_vals = np.array([cdf.loc[ds, "N3"] for ds in datasets])
    y_vals = np.array([er_f1_rho[ds] for ds in datasets])
    n = len(datasets)

    rho, p_asymp = scipy.stats.spearmanr(x_vals, y_vals)
    p_exact = _exact_permutation_p(x_vals, y_vals, rho)

    primary = set(PAPER_DATASETS)
    fig, ax = plt.subplots(figsize=(7, 5.5))

    for ds, x, y in zip(datasets, x_vals, y_vals):
        is_primary = ds in primary
        ax.scatter(x, y, color="#1f77b4" if is_primary else "#d62728",
                   marker="o" if is_primary else "^",
                   s=110, edgecolors="black", linewidths=0.7, zorder=4)
        ax.annotate(_ds_label(ds), xy=(x, y), xytext=(6, 4),
                    textcoords="offset points", fontsize=11)

    if n >= 2:
        _plot_fit_line(ax, x_vals, y_vals, lw=1.2, alpha=0.5)

    ax.annotate(
        f"Spearman ρ = {rho:.3f}\n"
        f"exact permutation p = {p_exact:.3f}  (n={n})\n"
        f"(asymptotic p = {p_asymp:.3f})",
        xy=(0.05, 0.06), xycoords="axes fraction", fontsize=11, ha="left", va="bottom",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="lightyellow", edgecolor="gray"),
    )
    ax.axhline(0, color="gray", ls="--", lw=0.8, alpha=0.6)
    ax.legend(handles=_dataset_legend_handles(), fontsize=10, loc="upper right")

    ax.set_xlabel("N3 (1-NN leave-one-out error rate)", fontsize=12)
    ax.set_ylabel("Per-dataset Spearman ρ\n(Effective Rank vs. F1)", fontsize=12)
    ax.set_title("Local Class Separability Predicts the Direction\n"
                 "of the Effective-Rank–F1 Relationship", fontsize=14, fontweight="bold")
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    _save_figure(fig, "fig_n3_vs_er_f1_correlation.png")
    print(f"  N3 vs ER-F1-rho: Spearman rho={rho:.4f}, exact perm p={p_exact:.4f}, "
          f"asymptotic p={p_asymp:.4f}, n={n}")


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    with open(RESULTS_PATH) as f:
        raw_data = json.load(f)

    df = load_data(RESULTS_PATH)
    print(f"Loaded {len(df)} records from {RESULTS_PATH}")

    fig1_observable_f1_curves(df)
    # fig2 (ROC-AUC curves) dropped from the paper to save space — not called.
    fig3_kernel_metrics_vs_obs(df)
    fig4_effective_rank_vs_f1(df)
    fig4b_per_dataset_scatter(df)
    table2_matched_gamma(df)
    fig5_f1_abs_heatmap(df)
    fig6_obs_f1_boxplot(df)
    fig7_quantum_baseline_comparison(df)
    fig9_bandwidth_sweep()
    fig10_optimized_gamma_boxplot()
    fig_matched_gamma_boxplot()
    fig_gamma_conditions_combined(df)
    plot_kta_and_f1_curves(raw_data, FIGURES_DIR / "fig_kta_f1_curves.png")
    fig8_kta_vs_f1_scatter(raw_data)
    print_summary_table(df)
    print_noisy_validation_summary()
    fig_intrinsic_dim_mechanism()
    fig_n3_vs_er_f1_correlation(df)

    print(f"\nAll figures saved to {FIGURES_DIR}/")


if __name__ == "__main__":
    main()
