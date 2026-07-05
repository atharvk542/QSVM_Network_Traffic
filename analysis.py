from __future__ import annotations

import json
from pathlib import Path
from typing import List, Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd
import scipy.stats


RESULTS_PATH = "results/sample_efficiency.json"
FIGURES_DIR = Path("results/figures")

OBS_STYLES = {
    "ZZZ_adj":   {"color": "#1f77b4", "label": "Z+ZZ-adj (baseline)", "ls": "-",  "marker": "o"},
    "XYZ":       {"color": "#ff7f0e", "label": "X+Y+Z",               "ls": "--", "marker": "s"},
    "XYZ_ZZadj": {"color": "#2ca02c", "label": "X+Y+Z+ZZ-adj",        "ls": "-.", "marker": "^"},
    "XYZ_ZZall": {"color": "#d62728", "label": "X+Y+Z+ZZ-all",        "ls": ":",  "marker": "D"},
}

CLASSICAL_STYLES = {
    "rbf_svm":      {"color": "#9467bd", "label": "RBF-SVM",      "ls": "--", "marker": "o"},
    "linear_svm":   {"color": "#8c564b", "label": "Linear-SVM",   "ls": "--", "marker": "s"},
    "random_forest": {"color": "#e377c2", "label": "Random Forest","ls": "-.", "marker": "D"},
}

PAPER_DATASETS = ["satellite", "nsl-kdd", "mammography", "unsw"]
OBS_ORDER = ["ZZZ_adj", "XYZ", "XYZ_ZZadj", "XYZ_ZZall"]

_DS_LABEL = {
    "satellite":   "SATELLITE",
    "pendigits":   "PENDIGITS",
    "cardio":      "CARDIO",
    "mammography": "MAMMOGRAPHY",
    "unsw":        "UNSW",
    "nsl-kdd":     "NSL-KDD",
}


def load_data(path: str) -> pd.DataFrame:
    with open(path) as f:
        raw = json.load(f)
    rows = []
    for r in raw:
        rows.append({
            "dataset":            r["dataset"],
            "kernel_type":        r.get("kernel_type", "fidelity"),
            "observable_set":     r.get("observable_set", "none"),
            "grouping_strategy":  r.get("grouping_strategy", "conditional_mi"),
            "random_state":       r["random_state"],
            "n_train":            r.get("n_train_samples"),
            "f1":                 r["test_f1"],
            "auc":                r["test_roc_auc"],
            "effective_rank":     r.get("effective_rank"),
            "concentration":      r.get("concentration"),
            "spectral_decay":     r.get("spectral_decay"),
            "train_time_s":       r["train_time_s"],
        })
    return pd.DataFrame(rows)


def _mean_std(df, group_cols, val_col):
    g = df.groupby(group_cols)[val_col]
    return g.mean(), g.std().fillna(0)


def fig1_observable_f1_curves(df: pd.DataFrame) -> None:
    """
    Figure 1: One subplot per paper dataset.
    X = n_train (log), Y = mean F1.
    Lines = observable sets (quantum projected) + RBF-SVM as classical reference.
    Bands = ±1 std across 3 seeds.
    """
    proj = df[df["kernel_type"] == "projected_nokta"]

    n_ds = len(PAPER_DATASETS)
    fig, axes = plt.subplots(1, n_ds, figsize=(3.8 * n_ds, 4.5), sharey=False)
    if n_ds == 1:
        axes = [axes]

    for ax, ds in zip(axes, PAPER_DATASETS):
        ds_proj = proj[proj["dataset"] == ds]

        for obs in OBS_ORDER:
            sub = ds_proj[ds_proj["observable_set"] == obs]
            if sub.empty:
                continue
            means, stds = _mean_std(sub, "n_train", "f1")
            xs = means.index.values
            style = OBS_STYLES[obs]
            ax.plot(xs, means.values, color=style["color"], ls=style["ls"],
                    marker=style["marker"], ms=5, label=style["label"])
            ax.fill_between(xs, means - stds, means + stds,
                            color=style["color"], alpha=0.12)

        ax.set_xscale("log")
        ax.set_title(_DS_LABEL.get(ds, ds.upper()), fontsize=11, fontweight="bold")
        ax.set_xlabel("Training samples", fontsize=9)
        ax.set_ylabel("Test F1" if ax == axes[0] else "", fontsize=9)
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=7)

    fig.suptitle("F1 vs. Training Size by Observable Set", fontsize=13, y=1.01)
    fig.tight_layout()
    path = FIGURES_DIR / "fig1_observable_f1_curves.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {path}")


def fig2_observable_auc_curves(df: pd.DataFrame) -> None:
    """
    Figure 2: Same layout as Figure 1 but Y = ROC-AUC.
    """
    proj = df[df["kernel_type"] == "projected_nokta"]

    n_ds = len(PAPER_DATASETS)
    fig, axes = plt.subplots(1, n_ds, figsize=(3.8 * n_ds, 4.5), sharey=False)
    if n_ds == 1:
        axes = [axes]

    for ax, ds in zip(axes, PAPER_DATASETS):
        ds_proj = proj[proj["dataset"] == ds]

        for obs in OBS_ORDER:
            sub = ds_proj[ds_proj["observable_set"] == obs]
            if sub.empty:
                continue
            means, stds = _mean_std(sub, "n_train", "auc")
            xs = means.index.values
            style = OBS_STYLES[obs]
            ax.plot(xs, means.values, color=style["color"], ls=style["ls"],
                    marker=style["marker"], ms=5, label=style["label"])
            ax.fill_between(xs, means - stds, means + stds,
                            color=style["color"], alpha=0.12)

        ax.set_xscale("log")
        ax.set_title(_DS_LABEL.get(ds, ds.upper()), fontsize=11, fontweight="bold")
        ax.set_xlabel("Training samples", fontsize=9)
        ax.set_ylabel("ROC-AUC" if ax == axes[0] else "", fontsize=9)
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=7)

    fig.suptitle("ROC-AUC vs. Training Size by Observable Set", fontsize=13, y=1.01)
    fig.tight_layout()
    path = FIGURES_DIR / "fig2_observable_auc_curves.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {path}")


def fig3_kernel_metrics_vs_obs(df: pd.DataFrame) -> None:
    """
    Figure 3: Effective rank and concentration by observable set.
    3 rows (effective_rank, concentration, spectral_decay) x n_datasets columns.
    Each cell: mean ± std across all n_train and seeds.
    Bar chart, one bar per observable set.
    """
    proj = df[(df["kernel_type"] == "projected_nokta") &
              df["effective_rank"].notna()]

    datasets_with_metrics = [
        ds for ds in PAPER_DATASETS
        if not proj[proj["dataset"] == ds].empty
    ]

    metrics = [
        ("effective_rank", "Effective Rank", False),
        ("concentration",  "Off-diag Kernel Variance", True),
        ("spectral_decay", "Spectral Decay (λ₅/λ₁)", True),
    ]

    n_ds = len(datasets_with_metrics)
    fig, axes = plt.subplots(len(metrics), n_ds,
                             figsize=(3.5 * n_ds, 4.0 * len(metrics)),
                             squeeze=False)

    colors = [OBS_STYLES[o]["color"] for o in OBS_ORDER]

    for row, (metric, ylabel, lower_is_better) in enumerate(metrics):
        for col, ds in enumerate(datasets_with_metrics):
            ax = axes[row][col]
            ds_data = proj[proj["dataset"] == ds]

            means, stds = [], []
            labels = []
            for obs in OBS_ORDER:
                sub = ds_data[ds_data["observable_set"] == obs][metric].dropna()
                if sub.empty:
                    continue
                means.append(sub.mean())
                stds.append(sub.std())
                labels.append(OBS_STYLES[obs]["label"])

            x = np.arange(len(means))
            bars = ax.bar(x, means, yerr=stds, capsize=4,
                          color=colors[:len(means)], alpha=0.8,
                          error_kw={"elinewidth": 1.5})

            ax.set_xticks(x)
            ax.set_xticklabels(labels, rotation=25, ha="right", fontsize=7)
            ax.set_ylabel(ylabel if col == 0 else "", fontsize=9)
            if row == 0:
                ax.set_title(_DS_LABEL.get(ds, ds.upper()), fontsize=10, fontweight="bold")
            ax.grid(axis="y", alpha=0.25)

    fig.suptitle("Kernel Metrics by Observable Set (mean across n and seeds)",
                 fontsize=12, y=1.01)
    fig.tight_layout()
    path = FIGURES_DIR / "fig3_kernel_metrics_by_obs.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {path}")


def fig4_effective_rank_vs_f1(df: pd.DataFrame) -> None:
    """
    Figure 4: Within-condition demeaned scatter of effective_rank vs F1.
    Controls for dataset and training size by subtracting group means.
    """
    proj = df[(df["kernel_type"] == "projected_nokta") &
              df["effective_rank"].notna() &
              df["dataset"].isin(PAPER_DATASETS)].copy()

    grp_means = proj.groupby(["dataset", "n_train"])[["effective_rank", "f1"]].transform("mean")
    proj["er_resid"] = proj["effective_rank"] - grp_means["effective_rank"]
    proj["f1_resid"]  = proj["f1"]  - grp_means["f1"]

    rho, p = scipy.stats.spearmanr(proj["er_resid"], proj["f1_resid"])

    fig, ax = plt.subplots(figsize=(7, 5))

    for obs in OBS_ORDER:
        sub = proj[proj["observable_set"] == obs]
        if sub.empty:
            continue
        style = OBS_STYLES[obs]
        ax.scatter(sub["er_resid"], sub["f1_resid"],
                   color=style["color"], marker=style["marker"],
                   s=40, alpha=0.65, label=style["label"])

    x = proj["er_resid"].values
    y = proj["f1_resid"].values
    if len(x) >= 3:
        m, b = np.polyfit(x, y, 1)
        xline = np.linspace(x.min(), x.max(), 200)
        ax.plot(xline, m * xline + b, "k--", lw=1.2, alpha=0.5, label="OLS fit")

    ax.annotate(f"Spearman ρ = {rho:.3f}  (p = {p:.3e})",
                xy=(0.04, 0.94), xycoords="axes fraction", fontsize=10,
                bbox=dict(boxstyle="round,pad=0.3",
                          facecolor="lightyellow", edgecolor="gray"))

    ax.axhline(0, color="gray", ls="--", lw=0.8, alpha=0.6)
    ax.axvline(0, color="gray", ls="--", lw=0.8, alpha=0.6)

    ax.set_xlabel("Effective Rank (within-condition residual)", fontsize=11)
    ax.set_ylabel("F1 (within-condition residual)", fontsize=11)
    ax.set_title("Effective Rank vs. F1 (controlling for dataset and training size)", fontsize=12)
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    path = FIGURES_DIR / "fig4_effective_rank_vs_f1.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {path}")


def fig4b_per_dataset_scatter(df: pd.DataFrame) -> None:
    """
    Figure 4b: Per-dataset scatter of effective_rank vs F1, 6 panels in a 2×3 grid.
    """
    proj = df[(df["kernel_type"] == "projected_nokta") &
              df["effective_rank"].notna()].copy()

    datasets = sorted(proj["dataset"].unique())
    n_cols = 3
    n_rows = (len(datasets) + n_cols - 1) // n_cols

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4.5 * n_cols, 4.5 * n_rows),
                             squeeze=False)

    handles, labels = [], []
    seen_labels = set()

    for idx, ds in enumerate(datasets):
        row, col = divmod(idx, n_cols)
        ax = axes[row][col]
        sub_ds = proj[proj["dataset"] == ds]

        for obs in OBS_ORDER:
            sub = sub_ds[sub_ds["observable_set"] == obs]
            if sub.empty:
                continue
            style = OBS_STYLES[obs]
            sc = ax.scatter(sub["effective_rank"], sub["f1"],
                            color=style["color"], marker=style["marker"],
                            s=30, alpha=0.65, label=style["label"])
            if style["label"] not in seen_labels:
                handles.append(sc)
                labels.append(style["label"])
                seen_labels.add(style["label"])

        if len(sub_ds) >= 4:
            rho, p = scipy.stats.spearmanr(sub_ds["effective_rank"], sub_ds["f1"])
            # Color-code by correlation direction so a sign flip across panels
            # (vs. the pooled, within-condition result in Figure 4) is visible
            # to a reviewer skimming the page rather than reading every number.
            if abs(rho) < 0.1:
                rho_color = "#666666"  # near-zero -> gray
            elif rho > 0:
                rho_color = "#1a7a1a"  # positive -> green
            else:
                rho_color = "#b32424"  # negative -> red
            ax.annotate(f"ρ={rho:.3f} p={p:.2e}",
                        xy=(0.04, 0.94), xycoords="axes fraction", fontsize=8,
                        color=rho_color, fontweight="bold",
                        bbox=dict(boxstyle="round,pad=0.3",
                                  facecolor="lightyellow", edgecolor="gray"))
            if p < 0.05:
                x_vals = sub_ds["effective_rank"].values
                y_vals = sub_ds["f1"].values
                m, b = np.polyfit(x_vals, y_vals, 1)
                xline = np.linspace(x_vals.min(), x_vals.max(), 200)
                ax.plot(xline, m * xline + b, "k--", lw=1.0, alpha=0.5)

        ax.set_title(_DS_LABEL.get(ds, ds.upper()), fontsize=10, fontweight="bold")
        ax.set_xlabel("Effective Rank", fontsize=9)
        ax.set_ylabel("Test F1" if col == 0 else "", fontsize=9)
        ax.grid(True, alpha=0.25)

    # Hide unused panels
    for idx in range(len(datasets), n_rows * n_cols):
        row, col = divmod(idx, n_cols)
        axes[row][col].set_visible(False)

    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=8,
               bbox_to_anchor=(0.5, 0.0))
    fig.suptitle(
        "Effective Rank vs. F1 per Dataset\n"
        "(CARDIO and PENDIGITS included for moderator analysis only — not primary evaluation sets)",
        fontsize=12, y=1.01
    )
    fig.tight_layout(rect=[0, 0.06, 1, 1])
    path = FIGURES_DIR / "fig4b_per_dataset_scatter.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {path}")


def fig5_f1_abs_heatmap(df: pd.DataFrame) -> None:
    """
    Replaces fig5. Shows mean absolute F1 (not delta vs classical)
    per observable set and dataset. Within-quantum comparison only.
    """
    proj = df[df["kernel_type"] == "projected_nokta"]

    matrix = []
    row_labels = []
    for ds in PAPER_DATASETS:
        row = []
        for obs in OBS_ORDER:
            sub = proj[(proj["dataset"] == ds) & (proj["observable_set"] == obs)]
            row.append(float(sub["f1"].mean()) if not sub.empty else np.nan)
        matrix.append(row)
        row_labels.append(_DS_LABEL.get(ds, ds.upper()))

    mat = np.array(matrix)
    col_labels = [OBS_STYLES[o]["label"] for o in OBS_ORDER]

    fig, ax = plt.subplots(figsize=(9, 4.2))
    vmin = np.nanmin(mat) - 0.01
    vmax = np.nanmax(mat) + 0.01
    im = ax.imshow(mat, cmap="YlGn", vmin=vmin, vmax=vmax, aspect="auto")

    ax.set_xticks(range(len(col_labels)))
    ax.set_xticklabels(col_labels, rotation=20, ha="right", fontsize=9)
    ax.set_yticks(range(len(row_labels)))
    ax.set_yticklabels(row_labels, fontsize=10)

    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            val = mat[i, j]
            if not np.isnan(val):
                ax.text(j, i, f"{val:.3f}", ha="center", va="center",
                        fontsize=9, color="black")

    plt.colorbar(im, ax=ax, label="Mean F1", shrink=0.8)
    ax.set_title("Mean F1 by Observable Set and Dataset (within-quantum)", fontsize=12)
    fig.tight_layout()
    path = FIGURES_DIR / "fig5_f1_abs_heatmap.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {path}")


def fig6_obs_f1_boxplot(df: pd.DataFrame) -> None:
    """
    Figure 6: Box plot of F1 distribution across all n_train and seeds,
    one box per observable set, pooled across paper datasets.
    Allows direct statistical comparison of observable set distributions.
    """
    proj = df[(df["kernel_type"] == "projected_nokta") &
              df["dataset"].isin(PAPER_DATASETS)]

    groups = []
    labels = []
    for obs in OBS_ORDER:
        vals = proj[proj["observable_set"] == obs]["f1"].dropna().values
        groups.append(vals)
        labels.append(OBS_STYLES[obs]["label"])

    colors = [OBS_STYLES[o]["color"] for o in OBS_ORDER]

    fig, ax = plt.subplots(figsize=(9, 5))
    bp = ax.boxplot(groups, patch_artist=True, medianprops={"color": "black", "lw": 2})
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.75)

    ax.set_xticklabels(labels, rotation=18, ha="right", fontsize=9)
    ax.set_ylabel("Test F1", fontsize=11)
    ax.set_title("F1 Distribution by Observable Set (all datasets, n, seeds pooled)",
                 fontsize=12)
    ax.grid(axis="y", alpha=0.25)

    # Pairwise Wilcoxon vs ZZZ_adj
    base = groups[0]
    y_max = ax.get_ylim()[1]
    for j, (grp, lbl) in enumerate(zip(groups[1:], labels[1:]), start=1):
        if len(grp) < 2 or len(base) < 2:
            continue
        n_min = min(len(base), len(grp))
        try:
            _, p = scipy.stats.wilcoxon(base[:n_min], grp[:n_min])
            sig = "***" if p < 0.001 else ("**" if p < 0.01 else ("*" if p < 0.05 else "ns"))
            ax.text(j + 1, y_max * 0.98, sig, ha="center", va="top", fontsize=9)
        except Exception:
            pass

    fig.tight_layout()
    path = FIGURES_DIR / "fig6_f1_boxplot_by_obs.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Saved: {path}")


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


def fig7_quantum_baseline_comparison(df: pd.DataFrame) -> None:
    """
    Best projected observable set (XYZ_ZZadj, CMI grouping) vs three
    quantum baselines: fidelity kernel, IQP kernel, random-grouped projected.

    All four lines are quantum — no classical comparison.
    """
    n_ds = len(PAPER_DATASETS)
    fig, axes = plt.subplots(1, n_ds, figsize=(3.8 * n_ds, 4.5), sharey=False)
    if n_ds == 1:
        axes = [axes]

    for ax, ds in zip(axes, PAPER_DATASETS):
        # Best observable set: CMI-grouped XYZ_ZZadj
        best = df[
            (df["kernel_type"] == "projected_nokta") &
            (df["observable_set"] == "XYZ_ZZadj") &
            (df["dataset"] == ds)
        ]
        if not best.empty:
            means, stds = _mean_std(best, "n_train", "f1")
            xs = means.index.values
            style = OBS_STYLES["XYZ_ZZadj"]
            ax.plot(xs, means.values, color=style["color"], ls=style["ls"],
                    marker=style["marker"], ms=5, lw=2,
                    label="Projected XYZ+ZZ-adj (CMI)")
            ax.fill_between(xs, means - stds, means + stds,
                            color=style["color"], alpha=0.15)

        # Fidelity kernel baseline
        fid = df[(df["kernel_type"] == "fidelity") & (df["dataset"] == ds)]
        if not fid.empty:
            means_f, stds_f = _mean_std(fid, "n_train", "f1")
            style = QUANTUM_BASELINE_STYLES["fidelity"]
            ax.plot(means_f.index.values, means_f.values,
                    color=style["color"], ls=style["ls"],
                    marker=style["marker"], ms=4, label=style["label"])
            ax.fill_between(means_f.index.values,
                            means_f - stds_f, means_f + stds_f,
                            color=style["color"], alpha=0.10)

        # IQP kernel baseline
        iqp = df[(df["kernel_type"] == "iqp") & (df["dataset"] == ds)]
        if not iqp.empty:
            means_i, stds_i = _mean_std(iqp, "n_train", "f1")
            style = QUANTUM_BASELINE_STYLES["iqp"]
            ax.plot(means_i.index.values, means_i.values,
                    color=style["color"], ls=style["ls"],
                    marker=style["marker"], ms=4, label=style["label"])

        # Random-grouped projected baseline
        rand = df[
            (df["kernel_type"] == "projected_nokta") &
            (df.get("grouping_strategy", "") == "random") &
            (df["observable_set"] == "XYZ_ZZadj") &
            (df["dataset"] == ds)
        ] if "grouping_strategy" in df.columns else pd.DataFrame()
        if not rand.empty:
            means_r, stds_r = _mean_std(rand, "n_train", "f1")
            style = QUANTUM_BASELINE_STYLES["projected_nokta_random"]
            ax.plot(means_r.index.values, means_r.values,
                    color=style["color"], ls=style["ls"],
                    marker=style["marker"], ms=4, label=style["label"])

        ax.set_xscale("log")
        ax.set_title(_DS_LABEL.get(ds, ds.upper()), fontsize=11, fontweight="bold")
        ax.set_xlabel("Training samples", fontsize=9)
        ax.set_ylabel("Test F1" if ax == axes[0] else "", fontsize=9)
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=7)

    fig.suptitle(
        "Best Observable Set vs Quantum Baselines",
        fontsize=13, y=1.01
    )
    fig.tight_layout()
    path = FIGURES_DIR / "fig7_quantum_baseline_comparison.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {path}")


_KTA_OBS_SETS  = {"ZZZ_adj", "XYZ", "XYZ_ZZadj", "XYZ_ZZall"}


def _mean_group_kta(record: dict) -> float:
    diags = record["kta_diagnostics"]
    return sum(d["kta_initial"] for d in diags) / len(diags)


def plot_kta_and_f1_curves(data: List[Dict], save_path) -> None:
    """
    Two-row figure: KTA vs training size (top) and F1 vs training size (bottom).
    Five columns: satellite, nsl-kdd, cardio, mammography, unsw.
    Shared legend below. Colors match Fig 1 for cross-referencing.
    """
    records = [
        r for r in data
        if r["kernel_type"] == "projected_nokta"
        and r.get("observable_set") in _KTA_OBS_SETS
        and r["dataset"] in PAPER_DATASETS
    ]

    rows = []
    for r in records:
        rows.append({
            "dataset":        r["dataset"],
            "observable_set": r["observable_set"],
            "n_train":        r["n_train_samples"],
            "random_state":   r["random_state"],
            "f1":             r["test_f1"],
            "kta":            _mean_group_kta(r),
        })
    df = pd.DataFrame(rows)

    n_ds = len(PAPER_DATASETS)
    fig, axes = plt.subplots(2, n_ds, figsize=(3.8 * n_ds, 8.5), sharey=False)

    for col, ds in enumerate(PAPER_DATASETS):
        ax_kta = axes[0][col]
        ax_f1  = axes[1][col]
        ds_df  = df[df["dataset"] == ds]

        for obs in OBS_ORDER:
            sub = ds_df[ds_df["observable_set"] == obs]
            if sub.empty:
                continue
            style = OBS_STYLES[obs]

            means_k, stds_k = _mean_std(sub, "n_train", "kta")
            xs = means_k.index.values
            ax_kta.plot(xs, means_k.values, color=style["color"], ls=style["ls"],
                        marker=style["marker"], ms=5, label=style["label"])
            ax_kta.fill_between(xs, means_k - stds_k, means_k + stds_k,
                                color=style["color"], alpha=0.12)

            means_f, stds_f = _mean_std(sub, "n_train", "f1")
            xs_f = means_f.index.values
            ax_f1.plot(xs_f, means_f.values, color=style["color"], ls=style["ls"],
                       marker=style["marker"], ms=5, label=style["label"])
            ax_f1.fill_between(xs_f, means_f - stds_f, means_f + stds_f,
                               color=style["color"], alpha=0.12)

        title = _DS_LABEL.get(ds, ds.upper())
        for ax in (ax_kta, ax_f1):
            ax.set_xscale("log")
            ax.set_title(title, fontsize=11, fontweight="bold")
            ax.set_xlabel("Training samples", fontsize=9)
            ax.grid(True, alpha=0.25)
            ax.xaxis.set_major_formatter(
                matplotlib.ticker.FuncFormatter(lambda x, _: f"{int(x):,}")
            )

        ax_kta.set_ylim(bottom=0)
        ax_kta.set_xlim(left=150)
        ax_kta.set_ylabel("Mean group KTA" if col == 0 else "", fontsize=9)
        ax_f1.set_ylabel("Test F1" if col == 0 else "", fontsize=9)

    handles = [
        plt.Line2D([0], [0], color=OBS_STYLES[obs]["color"],
                   ls=OBS_STYLES[obs]["ls"], marker=OBS_STYLES[obs]["marker"],
                   ms=6, label=OBS_STYLES[obs]["label"])
        for obs in OBS_ORDER
    ]
    fig.legend(handles=handles, loc="lower center", ncol=4, fontsize=9,
               bbox_to_anchor=(0.5, 0.0))
    fig.suptitle("KTA and F1 vs. Training Size by Observable Set", fontsize=13, y=1.01)
    fig.tight_layout(rect=[0, 0.05, 1, 1])
    path = Path(save_path)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {path}")


def fig8_kta_vs_f1_scatter(data: List[Dict]) -> None:
    """
    Figure 8: KTA vs F1 scatter, one subplot per paper dataset.
    Each point is one (seed, n_train, observable_set) combination.
    Colors/markers match observable-set styles. Spearman ρ annotated per panel.
    """
    records = [
        r for r in data
        if r["kernel_type"] == "projected_nokta"
        and r.get("observable_set") in _KTA_OBS_SETS
        and r["dataset"] in PAPER_DATASETS
        and r.get("kta_diagnostics")
    ]

    rows = []
    for r in records:
        rows.append({
            "dataset":        r["dataset"],
            "observable_set": r["observable_set"],
            "n_train":        r["n_train_samples"],
            "f1":             r["test_f1"],
            "kta":            _mean_group_kta(r),
        })
    df = pd.DataFrame(rows)

    n_ds = len(PAPER_DATASETS)
    fig, axes = plt.subplots(1, n_ds, figsize=(3.8 * n_ds, 4.5), sharey=False)
    if n_ds == 1:
        axes = [axes]

    handles, labels_seen = [], set()

    for ax, ds in zip(axes, PAPER_DATASETS):
        ds_df = df[df["dataset"] == ds]

        for obs in OBS_ORDER:
            sub = ds_df[ds_df["observable_set"] == obs]
            if sub.empty:
                continue
            style = OBS_STYLES[obs]
            sc = ax.scatter(sub["kta"], sub["f1"],
                            color=style["color"], marker=style["marker"],
                            s=35, alpha=0.65, label=style["label"])
            if style["label"] not in labels_seen:
                handles.append(sc)
                labels_seen.add(style["label"])

        if len(ds_df) >= 4:
            rho, p = scipy.stats.spearmanr(ds_df["kta"], ds_df["f1"])
            sig = "***" if p < 0.001 else ("**" if p < 0.01 else ("*" if p < 0.05 else "ns"))
            ax.annotate(f"ρ={rho:.3f} {sig}",
                        xy=(0.05, 0.94), xycoords="axes fraction", fontsize=9,
                        bbox=dict(boxstyle="round,pad=0.3",
                                  facecolor="lightyellow", edgecolor="gray"))
            if p < 0.05:
                x_vals = ds_df["kta"].values
                y_vals = ds_df["f1"].values
                m, b = np.polyfit(x_vals, y_vals, 1)
                xline = np.linspace(x_vals.min(), x_vals.max(), 200)
                ax.plot(xline, m * xline + b, "k--", lw=1.0, alpha=0.5)

        ax.set_title(_DS_LABEL.get(ds, ds.upper()), fontsize=11, fontweight="bold")
        ax.set_xlabel("Mean Group KTA", fontsize=9)
        ax.set_ylabel("Test F1" if ax == axes[0] else "", fontsize=9)
        ax.grid(True, alpha=0.25)

    label_list = [OBS_STYLES[o]["label"] for o in OBS_ORDER if OBS_STYLES[o]["label"] in labels_seen]
    handle_list = [
        plt.Line2D([0], [0], color=OBS_STYLES[o]["color"],
                   ls="none", marker=OBS_STYLES[o]["marker"], ms=7)
        for o in OBS_ORDER if OBS_STYLES[o]["label"] in labels_seen
    ]
    fig.legend(handle_list, label_list, loc="lower center", ncol=4, fontsize=8,
               bbox_to_anchor=(0.5, 0.0))
    fig.suptitle("KTA vs. F1 by Observable Set and Dataset", fontsize=13, y=1.01)
    fig.tight_layout(rect=[0, 0.06, 1, 1])
    path = FIGURES_DIR / "fig8_kta_vs_f1_scatter.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {path}")


def print_summary_table(df: pd.DataFrame) -> None:
    proj = df[df["kernel_type"] == "projected_nokta"]
    rbf  = df[df["kernel_type"] == "rbf_svm"]

    print("\n" + "=" * 80)
    print(f"{'Mean F1 by Observable Set and Dataset (across all n and seeds)':^80}")
    print("=" * 80)
    header = f"{'Dataset':<14}" + "".join(f"{o:<14}" for o in OBS_ORDER) + f"{'RBF-SVM':<12}"
    print(header)
    print("-" * 80)

    for ds in PAPER_DATASETS:
        row = f"{_DS_LABEL.get(ds, ds.upper()):<14}"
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
        row = f"{_DS_LABEL.get(ds, ds.upper()):<14}"
        for obs in OBS_ORDER:
            vals = proj_er[(proj_er["dataset"] == ds) &
                           (proj_er["observable_set"] == obs)]["effective_rank"]
            row += f"{vals.mean():.2f}±{vals.std():.2f}     " if not vals.empty else f"{'---':<14}"
        print(row)
    print("=" * 80)

    print("\n" + "=" * 80)
    print("Within-dataset Spearman ρ (effective_rank vs F1, controlling for n_train)")
    print("=" * 80)
    proj_er = df[(df["kernel_type"] == "projected_nokta") & df["effective_rank"].notna()]
    for ds in PAPER_DATASETS:
        sub = proj_er[proj_er["dataset"] == ds].copy()
        if len(sub) < 4:
            print(f"  {_DS_LABEL.get(ds, ds):<14} insufficient data")
            continue
        grp_means = sub.groupby("n_train")[["effective_rank", "f1"]].transform("mean")
        sub["er_r"] = sub["effective_rank"] - grp_means["effective_rank"]
        sub["f1_r"] = sub["f1"] - grp_means["f1"]
        rho, p = scipy.stats.spearmanr(sub["er_r"], sub["f1_r"])
        sig = "***" if p < 0.001 else ("**" if p < 0.01 else ("*" if p < 0.05 else "ns"))
        print(f"  {_DS_LABEL.get(ds, ds):<14} ρ={rho:+.3f}  p={p:.3e}  {sig}")
    print("=" * 80)


def fig_intrinsic_dim_mechanism(
    complexity_csv: str = "results/figures/complexity_metrics.csv",
    complexity_json: str = "results/figures/complexity_metrics.json",
) -> None:
    """
    Saves two separate figures:
    - fig_intrinsic_dim_pca_curves.png — Panel A (PCA cumulative variance), supplementary.
    - fig_intrinsic_dim_scatter.png    — Panel B (intrinsic_dim_frac vs mean_delta_F1), main paper.
    """
    from scipy.stats import spearmanr
    from matplotlib.colors import Normalize
    from matplotlib.lines import Line2D

    df = pd.read_csv(complexity_csv, index_col="dataset")
    with open(complexity_json) as f:
        cjson = json.load(f)

    delta_vals = df["mean_delta_F1"].values
    norm = Normalize(vmin=delta_vals.min(), vmax=delta_vals.max())
    cmap = plt.cm.YlOrRd

    # Panel A — PCA cumulative variance curves (supplementary)
    fig_a, ax_pca = plt.subplots(figsize=(7, 5))
    for ds in df.index:
        if ds not in cjson or "pca_explained_variance_ratio" not in cjson[ds]:
            continue
        cumvar = np.cumsum(cjson[ds]["pca_explained_variance_ratio"])
        color = cmap(norm(df.loc[ds, "mean_delta_F1"]))
        xs = np.arange(1, len(cumvar) + 1)
        ax_pca.plot(xs, cumvar, color=color, lw=2, label=_DS_LABEL.get(ds, ds.upper()))
        idx = np.searchsorted(cumvar, 0.95)
        if idx < len(cumvar):
            ax_pca.scatter([idx + 1], [cumvar[idx]], color=color, s=60, zorder=5)

    ax_pca.axhline(0.95, color="gray", ls="--", lw=1.0, alpha=0.7, label="95% threshold")
    ax_pca.set_xlabel("Number of PCA Components", fontsize=11)
    ax_pca.set_ylabel("Cumulative Explained Variance", fontsize=11)
    ax_pca.set_title("Feature Variance Structure by Dataset", fontsize=12, fontweight="bold")
    ax_pca.set_ylim(0, 1.02)
    ax_pca.grid(True, alpha=0.25)
    ax_pca.legend(fontsize=8, loc="lower right")
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    fig_a.colorbar(sm, ax=ax_pca, shrink=0.7, pad=0.02,
                   label="Mean ΔF1 (XYZ gain over baseline)")
    fig_a.tight_layout()
    path_a = FIGURES_DIR / "fig_intrinsic_dim_pca_curves.png"
    fig_a.savefig(path_a, dpi=150, bbox_inches="tight")
    plt.close(fig_a)
    print(f"Saved: {path_a}")

    # Panel B — scatter of intrinsic_dim_frac vs mean_delta_F1 (main paper)
    fig_b, ax_sc = plt.subplots(figsize=(6, 5))
    primary = set(PAPER_DATASETS)
    for ds in df.index:
        x = df.loc[ds, "intrinsic_dim_frac"]
        y = df.loc[ds, "mean_delta_F1"]
        ax_sc.scatter(x, y, color=cmap(norm(y)), s=90,
                      marker="o" if ds in primary else "^",
                      edgecolors="black", linewidths=0.7, zorder=4)
        ax_sc.annotate(_DS_LABEL.get(ds, ds.upper()), xy=(x, y),
                       xytext=(5, 4), textcoords="offset points", fontsize=8.5)

    x_vals = df["intrinsic_dim_frac"].values
    y_vals = df["mean_delta_F1"].values
    m, b = np.polyfit(x_vals, y_vals, 1)
    xline = np.linspace(x_vals.min() - 0.02, x_vals.max() + 0.02, 200)
    ax_sc.plot(xline, m * xline + b, "k--", lw=1.2, alpha=0.5)
    rho, p = spearmanr(x_vals, y_vals)
    ax_sc.annotate(f"Spearman ρ = {rho:.3f}  (p = {p:.3f}, n={len(df)})",
                   xy=(0.05, 0.93), xycoords="axes fraction", fontsize=9,
                   bbox=dict(boxstyle="round,pad=0.3",
                             facecolor="lightyellow", edgecolor="gray"))
    ax_sc.legend(handles=[
        Line2D([0], [0], marker="o", color="gray", ls="none", ms=7, label="Primary datasets"),
        Line2D([0], [0], marker="^", color="gray", ls="none", ms=7, label="Secondary datasets"),
    ], fontsize=8, loc="lower right")
    ax_sc.set_xlabel("Intrinsic Dimensionality Fraction\n"
                     "(PCA components for 95% var / total features)", fontsize=10)
    ax_sc.set_ylabel("Mean ΔF1\n(XYZ+ZZ-adj vs Z+ZZ-adj baseline)", fontsize=10)
    ax_sc.set_title("Intrinsic Dimensionality Fraction vs. Observable Set Gain",
                    fontsize=12, fontweight="bold")
    ax_sc.grid(True, alpha=0.25)
    fig_b.tight_layout()
    path_b = FIGURES_DIR / "fig_intrinsic_dim_scatter.png"
    fig_b.savefig(path_b, dpi=150, bbox_inches="tight")
    plt.close(fig_b)
    print(f"Saved: {path_b}")


def fig_n3_vs_er_f1_correlation(
    df: pd.DataFrame,
    complexity_csv: str = "results/figures/complexity_metrics.csv",
) -> None:
    """
    Scatter plot: N3 (x-axis, local class separability) vs. the per-dataset
    Spearman correlation between effective_rank and F1 (y-axis).

    This is a second-order correlation: for each dataset we first compute one
    Spearman rho across that dataset's (effective_rank, f1) pairs (exactly the
    six panel-level rho values reported in fig4b_per_dataset_scatter), then we
    correlate those six rho values against each dataset's N3.

    This is NOT the same quantity as a (now-removed) earlier version of this
    figure, which incorrectly plotted N3 against mean_delta_F1 (the observable
    expansion gain). That is a different, weaker, non-significant relationship
    (rho=-0.6, p=0.208) and must not be conflated with this one.

    N3 values come from complexity_metrics.csv. The six per-dataset rho values
    are computed here directly from df (projected_nokta rows with a non-null
    effective_rank), matching fig4b_per_dataset_scatter's computation exactly
    so the two figures are guaranteed consistent with each other.

    Both the asymptotic Spearman p-value and an exact permutation p-value are
    reported. At n=6 the asymptotic p-value is unreliable (too few points for
    the normal approximation), so the exact permutation test — computed over
    all 6! = 720 orderings — is the statistic that should be cited in the
    paper as the primary result.
    """
    from scipy.stats import spearmanr
    from itertools import permutations

    # Step 1: per-dataset effective_rank vs F1 Spearman rho (same filter as fig4b)
    proj = df[(df["kernel_type"] == "projected_nokta") &
              df["effective_rank"].notna()].copy()

    er_f1_rho: Dict[str, float] = {}
    for ds in sorted(proj["dataset"].unique()):
        sub = proj[proj["dataset"] == ds]
        if len(sub) < 4:
            continue
        rho, _ = scipy.stats.spearmanr(sub["effective_rank"], sub["f1"])
        er_f1_rho[ds] = rho

    if len(er_f1_rho) < 3:
        print(f"  [skip] only {len(er_f1_rho)} datasets with enough data for ER-F1 rho")
        return

    # Step 2: N3 per dataset from complexity_metrics.csv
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

    rho, p_asymp = spearmanr(x_vals, y_vals)

    # Exact permutation test — required at n=6 since the asymptotic p-value
    # is not trustworthy with this few points.
    count = 0
    total = 0
    for perm in permutations(range(n)):
        r, _ = spearmanr(x_vals, y_vals[list(perm)])
        total += 1
        if abs(r) >= abs(rho) - 1e-12:
            count += 1
    p_exact = count / total

    primary = set(PAPER_DATASETS)

    fig, ax = plt.subplots(figsize=(7, 5.5))

    for ds, x, y in zip(datasets, x_vals, y_vals):
        is_primary = ds in primary
        ax.scatter(
            x, y,
            color="#1f77b4" if is_primary else "#d62728",
            marker="o" if is_primary else "^",
            s=110, edgecolors="black", linewidths=0.7, zorder=4,
        )
        ax.annotate(
            _DS_LABEL.get(ds, ds.upper()), xy=(x, y),
            xytext=(6, 4), textcoords="offset points", fontsize=8.5,
        )

    if n >= 2:
        m, b = np.polyfit(x_vals, y_vals, 1)
        xline = np.linspace(x_vals.min(), x_vals.max(), 200)
        ax.plot(xline, m * xline + b, "k--", lw=1.2, alpha=0.5)

    ax.annotate(
        f"Spearman ρ = {rho:.3f}\n"
        f"exact permutation p = {p_exact:.3f}  (n={n})\n"
        f"(asymptotic p = {p_asymp:.3f})",
        xy=(0.05, 0.06), xycoords="axes fraction", fontsize=9,
        ha="left", va="bottom",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="lightyellow", edgecolor="gray"),
    )

    ax.axhline(0, color="gray", ls="--", lw=0.8, alpha=0.6)

    ax.legend(handles=[
        plt.Line2D([0], [0], marker="o", color="gray", ls="none", ms=7, label="Primary datasets"),
        plt.Line2D([0], [0], marker="^", color="gray", ls="none", ms=7, label="Secondary datasets"),
    ], fontsize=8, loc="upper right")

    ax.set_xlabel("N3 (1-NN leave-one-out error rate)", fontsize=10)
    ax.set_ylabel("Per-dataset Spearman ρ\n(Effective Rank vs. F1)", fontsize=10)
    ax.set_title("Local Class Separability Predicts the Direction\nof the Effective-Rank–F1 Relationship",
                fontsize=12, fontweight="bold")
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    path = FIGURES_DIR / "fig_n3_vs_er_f1_correlation.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {path}")
    print(f"  N3 vs ER-F1-rho: Spearman rho={rho:.4f}, exact perm p={p_exact:.4f}, "
          f"asymptotic p={p_asymp:.4f}, n={n}")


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
    fig5_f1_abs_heatmap(df)
    fig6_obs_f1_boxplot(df)
    fig7_quantum_baseline_comparison(df)
    plot_kta_and_f1_curves(raw_data, FIGURES_DIR / "fig_kta_f1_curves.png")
    print_summary_table(df)
    fig_intrinsic_dim_mechanism()
    fig_n3_vs_er_f1_correlation(df)

    print(f"\nAll figures saved to {FIGURES_DIR}/")


if __name__ == "__main__":
    main()