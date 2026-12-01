"""
compute_complexity_metrics.py

Dataset-level complexity metrics to explain observable-set performance gaps in the QSVM paper.

Computes 12 metrics across three groups:
  Group 1: Pure data metrics (IR, Fisher ratio, F2, N3, intrinsic dim,
            compactness ratio, local density ratio, hubness, IF AUC)
  Group 2: Kernel matrix metrics (condition number, kernel polarization)
  Group 3: CMI structure (CMI locality ratio)

Outputs:
  - results/figures/complexity_metrics.csv
  - results/figures/spearman_vs_delta_f1.csv
  - results/figures/fig_complexity_metrics.png
  - Console summary with candidate explanations

Run from the project root:
    python compute_complexity_metrics.py
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.stats
from scipy.spatial.distance import pdist
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import NearestNeighbors

warnings.filterwarnings("ignore")

sys.path.insert(0, str(Path(__file__).parent))

from adbench_loader import load_adbench_data
from nsl_kdd_loader import load_nsl_kdd_data
from unsw_loader import load_unsw_data

RESULTS_PATH = Path("results/sample_efficiency.json")
FIGURES_DIR = Path("results/figures")
RANDOM_SEED = 42

DATASET_CONFIGS: Dict[str, Dict[str, str]] = {
    "nsl-kdd":     {"type": "nsl_kdd",  "data_path": ""},
    "satellite":   {"type": "adbench",  "data_path": "data/raw/adbench"},
    "mammography": {"type": "adbench",  "data_path": "data/raw/adbench"},
    "unsw":        {"type": "unsw",     "data_path": "data/raw/unsw"},
    "cardio":      {"type": "adbench",  "data_path": "data/raw/adbench"},
    "pendigits":   {"type": "adbench",  "data_path": "data/raw/adbench"},
}

PRIMARY_DATASETS   = ["nsl-kdd", "satellite", "mammography", "unsw"]
SECONDARY_DATASETS = ["cardio", "pendigits"]


# ── Data loading ──────────────────────────────────────────────────────────────

def _load_raw(name: str, cfg: Dict, max_samples: Optional[int]) -> Optional[Dict[str, Any]]:
    try:
        if cfg["type"] == "nsl_kdd":
            return load_nsl_kdd_data(max_samples=max_samples, random_state=RANDOM_SEED, verbose=False)
        elif cfg["type"] == "adbench":
            return load_adbench_data(
                data_path=cfg["data_path"],
                dataset_name=name,
                max_samples=max_samples,
                random_state=RANDOM_SEED,
                verbose=False,
            )
        elif cfg["type"] == "unsw":
            return load_unsw_data(
                data_path=cfg["data_path"],
                max_samples=max_samples,
                random_state=RANDOM_SEED,
                verbose=False,
            )
    except Exception as exc:
        print(f"  [WARN] Failed to load {name}: {exc}")
    return None


def load_dataset(name: str, cfg: Dict) -> Optional[Dict[str, Any]]:
    """
    Load a dataset twice: in full (for the pure-data metrics) and at the
    experiment size of 2000 samples (for the Isolation Forest, kernel and CMI
    metrics, which should reflect what the QSVM actually sees).
    """
    # Full dataset (no sampling limit) for the pure-data metrics
    d_full = _load_raw(name, cfg, max_samples=None)
    if d_full is None:
        return None

    X_full = np.concatenate([d_full["X_train"], d_full["X_val"], d_full["X_test"]], axis=0)
    y_full = np.concatenate([d_full["y_train"], d_full["y_val"], d_full["y_test"]], axis=0)

    # Experiment-size split for the IF-AUC, kernel and CMI metrics
    d_exp = _load_raw(name, cfg, max_samples=2000)
    if d_exp is None:
        return None

    return {
        "X_full":    X_full,
        "y_full":    y_full,
        "X_train":   d_exp["X_train"],
        "y_train":   d_exp["y_train"],
        "X_test":    d_exp["X_test"],
        "y_test":    d_exp["y_test"],
        "n_features": d_full["n_features"],
    }


def _stratified_subsample(
    y: np.ndarray, max_n: int, rng: np.random.Generator
) -> np.ndarray:
    """Return indices for a stratified subsample of at most max_n points."""
    classes, counts = np.unique(y, return_counts=True)
    n_total = len(y)
    idx_list = []
    for cls, cnt in zip(classes, counts):
        n_sel = max(1, round(max_n * cnt / n_total))
        cls_idx = np.where(y == cls)[0]
        sel = rng.choice(cls_idx, min(n_sel, len(cls_idx)), replace=False)
        idx_list.append(sel)
    return np.concatenate(idx_list)


# ── Group 1: pure data metrics ────────────────────────────────────────────────

def compute_IR(y: np.ndarray) -> float:
    """Imbalance ratio: majority count / minority count."""
    _, counts = np.unique(y, return_counts=True)
    return float(counts.max() / counts.min())


def compute_fisher_ratio(X: np.ndarray, y: np.ndarray) -> float:
    """Max Fisher discriminant ratio (F1_fisher) across features."""
    classes = np.unique(y)
    if len(classes) != 2:
        return np.nan
    c0, c1 = classes
    X0, X1 = X[y == c0], X[y == c1]
    mu0, mu1 = X0.mean(axis=0), X1.mean(axis=0)
    var0, var1 = X0.var(axis=0), X1.var(axis=0)
    denom = var0 + var1
    denom = np.where(denom < 1e-12, 1e-12, denom)
    fdr = (mu1 - mu0) ** 2 / denom
    return float(fdr.max())


def compute_F2(X: np.ndarray, y: np.ndarray) -> float:
    """
    Overlap volume: fraction of points in the overlapping range of ALL features.
    For each feature, overlap = [max(min_c0, min_c1), min(max_c0, max_c1)].
    A point is 'in overlap' if every feature falls within that feature's overlap range.
    """
    classes = np.unique(y)
    if len(classes) != 2:
        return np.nan
    c0, c1 = classes
    X0, X1 = X[y == c0], X[y == c1]

    ov_min = np.maximum(X0.min(axis=0), X1.min(axis=0))
    ov_max = np.minimum(X0.max(axis=0), X1.max(axis=0))
    feature_overlaps = ov_min <= ov_max

    if not np.any(feature_overlaps):
        return 0.0

    in_range = (X >= ov_min) & (X <= ov_max)
    # Features with no overlap cannot be satisfied; treat as failing for all points
    in_range[:, ~feature_overlaps] = False
    in_all = np.all(in_range, axis=1)
    return float(in_all.mean())


def compute_N3(X: np.ndarray, y: np.ndarray, max_samples: int = 2000) -> float:
    """Leave-one-out 1-NN error rate."""
    if len(X) > max_samples:
        idx = _stratified_subsample(y, max_samples, np.random.default_rng(RANDOM_SEED))
        X, y = X[idx], y[idx]

    n = len(X)
    if n < 2:
        return np.nan

    # n_neighbors=2: column 0 = self (distance 0 since query == fit set),
    # column 1 = actual nearest neighbor
    nn = NearestNeighbors(n_neighbors=min(2, n), n_jobs=-1)
    nn.fit(X)
    _, indices = nn.kneighbors(X)
    # For n==1 edge case indices has only 1 column; guard with min
    nn_col = min(1, indices.shape[1] - 1)
    y_nn = y[indices[:, nn_col]]
    return float((y_nn != y).mean())


def compute_intrinsic_dim(X: np.ndarray, threshold: float = 0.95) -> Tuple[int, float]:
    """PCA components needed to retain `threshold` fraction of variance."""
    n_features = X.shape[1]
    n_comp = min(n_features, X.shape[0] - 1)
    if n_comp < 1:
        return 1, 1.0 / n_features
    pca = PCA(n_components=n_comp, random_state=RANDOM_SEED)
    pca.fit(X)
    cumvar = np.cumsum(pca.explained_variance_ratio_)
    n_needed = int(np.searchsorted(cumvar, threshold)) + 1
    n_needed = min(n_needed, n_features)
    return n_needed, float(n_needed / n_features)


def compute_anomaly_compactness(
    X: np.ndarray, y: np.ndarray, max_anom: int = 500
) -> float:
    """
    Mean pairwise Euclidean distance within the anomaly class /
    mean pairwise Euclidean distance across all points.
    Lower ratio = more compact anomaly class.
    """
    rng = np.random.default_rng(RANDOM_SEED)
    anom_idx = np.where(y == 1)[0]
    if len(anom_idx) > max_anom:
        anom_idx = rng.choice(anom_idx, max_anom, replace=False)
    X_anom = X[anom_idx]

    if len(X_anom) < 2:
        return np.nan
    d_anom = pdist(X_anom, metric="euclidean")
    mean_anom = float(d_anom.mean()) if len(d_anom) > 0 else 0.0

    max_all = min(2000, len(X))
    all_idx = rng.choice(len(X), max_all, replace=False)
    d_all = pdist(X[all_idx], metric="euclidean")
    mean_all = float(d_all.mean()) if len(d_all) > 0 else np.nan

    if mean_all < 1e-12:
        return np.nan
    return float(mean_anom / mean_all)


def compute_local_density_ratio(
    X: np.ndarray, y: np.ndarray, k: int = 5, max_samples: int = 2000
) -> float:
    """
    For each normal-class point: fraction of its k nearest neighbors that are anomalies.
    Reports the mean fraction across all normal points.

    NearestNeighbors is fit on ALL points (normal + anomaly). When querying a normal
    point that is in the fit set, column 0 = self (distance 0); columns 1..k = actual
    neighbors. We skip column 0 and use k_use-1 actual neighbors.
    """
    if len(X) > max_samples:
        idx = _stratified_subsample(y, max_samples, np.random.default_rng(RANDOM_SEED))
        X, y = X[idx], y[idx]

    n = len(X)
    # Request k+1 neighbors: column 0 = self, columns 1..k = actual neighbors
    k_req = min(k + 1, n)
    if k_req < 2:
        return np.nan

    nn = NearestNeighbors(n_neighbors=k_req, n_jobs=-1)
    nn.fit(X)

    normal_mask = y == 0
    X_normal = X[normal_mask]
    if len(X_normal) == 0:
        return np.nan

    _, indices = nn.kneighbors(X_normal)
    # Skip self (column 0); actual neighbors are columns 1 onwards
    neighbor_cols = indices[:, 1:]
    if neighbor_cols.shape[1] == 0:
        return np.nan
    fractions = (y[neighbor_cols] == 1).mean(axis=1)
    return float(fractions.mean())


def compute_hubness(X: np.ndarray, k: int = 5, max_samples: int = 2000) -> float:
    """
    Skewness of the k-occurrence distribution.
    k-occurrence[i] = how many times point i appears as a kNN of any other point.
    High skewness => hubness problem (a few 'hub' points dominate the neighborhood graph).
    """
    if len(X) > max_samples:
        rng = np.random.default_rng(RANDOM_SEED)
        idx = rng.choice(len(X), max_samples, replace=False)
        X = X[idx]

    n = len(X)
    # Request k+1: column 0 = self, columns 1..k = actual neighbors
    k_req = min(k + 1, n)
    if k_req < 2:
        return np.nan

    nn = NearestNeighbors(n_neighbors=k_req, n_jobs=-1)
    nn.fit(X)
    _, indices = nn.kneighbors(X)
    # Skip self (column 0)
    neighbor_cols = indices[:, 1:].ravel()
    k_occ = np.bincount(neighbor_cols, minlength=n)
    return float(scipy.stats.skew(k_occ))


def compute_IF_AUC(
    X_train: np.ndarray, X_test: np.ndarray, y_test: np.ndarray
) -> float:
    """Isolation Forest baseline AUC on held-out test set."""
    try:
        clf = IsolationForest(n_estimators=100, contamination="auto", random_state=RANDOM_SEED)
        clf.fit(X_train)
        # score_samples returns negative anomaly scores; negate so higher = more anomalous
        scores = -clf.score_samples(X_test)
        return float(roc_auc_score(y_test, scores))
    except Exception as exc:
        print(f"  [WARN] IF AUC failed: {exc}")
        return np.nan


# ── Group 2: kernel matrix metrics ────────────────────────────────────────────

def compute_kernel_metrics(
    X_train: np.ndarray,
    y_train: np.ndarray,
    groups: List[Dict],
    observable_set: str = "XYZ_ZZadj",
    random_state: int = RANDOM_SEED,
) -> Tuple[float, float]:
    """
    Build the projected quantum kernel for the given observable set and compute:
      - log10 of the kernel matrix condition number
      - kernel polarization P(K) = (1/n^2) * sum_{i,j} y_i * y_j * K(x_i, x_j)
        where y in {-1, +1}.

    Uses pre-computed CMI groups (no re-optimization; raw circuit parameters only).
    Returns (nan, nan) if qulacs is not available.
    """
    try:
        from qsvm_kernel import (
            DataReuploadingMap,
            GroupPreprocessor,
            get_statevectors_batch,
            projected_features_from_statevectors_batch,
        )
        from sklearn.metrics.pairwise import rbf_kernel
    except ImportError as exc:
        print(f"  [WARN] Kernel metrics unavailable (import error): {exc}")
        return np.nan, np.nan

    try:
        Z_list = []
        for g, cfg in enumerate(groups):
            feat_idx = cfg["features"]
            n_qubits = len(feat_idx)
            prep = GroupPreprocessor(feat_idx)
            X_g = prep.fit_transform(X_train)
            fm = DataReuploadingMap(
                n_qubits=n_qubits,
                n_layers=cfg.get("n_layers", 3),
                entanglement=cfg.get("entanglement", "circular"),
                seed=random_state + g,
            )
            Phi = get_statevectors_batch(fm, X_g, n_jobs=-1, show_progress=False)
            Z_g = projected_features_from_statevectors_batch(Phi, n_qubits, observable_set)
            Z_list.append(Z_g)

        Z_train = np.concatenate(Z_list, axis=1)

        var = float(Z_train.var())
        gamma = 1.0 / (Z_train.shape[1] * var) if var > 1e-12 else 1.0
        K = rbf_kernel(Z_train, gamma=gamma)

        cond = float(np.linalg.cond(K))
        log10_cond = float(np.log10(max(cond, 1e-300)))

        y_pm = np.where(y_train == 1, 1.0, -1.0)
        n = len(K)
        outer_y = np.outer(y_pm, y_pm)
        polarization = float((outer_y * K).sum() / (n ** 2))

        return log10_cond, polarization

    except Exception as exc:
        print(f"  [WARN] Kernel metric computation failed: {exc}")
        return np.nan, np.nan


# ── Group 3: CMI structure ────────────────────────────────────────────────────

def compute_cmi_locality_ratio(
    M: np.ndarray,
    groups: List[Dict],
) -> float:
    """
    CMI locality ratio: sum of CMI for adjacent pairs in the CMI-guided
    within-group ordering / sum of ALL pairwise CMI across the full CMI matrix.

    For each group, 'CMI-guided ordering' is approximated by a greedy
    nearest-neighbor path through the group's features that maximises the
    sum of consecutive CMI values.  This is the ordering that ZZ-adj
    correlators would ideally exploit.

    Higher ratio => correlation structure is local => ZZ-adj captures more.
    """
    total_cmi = float(M[np.triu_indices_from(M, k=1)].sum())
    if total_cmi < 1e-12:
        return np.nan

    adjacent_cmi = 0.0
    for cfg in groups:
        feat_idx = cfg["features"]
        n_g = len(feat_idx)
        if n_g < 2:
            continue
        sub = M[np.ix_(feat_idx, feat_idx)]

        # Greedy nearest-neighbour path that maximises sum of adjacent CMI
        visited = [False] * n_g
        path = [0]
        visited[0] = True
        for _ in range(n_g - 1):
            last = path[-1]
            best_next, best_cmi = -1, -1.0
            for j in range(n_g):
                if not visited[j] and sub[last, j] > best_cmi:
                    best_cmi, best_next = sub[last, j], j
            if best_next == -1:
                break
            path.append(best_next)
            visited[best_next] = True

        for i in range(len(path) - 1):
            adjacent_cmi += sub[path[i], path[i + 1]]

    return float(adjacent_cmi / total_cmi)


# ── Target variable ───────────────────────────────────────────────────────────

def compute_mean_delta_f1(results_path: Path) -> Dict[str, float]:
    """
    mean_delta_F1 = mean(F1_XYZ_ZZadj) - mean(F1_ZZZ_adj),
    averaged across all training sizes and seeds, per dataset.
    """
    if not results_path.exists():
        print(f"[WARN] Results file not found: {results_path}")
        return {}

    with open(results_path) as f:
        raw = json.load(f)

    rows = []
    for r in raw:
        if r.get("kernel_type") != "projected_nokta":
            continue
        obs = r.get("observable_set", "")
        if obs not in ("ZZZ_adj", "XYZ_ZZadj"):
            continue
        rows.append({
            "dataset":        r["dataset"],
            "observable_set": obs,
            "f1":             r["test_f1"],
        })

    if not rows:
        return {}

    df = pd.DataFrame(rows)
    delta: Dict[str, float] = {}
    for ds in df["dataset"].unique():
        sub = df[df["dataset"] == ds]
        baseline = sub[sub["observable_set"] == "ZZZ_adj"]["f1"]
        best     = sub[sub["observable_set"] == "XYZ_ZZadj"]["f1"]
        if baseline.empty or best.empty:
            delta[ds] = np.nan
        else:
            delta[ds] = float(best.mean() - baseline.mean())
    return delta


# ── Main pipeline ─────────────────────────────────────────────────────────────

def compute_all_metrics(dataset_order: List[str]) -> pd.DataFrame:
    """Compute every metric for each dataset; returns one row per dataset."""
    delta_f1_map = compute_mean_delta_f1(RESULTS_PATH)

    records = []
    for ds_name in dataset_order:
        cfg = DATASET_CONFIGS.get(ds_name)
        if cfg is None:
            print(f"\n[SKIP] {ds_name}: no config.")
            continue

        print(f"\n{'='*60}")
        print(f"Dataset: {ds_name}")
        print(f"{'='*60}")

        data = load_dataset(ds_name, cfg)
        if data is None:
            print(f"  [SKIP] Could not load {ds_name}")
            continue

        X_full  = data["X_full"]
        y_full  = data["y_full"]
        X_train = data["X_train"]
        y_train = data["y_train"]
        X_test  = data["X_test"]
        y_test  = data["y_test"]
        n_feat  = data["n_features"]

        print(f"  Full: {X_full.shape}  anomaly_rate={y_full.mean():.3f}")
        print(f"  Train/Test (exp size): {X_train.shape} / {X_test.shape}")

        row: Dict[str, Any] = {"dataset": ds_name}

        print("  [1] IR...")
        row["IR"] = compute_IR(y_full)

        print("  [2] Fisher ratio...")
        row["Fisher_ratio"] = compute_fisher_ratio(X_full, y_full)

        print("  [3] F2 (overlap volume)...")
        row["F2"] = compute_F2(X_full, y_full)

        print("  [4] N3 (1-NN error)...")
        row["N3"] = compute_N3(X_full, y_full)

        print("  [5] Intrinsic dimensionality...")
        n_dim, dim_frac = compute_intrinsic_dim(X_full)
        row["intrinsic_dim"]      = n_dim
        row["intrinsic_dim_frac"] = dim_frac
        pca_full = PCA().fit(X_full)
        row["pca_explained_variance_ratio"] = pca_full.explained_variance_ratio_.tolist()

        print("  [6] Anomaly compactness...")
        row["compactness_ratio"] = compute_anomaly_compactness(X_full, y_full)

        print("  [7] Local density ratio...")
        row["local_density_ratio"] = compute_local_density_ratio(X_full, y_full)

        print("  [8] Hubness...")
        row["hubness_skewness"] = compute_hubness(X_full)

        print("  [9] Isolation Forest AUC...")
        row["IF_AUC"] = compute_IF_AUC(X_train, X_test, y_test)

        print("  [CMI] Computing CMI matrix and groups (used for metrics 10-12)...")
        try:
            from experiments import compute_group_params
            from grouping import get_conditional_mi_groups

            n_groups, group_size = compute_group_params(n_feat, target_group_size=6)
            groups, cmi_matrix = get_conditional_mi_groups(
                X_train, y_train,
                n_groups=n_groups,
                group_size=group_size,
            )
            cmi_ok = True
        except Exception as exc:
            print(f"  [WARN] CMI computation failed: {exc}")
            groups, cmi_matrix = [], None
            cmi_ok = False

        print("  [10,11] Kernel condition number + polarization...")
        if cmi_ok and groups:
            log10_cond, k_polar = compute_kernel_metrics(
                X_train, y_train, groups,
                observable_set="XYZ_ZZadj",
                random_state=RANDOM_SEED,
            )
        else:
            log10_cond, k_polar = np.nan, np.nan
        row["log10_condition_number"] = log10_cond
        row["kernel_polarization"]    = k_polar

        print("  [12] CMI locality ratio...")
        if cmi_ok and cmi_matrix is not None and groups:
            row["CMI_locality_ratio"] = compute_cmi_locality_ratio(cmi_matrix, groups)
        else:
            row["CMI_locality_ratio"] = np.nan

        row["mean_delta_F1"] = delta_f1_map.get(ds_name, np.nan)

        dF = row["mean_delta_F1"]
        if isinstance(dF, float) and np.isnan(dF):
            print("  Done.  delta_F1 = N/A")
        else:
            print(f"  Done.  delta_F1 = {dF:.4f}")

        records.append(row)

    if not records:
        return pd.DataFrame()

    df = pd.DataFrame(records).set_index("dataset")
    col_order = [
        "IR", "Fisher_ratio", "F2", "N3",
        "intrinsic_dim", "intrinsic_dim_frac",
        "pca_explained_variance_ratio",
        "compactness_ratio", "local_density_ratio", "hubness_skewness",
        "IF_AUC", "log10_condition_number", "kernel_polarization",
        "CMI_locality_ratio", "mean_delta_F1",
    ]
    return df[[c for c in col_order if c in df.columns]]


# ── Reporting ─────────────────────────────────────────────────────────────────

def compute_spearman_table(df: pd.DataFrame) -> pd.DataFrame:
    """Spearman rho and p-value for each metric vs mean_delta_F1."""
    if "mean_delta_F1" not in df.columns:
        return pd.DataFrame()

    delta = df["mean_delta_F1"].dropna()
    metrics = [c for c in df.columns if c != "mean_delta_F1" and pd.api.types.is_numeric_dtype(df[c])]
    rows = []
    for metric in metrics:
        vals = df[metric].dropna()
        common = delta.index.intersection(vals.index)
        if len(common) < 3:
            rows.append({"metric": metric, "spearman_rho": np.nan, "p_value": np.nan, "n": len(common)})
            continue
        rho, p = scipy.stats.spearmanr(vals.loc[common].values, delta.loc[common].values)
        rows.append({"metric": metric, "spearman_rho": float(rho), "p_value": float(p), "n": len(common)})

    return pd.DataFrame(rows).set_index("metric")


def plot_metrics_barchart(df: pd.DataFrame, out_path: Path) -> None:
    """
    Grid of subplots, one per metric.
    Each subplot: bars per dataset (normalized 0-1), dashed line for mean_delta_F1.
    """
    if df.empty or "mean_delta_F1" not in df.columns:
        return

    metrics  = [c for c in df.columns if c not in ("mean_delta_F1", "pca_explained_variance_ratio")]
    n_metrics = len(metrics)
    n_ds      = len(df)
    ds_labels = list(df.index)

    # Normalise each metric 0-1 across datasets
    df_norm = df[metrics].copy()
    for col in metrics:
        lo, hi = df_norm[col].min(), df_norm[col].max()
        span = hi - lo
        df_norm[col] = (df_norm[col] - lo) / span if span > 1e-12 else 0.5

    # Normalise delta-F1 similarly for overlay
    dF = df["mean_delta_F1"].copy()
    dF_lo, dF_hi = dF.min(), dF.max()
    dF_span = dF_hi - dF_lo
    dF_norm = (dF - dF_lo) / dF_span if dF_span > 1e-12 else dF * 0 + 0.5

    n_cols = 3
    n_rows = (n_metrics + n_cols - 1) // n_cols
    fig, axes = plt.subplots(
        n_rows, n_cols,
        figsize=(5 * n_cols, 3.5 * n_rows),
        squeeze=False,
    )

    colors = plt.cm.Set2(np.linspace(0, 1, max(n_ds, 1)))
    x = np.arange(n_ds)

    for idx, metric in enumerate(metrics):
        row_i, col_i = divmod(idx, n_cols)
        ax = axes[row_i][col_i]

        vals = df_norm[metric].values
        ax.bar(x, vals, color=colors, alpha=0.75)

        # Overlay delta-F1 where available
        dF_vals = dF_norm.reindex(df.index).values
        valid = ~np.isnan(dF_vals)
        if np.any(valid):
            ax.plot(x[valid], dF_vals[valid], "k--o", ms=5, lw=1.4, label="ΔF1 (norm)")

        ax.set_title(metric, fontsize=9, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(ds_labels, rotation=25, ha="right", fontsize=8)
        ax.set_ylim(-0.05, 1.3)
        ax.set_ylabel("normalised value", fontsize=7)
        ax.grid(axis="y", alpha=0.25)
        if idx == 0:
            ax.legend(fontsize=7, loc="upper right")

    # Hide unused panels
    for idx in range(n_metrics, n_rows * n_cols):
        row_i, col_i = divmod(idx, n_cols)
        axes[row_i][col_i].set_visible(False)

    # Shared dataset colour legend
    handles = [plt.Rectangle((0, 0), 1, 1, color=colors[i], alpha=0.75)
               for i in range(n_ds)]
    fig.legend(handles, ds_labels, loc="lower center", ncol=n_ds,
               fontsize=8, bbox_to_anchor=(0.5, 0.0))

    fig.suptitle("Complexity Metrics (0-1 normalised across datasets)\nwith mean ΔF1 overlay",
                 fontsize=12, y=1.01)
    fig.tight_layout(rect=[0, 0.04, 1, 1])
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_path}")


def print_summary(df: pd.DataFrame, spearman_df: pd.DataFrame) -> None:
    """Print formatted tables and candidate explanations to stdout."""
    print("\n" + "=" * 100)
    print("COMPLEXITY METRICS SUMMARY TABLE")
    print("=" * 100)
    with pd.option_context(
        "display.max_columns", 20,
        "display.width", 200,
        "display.float_format", "{:.4f}".format,
    ):
        print(df.to_string())

    if not spearman_df.empty:
        print("\n" + "=" * 70)
        print("SPEARMAN CORRELATION vs mean_delta_F1")
        print("=" * 70)
        sorted_df = spearman_df.sort_values(
            "spearman_rho", key=lambda s: s.abs(), ascending=False
        )
        with pd.option_context("display.float_format", "{:.4f}".format):
            print(sorted_df.to_string())

        print("\n" + "=" * 70)
        print("CANDIDATE EXPLANATIONS (|rho| > 0.7):")
        print("=" * 70)
        candidates = spearman_df[spearman_df["spearman_rho"].abs() > 0.7].sort_values(
            "spearman_rho", key=lambda s: s.abs(), ascending=False
        )
        if candidates.empty:
            print("  None found.")
        else:
            for metric, mrow in candidates.iterrows():
                sign = "positive" if mrow["spearman_rho"] > 0 else "negative"
                print(
                    f"  {metric:<30}  rho={mrow['spearman_rho']:+.3f}  "
                    f"p={mrow['p_value']:.3e}  ({sign})"
                )


def _sanitize_for_json(v: Any) -> Any:
    """Convert numpy scalars and NaN to JSON-safe types."""
    if isinstance(v, (np.floating,)):
        v = float(v)
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, float) and (np.isnan(v) or np.isinf(v)):
        return None
    return v


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    print("Computing dataset complexity metrics...")
    print(f"Primary:   {PRIMARY_DATASETS}")
    print(f"Secondary: {SECONDARY_DATASETS}")

    all_datasets = PRIMARY_DATASETS + SECONDARY_DATASETS
    df = compute_all_metrics(all_datasets)

    if df.empty:
        print("[ERROR] No metrics computed. Check data paths.")
        return

    print(f"\nComputed metrics for {len(df)} datasets: {list(df.index)}")

    # Save summary table
    csv_path = FIGURES_DIR / "complexity_metrics.csv"
    df.to_csv(csv_path)
    print(f"Saved: {csv_path}")

    # Spearman correlation table
    spearman_df = compute_spearman_table(df)
    spearman_path = FIGURES_DIR / "spearman_vs_delta_f1.csv"
    spearman_df.to_csv(spearman_path)
    print(f"Saved: {spearman_path}")

    # Bar chart
    chart_path = FIGURES_DIR / "fig_complexity_metrics.png"
    plot_metrics_barchart(df, chart_path)

    # JSON export (pre-sanitize so NaN → null, numpy types → Python types)
    # Dict-keyed by dataset so callers can do cjson[ds]["metric"].
    json_path = FIGURES_DIR / "complexity_metrics.json"
    raw_records = df.reset_index().to_dict(orient="records")
    clean_dict = {
        rec["dataset"]: {k: _sanitize_for_json(v) for k, v in rec.items() if k != "dataset"}
        for rec in raw_records
    }
    with open(json_path, "w") as f:
        json.dump(clean_dict, f, indent=2)
    print(f"Saved: {json_path}")

    # Console summary
    print_summary(df, spearman_df)

    print(f"\nAll outputs written to {FIGURES_DIR}/")


if __name__ == "__main__":
    main()
