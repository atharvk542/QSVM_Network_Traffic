"""Small data-preparation helpers shared by the loaders, grouping, and experiments."""

from typing import Tuple

import numpy as np
from sklearn.feature_selection import mutual_info_classif
from sklearn.preprocessing import KBinsDiscretizer


def balanced_subsample_indices(
    y: np.ndarray, max_samples: int, rng: np.random.Generator
) -> np.ndarray:
    """
    Indices of a class-balanced subsample of at most ``max_samples`` rows.

    Draws up to max_samples // 2 normal rows (y == 0) and the rest from
    anomalies (y == 1), each without replacement, then shuffles the result.
    If a class has too few rows, all of them are used.
    """
    normal_idx = np.where(y == 0)[0]
    anomaly_idx = np.where(y == 1)[0]
    n_normal = max_samples // 2
    n_anomaly = max_samples - n_normal
    sel_normal = rng.choice(normal_idx, min(n_normal, len(normal_idx)), replace=False)
    sel_anomaly = rng.choice(anomaly_idx, min(n_anomaly, len(anomaly_idx)), replace=False)
    sel = np.concatenate([sel_normal, sel_anomaly])
    rng.shuffle(sel)
    return sel


def select_features_mi(
    X: np.ndarray,
    y: np.ndarray,
    n_features: int,
    random_state: int = 42,
    per_class: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Select the top ``n_features`` features by mutual information with ``y``.

    With ``per_class=True``, takes the most informative features for each
    class (one-vs-rest) and merges them, removing duplicates.

    Returns (selected feature indices, MI scores for all features).
    """
    mi_scores = mutual_info_classif(X, y, random_state=random_state)

    if per_class:
        classes = np.unique(y)
        n_per_class = max(1, n_features // len(classes))
        per_class_indices = []
        for cls in classes:
            mi_cls = mutual_info_classif(X, (y == cls).astype(int), random_state=random_state)
            per_class_indices.extend(np.argsort(mi_cls)[::-1][:n_per_class])
        top_indices = np.array(list(dict.fromkeys(per_class_indices)))[:n_features]
    else:
        top_indices = np.argsort(mi_scores)[::-1][:n_features]

    return top_indices, mi_scores


def remove_constant_features(
    X: np.ndarray, variance_threshold: float = 1e-6
) -> Tuple[np.ndarray, np.ndarray]:
    """Drop near-constant columns. Returns (filtered X, boolean mask of kept columns)."""
    mask = np.var(X, axis=0) > variance_threshold
    return X[:, mask], mask


def handle_missing_values(
    X: np.ndarray, max_missing_ratio: float = 0.05
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Treat ±inf as missing, drop columns with more than ``max_missing_ratio``
    missing values, and fill the remaining gaps with the column median.

    Returns (cleaned X, boolean mask of kept columns).
    """
    X = np.where(np.isinf(X), np.nan, X)

    missing_ratio = np.sum(np.isnan(X), axis=0) / len(X)
    keep_mask = missing_ratio <= max_missing_ratio
    X = X[:, keep_mask]

    for j in range(X.shape[1]):
        col = X[:, j]
        nan_mask = np.isnan(col)
        if np.any(nan_mask):
            col[nan_mask] = np.nanmedian(col)
            X[:, j] = col

    return X, keep_mask


def discretize_features(
    X: np.ndarray, n_bins: int = 10, strategy: str = "quantile"
) -> np.ndarray:
    """
    Convert continuous features to integer bin indices for entropy-based MI estimation.

    Quantile binning gives equal-population bins, which keeps the estimate
    sensitive to joint structure in heavy-tailed features.
    """
    kbd = KBinsDiscretizer(n_bins=n_bins, encode="ordinal", strategy=strategy)
    return kbd.fit_transform(X).astype(np.int32)


def min_max_scale(
    X_train: np.ndarray,
    X_test: np.ndarray = None,
    feature_range: Tuple[float, float] = (0, 1),
) -> Tuple[np.ndarray, np.ndarray, dict]:
    """
    Min-max scale using training statistics; test data is clipped to the range.

    Returns (scaled X_train, scaled X_test or None, scaling params).
    """
    min_val, max_val = feature_range

    X_min = np.min(X_train, axis=0)
    X_max = np.max(X_train, axis=0)
    X_range = X_max - X_min
    X_range[X_range == 0] = 1  # avoid division by zero for constant columns

    def scale(X):
        return (X - X_min) / X_range * (max_val - min_val) + min_val

    X_train_scaled = scale(X_train)
    X_test_scaled = None
    if X_test is not None:
        X_test_scaled = np.clip(scale(X_test), min_val, max_val)

    scaling_params = {
        "min": X_min,
        "max": X_max,
        "range": X_range,
        "feature_range": feature_range,
    }
    return X_train_scaled, X_test_scaled, scaling_params
