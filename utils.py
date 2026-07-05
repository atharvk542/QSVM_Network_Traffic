"""Utility helpers shared by the active QSVM and experiment scripts."""

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, mutual_info_classif


def select_features_mi(
    X: np.ndarray,
    y: np.ndarray,
    n_features: int,
    random_state: int = 42,
    per_class: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Select top features using mutual information.

    Args:
        X: Feature matrix (N x D)
        y: Labels
        n_features: Number of features to select
        random_state: Random seed
        per_class: If True, select features most informative for each class

    Returns:
        Tuple of (selected feature indices, MI scores)
    """
    # Compute mutual information
    mi_scores = mutual_info_classif(X, y, random_state=random_state)

    if per_class:
        # Select features that are most informative for each class
        unique_classes = np.unique(y)
        per_class_indices = []

        for cls in unique_classes:
            # Binary labels for this class
            y_binary = (y == cls).astype(int)
            mi_cls = mutual_info_classif(X, y_binary, random_state=random_state)

            # Get top features for this class
            n_per_class = max(1, n_features // len(unique_classes))
            top_cls = np.argsort(mi_cls)[::-1][:n_per_class]
            per_class_indices.extend(top_cls)

        # Combine and deduplicate
        top_indices = np.array(list(dict.fromkeys(per_class_indices)))[:n_features]
    else:
        # Get top feature indices
        top_indices = np.argsort(mi_scores)[::-1][:n_features]

    return top_indices, mi_scores


def remove_constant_features(
    X: np.ndarray, variance_threshold: float = 1e-6
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Remove constant or near-constant features.

    Args:
        X: Feature matrix
        variance_threshold: Minimum variance to keep feature

    Returns:
        Tuple of (filtered X, mask of kept features)
    """
    variances = np.var(X, axis=0)
    mask = variances > variance_threshold
    return X[:, mask], mask


def handle_missing_values(
    X: np.ndarray, max_missing_ratio: float = 0.05
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Handle missing and infinite values.

    Args:
        X: Feature matrix
        max_missing_ratio: Maximum ratio of missing values per feature

    Returns:
        Tuple of (cleaned X, mask of kept features)
    """
    # Replace inf with nan
    X = np.where(np.isinf(X), np.nan, X)

    # Count missing per feature
    missing_ratio = np.sum(np.isnan(X), axis=0) / len(X)

    # Keep features with acceptable missing ratio
    keep_mask = missing_ratio <= max_missing_ratio
    X = X[:, keep_mask]

    # Fill remaining missing with median
    for j in range(X.shape[1]):
        col = X[:, j]
        nan_mask = np.isnan(col)
        if np.any(nan_mask):
            median_val = np.nanmedian(col)
            col[nan_mask] = median_val
            X[:, j] = col

    return X, keep_mask


def discretize_features(
    X: np.ndarray, n_bins: int = 10, strategy: str = "quantile"
) -> np.ndarray:
    """
    Convert continuous features to integer bin indices for entropy-based MI estimation.

    Quantile binning ensures equal-population bins, maximizing sensitivity to joint
    structure for heavy-tailed network traffic features.
    """
    from sklearn.preprocessing import KBinsDiscretizer

    kbd = KBinsDiscretizer(n_bins=n_bins, encode="ordinal", strategy=strategy)
    return kbd.fit_transform(X).astype(np.int32)


def min_max_scale(
    X_train: np.ndarray,
    X_test: np.ndarray = None,
    feature_range: Tuple[float, float] = (0, 1),
) -> Tuple[np.ndarray, np.ndarray, dict]:
    """
    Apply min-max scaling using training statistics.

    Args:
        X_train: Training data
        X_test: Test data (optional)
        feature_range: Target range

    Returns:
        Tuple of (scaled X_train, scaled X_test, scaling params)
    """
    min_val, max_val = feature_range

    X_min = np.min(X_train, axis=0)
    X_max = np.max(X_train, axis=0)

    # Avoid division by zero
    X_range = X_max - X_min
    X_range[X_range == 0] = 1

    X_train_scaled = (X_train - X_min) / X_range * (max_val - min_val) + min_val

    X_test_scaled = None
    if X_test is not None:
        X_test_scaled = (X_test - X_min) / X_range * (max_val - min_val) + min_val
        # Clip to feature range
        X_test_scaled = np.clip(X_test_scaled, min_val, max_val)

    scaling_params = {
        "min": X_min,
        "max": X_max,
        "range": X_range,
        "feature_range": feature_range,
    }

    return X_train_scaled, X_test_scaled, scaling_params
