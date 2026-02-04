"""
Utility Functions for WMK-QSVM

ENHANCED VERSION with:
1. Improved class weighting (separate C_pos/C_neg)
2. Per-class feature selection
3. Enhanced feature preprocessing
4. Mutual information feature selection

This module provides:
- Feature selection using mutual information
- Class weight computation
- Metric computation
- Results saving/loading
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Any
from sklearn.feature_selection import mutual_info_classif, SelectKBest
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
)
import json
import pickle
from pathlib import Path
from datetime import datetime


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


def select_features_for_class(
    X: np.ndarray,
    y: np.ndarray,
    target_class: int,
    n_features: int,
    random_state: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Select features most informative for a specific class (one-vs-rest).

    Args:
        X: Feature matrix (N x D)
        y: Labels
        target_class: Class to select features for
        n_features: Number of features to select
        random_state: Random seed

    Returns:
        Tuple of (selected feature indices, MI scores for target class)
    """
    # Binary labels for target class
    y_binary = (y == target_class).astype(int)
    
    # Compute mutual information
    mi_scores = mutual_info_classif(X, y_binary, random_state=random_state)
    
    # Get top feature indices
    top_indices = np.argsort(mi_scores)[::-1][:n_features]

    return top_indices, mi_scores


def get_class_weights(y: np.ndarray, C: float = 1.0) -> Tuple[float, float]:
    """
    Compute class-weighted penalty parameters.

    Args:
        y: Labels (+1 or -1, or 0/1)
        C: Base penalty parameter

    Returns:
        Tuple of (C_pos, C_neg)
    """
    # Handle different label formats
    unique_labels = np.unique(y)
    if len(unique_labels) != 2:
        # For multiclass, return equal weights
        return C, C
    
    pos_label = max(unique_labels)  # Typically 1 or +1
    neg_label = min(unique_labels)  # Typically 0 or -1
    
    N = len(y)
    N_pos = np.sum(y == pos_label)
    N_neg = np.sum(y == neg_label)

    # Avoid division by zero
    N_pos = max(N_pos, 1)
    N_neg = max(N_neg, 1)

    # Compute weights inversely proportional to class frequency
    C_pos = C * (N / (2 * N_pos))
    C_neg = C * (N / (2 * N_neg))

    return C_pos, C_neg


def compute_class_weighted_C(
    y: np.ndarray,
    C: float = 1.0,
    imbalance_strategy: str = "balanced",
) -> Tuple[float, float]:
    """
    Compute class-specific penalty parameters for imbalanced data.
    
    Args:
        y: Labels
        C: Base penalty parameter
        imbalance_strategy: 'balanced', 'sqrt', or 'linear'
            - 'balanced': Inversely proportional to class frequency
            - 'sqrt': Square root scaling (less aggressive)
            - 'linear': Stronger emphasis on minority class
    
    Returns:
        Tuple of (C_pos, C_neg)
    """
    unique_labels = np.unique(y)
    if len(unique_labels) != 2:
        return C, C
    
    pos_label = max(unique_labels)
    neg_label = min(unique_labels)
    
    N = len(y)
    N_pos = max(np.sum(y == pos_label), 1)
    N_neg = max(np.sum(y == neg_label), 1)
    
    ratio = N_neg / N_pos if N_pos < N_neg else N_pos / N_neg
    
    if imbalance_strategy == "balanced":
        C_pos = C * (N / (2 * N_pos))
        C_neg = C * (N / (2 * N_neg))
    elif imbalance_strategy == "sqrt":
        # Less aggressive weighting
        C_pos = C * np.sqrt(N / (2 * N_pos))
        C_neg = C * np.sqrt(N / (2 * N_neg))
    else:  # linear
        # More aggressive weighting for highly imbalanced data
        if N_pos < N_neg:
            C_pos = C * ratio
            C_neg = C
        else:
            C_pos = C
            C_neg = C * ratio
    
    return C_pos, C_neg


def compute_sample_weights(
    y: np.ndarray,
    C: float = 1.0,
    imbalance_strategy: str = "balanced",
) -> np.ndarray:
    """
    Compute per-sample weights for class-weighted SVM.

    Args:
        y: Labels
        C: Base penalty parameter
        imbalance_strategy: Strategy for handling imbalance

    Returns:
        Array of per-sample weights
    """
    C_pos, C_neg = compute_class_weighted_C(y, C, imbalance_strategy)
    
    unique_labels = np.unique(y)
    if len(unique_labels) != 2:
        # For multiclass, use sklearn's balanced weights
        from sklearn.utils.class_weight import compute_sample_weight
        return compute_sample_weight('balanced', y)
    
    pos_label = max(unique_labels)
    weights = np.where(y == pos_label, C_pos, C_neg)
    return weights


def compute_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, y_score: np.ndarray = None
) -> Dict[str, Any]:
    """
    Compute comprehensive classification metrics.

    Args:
        y_true: True labels
        y_pred: Predicted labels
        y_score: Decision scores for ROC-AUC (optional)

    Returns:
        Dictionary of metrics
    """
    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_macro": precision_score(
            y_true, y_pred, average="macro", zero_division=0
        ),
        "precision_weighted": precision_score(
            y_true, y_pred, average="weighted", zero_division=0
        ),
        "recall_macro": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "recall_weighted": recall_score(
            y_true, y_pred, average="weighted", zero_division=0
        ),
        "f1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "f1_weighted": f1_score(y_true, y_pred, average="weighted", zero_division=0),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }

    # Binary F1 for binary classification
    unique_classes = np.unique(y_true)
    if len(unique_classes) == 2:
        pos_label = max(unique_classes)
        metrics["f1_binary"] = f1_score(
            y_true, y_pred, average="binary", pos_label=pos_label, zero_division=0
        )

    # Per-class metrics
    for cls in unique_classes:
        cls_mask_true = y_true == cls
        cls_mask_pred = y_pred == cls

        tp = np.sum(cls_mask_true & cls_mask_pred)
        fp = np.sum(~cls_mask_true & cls_mask_pred)
        fn = np.sum(cls_mask_true & ~cls_mask_pred)
        tn = np.sum(~cls_mask_true & ~cls_mask_pred)

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0

        metrics[f"precision_class_{cls}"] = precision
        metrics[f"recall_class_{cls}"] = recall
        metrics[f"f1_class_{cls}"] = f1
        metrics[f"specificity_class_{cls}"] = specificity

    # ROC-AUC for binary classification
    if y_score is not None and len(unique_classes) == 2:
        try:
            metrics["roc_auc"] = roc_auc_score(y_true, y_score)
        except:
            metrics["roc_auc"] = None

    return metrics


def print_metrics(metrics: Dict[str, Any], title: str = "Classification Metrics"):
    """Pretty print classification metrics."""
    print(f"\n{'=' * 50}")
    print(f" {title}")
    print(f"{'=' * 50}")
    print(f"  Accuracy:        {metrics['accuracy']:.4f}")
    print(f"  F1 (macro):      {metrics['f1_macro']:.4f}")
    print(f"  F1 (weighted):   {metrics['f1_weighted']:.4f}")
    if 'f1_binary' in metrics:
        print(f"  F1 (binary):     {metrics['f1_binary']:.4f}")
    print(f"  Precision (macro): {metrics['precision_macro']:.4f}")
    print(f"  Recall (macro):    {metrics['recall_macro']:.4f}")

    if "roc_auc" in metrics and metrics["roc_auc"] is not None:
        print(f"  ROC-AUC:         {metrics['roc_auc']:.4f}")

    # Per-class metrics
    print(f"\n  Per-class metrics:")
    for key, value in sorted(metrics.items()):
        if key.startswith("precision_class_") or key.startswith("recall_class_") or \
           key.startswith("f1_class_") or key.startswith("specificity_class_"):
            print(f"    {key}: {value:.4f}")

    print(f"\n  Confusion Matrix:")
    cm = np.array(metrics["confusion_matrix"])
    print(f"  {cm}")
    print(f"{'=' * 50}\n")


def save_results(results: Dict[str, Any], filepath: str, format: str = "json"):
    """
    Save experiment results to file.

    Args:
        results: Dictionary of results
        filepath: Output file path
        format: 'json' or 'pickle'
    """
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)

    if format == "json":
        # Convert numpy arrays to lists for JSON serialization
        def convert_numpy(obj):
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, np.integer):
                return int(obj)
            elif isinstance(obj, np.floating):
                return float(obj)
            elif isinstance(obj, dict):
                return {k: convert_numpy(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [convert_numpy(item) for item in obj]
            return obj

        results_serializable = convert_numpy(results)

        with open(filepath, "w") as f:
            json.dump(results_serializable, f, indent=2)
    else:
        with open(filepath, "wb") as f:
            pickle.dump(results, f)

    print(f"Results saved to {filepath}")


def load_results(filepath: str) -> Dict[str, Any]:
    """
    Load experiment results from file.

    Args:
        filepath: Input file path

    Returns:
        Dictionary of results
    """
    filepath = Path(filepath)

    if filepath.suffix == ".json":
        with open(filepath, "r") as f:
            return json.load(f)
    else:
        with open(filepath, "rb") as f:
            return pickle.load(f)


def generate_experiment_id() -> str:
    """Generate unique experiment ID based on timestamp."""
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def softmax(x: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """
    Softmax function with temperature scaling.

    Used to ensure kernel weights sum to 1 and are non-negative.
    """
    x = np.asarray(x) / temperature
    x = x - np.max(x)  # Numerical stability
    exp_x = np.exp(x)
    return exp_x / np.sum(exp_x)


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
