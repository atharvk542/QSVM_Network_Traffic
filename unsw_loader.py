"""UNSW-NB15 data loader matching the cicids_loader interface."""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

from utils import handle_missing_values, remove_constant_features

# Categorical columns to drop (not useful as numeric features)
_UNSW_CAT_COLS = {"proto", "service", "state", "attack_cat"}
_UNSW_ID_COLS = {"id"}


def load_unsw_data(
    data_path: str,
    max_samples: int = 5000,
    random_state: int = 42,
    verbose: bool = True,
) -> Dict[str, Any]:
    """
    Load UNSW-NB15 from the pre-split CSV files in data_path.

    Expects UNSW_NB15_training-set.csv and UNSW_NB15_testing-set.csv in data_path.
    Returns the standard dict: X_train, X_val, X_test, y_train, y_val, y_test,
    feature_names, n_features. Labels are binary {0=normal, 1=attack}.
    """
    train_file = os.path.join(data_path, "UNSW_NB15_training-set.csv")
    test_file = os.path.join(data_path, "UNSW_NB15_testing-set.csv")

    if verbose:
        print("=== Loading UNSW-NB15 Dataset ===")
        print(f"  Train: {train_file}")
        print(f"  Test:  {test_file}")

    df_train = pd.read_csv(train_file, low_memory=False)
    df_test = pd.read_csv(test_file, low_memory=False)
    df_train.columns = df_train.columns.str.strip().str.lower()
    df_test.columns = df_test.columns.str.strip().str.lower()

    label_col = "label"
    drop_cols = _UNSW_CAT_COLS | _UNSW_ID_COLS | {label_col}

    feature_cols = [
        c
        for c in df_train.columns
        if c not in drop_cols and df_train[c].dtype != object
    ]

    if verbose:
        print(f"  Raw numeric features: {len(feature_cols)}")

    X_tr_raw = df_train[feature_cols].values.astype(np.float64)
    y_tr_raw = df_train[label_col].values.astype(int)
    X_te_raw = df_test[feature_cols].values.astype(np.float64)
    y_te_raw = df_test[label_col].values.astype(int)

    # Clean based on training statistics; apply same column selection to test
    X_tr_raw, missing_mask = handle_missing_values(X_tr_raw)
    feature_cols = [feature_cols[i] for i, m in enumerate(missing_mask) if m]
    X_te_raw = np.nan_to_num(
        X_te_raw[:, missing_mask], nan=0.0, posinf=0.0, neginf=0.0
    )

    X_tr_raw, const_mask = remove_constant_features(X_tr_raw)
    feature_cols = [feature_cols[i] for i, m in enumerate(const_mask) if m]
    X_te_raw = X_te_raw[:, const_mask]

    if verbose:
        print(f"  Features after cleaning: {len(feature_cols)}")
        u, c = np.unique(y_tr_raw, return_counts=True)
        print(f"  Train class distribution: {dict(zip(u.tolist(), c.tolist()))}")

    # Balanced sampling of training set
    if max_samples and len(X_tr_raw) > max_samples:
        rng = np.random.default_rng(random_state)
        normal_idx = np.where(y_tr_raw == 0)[0]
        attack_idx = np.where(y_tr_raw == 1)[0]
        n_normal = max_samples // 2
        n_attack = max_samples - n_normal
        sel_normal = rng.choice(normal_idx, min(n_normal, len(normal_idx)), replace=False)
        sel_attack = rng.choice(attack_idx, min(n_attack, len(attack_idx)), replace=False)
        sel_idx = np.concatenate([sel_normal, sel_attack])
        rng.shuffle(sel_idx)
        X_tr_raw = X_tr_raw[sel_idx]
        y_tr_raw = y_tr_raw[sel_idx]
        if verbose:
            print(f"  Sampled training to {len(X_tr_raw)} rows")

    # Split training set into train / val
    X_train, X_val, y_train, y_val = train_test_split(
        X_tr_raw,
        y_tr_raw,
        test_size=0.2,
        stratify=y_tr_raw,
        random_state=random_state,
    )

    # Scale using training statistics only
    scaler = MinMaxScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = np.clip(scaler.transform(X_te_raw), 0.0, 1.0)

    if verbose:
        print(
            f"\n  Final split — Train: {X_train_scaled.shape}  "
            f"Val: {X_val_scaled.shape}  Test: {X_test_scaled.shape}"
        )

    return {
        "X_train": X_train_scaled,
        "X_val": X_val_scaled,
        "X_test": X_test_scaled,
        "y_train": y_train,
        "y_val": y_val,
        "y_test": y_te_raw,
        "feature_names": feature_cols,
        "n_features": len(feature_cols),
    }
