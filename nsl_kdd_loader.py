"""Loader for NSL-KDD (KDDTrain+ for training/validation, KDDTest+ as the fixed test set)."""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

from utils import balanced_subsample_indices


_COLUMNS = [
    "duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes",
    "land", "wrong_fragment", "urgent", "hot", "num_failed_logins", "logged_in",
    "num_compromised", "root_shell", "su_attempted", "num_root",
    "num_file_creations", "num_shells", "num_access_files", "num_outbound_cmds",
    "is_host_login", "is_guest_login", "count", "srv_count", "serror_rate",
    "srv_serror_rate", "rerror_rate", "srv_rerror_rate", "same_srv_rate",
    "diff_srv_rate", "srv_diff_host_rate", "dst_host_count",
    "dst_host_srv_count", "dst_host_same_srv_rate", "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate", "dst_host_srv_diff_host_rate",
    "dst_host_serror_rate", "dst_host_srv_serror_rate", "dst_host_rerror_rate",
    "dst_host_srv_rerror_rate", "label", "difficulty",
]

_DROP_COLS = {"protocol_type", "service", "flag", "label", "difficulty"}

_CONTINUOUS_FEATURES: List[str] = [
    c for c in _COLUMNS if c not in _DROP_COLS
]


def _load_raw(path: str) -> pd.DataFrame:
    """Read one KDD file, drop categorical columns, and add a binary label ``y`` (1 = attack)."""
    df = pd.read_csv(path, names=_COLUMNS, header=None)
    df = df.drop_duplicates().dropna()
    df = df.drop(columns=["protocol_type", "service", "flag", "difficulty"])
    df["y"] = (df["label"] != "normal").astype(int)
    df = df.drop(columns=["label"])
    return df


def load_nsl_kdd_data(
    train_path: str = "data/raw/kdd/KDDTrain+.txt",
    test_path: str = "data/raw/kdd/KDDTest+.txt",
    max_samples: int = 5000,
    val_ratio: float = 0.2,
    test_ratio: float = 0.2,
    random_state: int = 42,
    verbose: bool = True,
) -> Dict[str, Any]:
    """
    Load NSL-KDD and return the standard split dict.

    The training file is optionally class-balanced down to ``max_samples``,
    scaled, and split into train/val. KDDTest+ is used unchanged as the test
    set (scaled with training statistics and clipped to [0, 1]).
    """
    if verbose:
        print("=== Loading NSL-KDD Dataset ===")
        print(f"  Train path: {train_path}")
        print(f"  Test path:  {test_path}")

    df_train = _load_raw(train_path)
    df_test  = _load_raw(test_path)

    feature_names = [c for c in df_train.columns if c != "y"]
    n_features = len(feature_names)

    X_tr_full = df_train[feature_names].values.astype(np.float64)
    y_tr_full = df_train["y"].values.astype(int)

    X_te_full = df_test[feature_names].values.astype(np.float64)
    y_te_full = df_test["y"].values.astype(int)

    if verbose:
        u, c = np.unique(y_tr_full, return_counts=True)
        print(f"  Train — Samples: {len(X_tr_full)}  Features: {n_features}")
        print(f"  Train — Class distribution: {dict(zip(u.tolist(), c.tolist()))}")
        u2, c2 = np.unique(y_te_full, return_counts=True)
        print(f"  Test  — Samples: {len(X_te_full)}")
        print(f"  Test  — Class distribution: {dict(zip(u2.tolist(), c2.tolist()))}")

    if max_samples and len(X_tr_full) > max_samples:
        sel = balanced_subsample_indices(y_tr_full, max_samples, np.random.default_rng(random_state))
        X_tr_full = X_tr_full[sel]
        y_tr_full = y_tr_full[sel]
        if verbose:
            print(f"  Subsampled train to {len(X_tr_full)}")

    scaler = MinMaxScaler()
    X_tr_scaled = scaler.fit_transform(X_tr_full)
    X_te_scaled = np.clip(scaler.transform(X_te_full), 0.0, 1.0)

    adj_val = val_ratio / (1.0 - test_ratio)
    X_train, X_val, y_train, y_val = train_test_split(
        X_tr_scaled, y_tr_full,
        test_size=adj_val,
        stratify=y_tr_full,
        random_state=random_state,
    )

    X_test = X_te_scaled
    y_test = y_te_full

    if verbose:
        print(
            f"\n  Final split — Train: {X_train.shape}  "
            f"Val: {X_val.shape}  Test: {X_test.shape}"
        )

    return {
        "X_train": X_train,
        "X_val": X_val,
        "X_test": X_test,
        "y_train": y_train,
        "y_val": y_val,
        "y_test": y_test,
        "feature_names": feature_names,
        "n_features": n_features,
    }