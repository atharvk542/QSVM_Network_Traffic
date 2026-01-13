"""
NSL-KDD Data Loader for WMK-QSVM

This module handles:
- Loading NSL-KDD dataset
- Preprocessing pipeline
- Feature selection
- Train/val/test splitting
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Tuple, Optional, Dict, Any
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split

from .utils import (
    select_features_mi,
    remove_constant_features,
    handle_missing_values,
    min_max_scale,
)


# NSL-KDD Column Names
NSL_KDD_COLUMNS = [
    "duration",
    "protocol_type",
    "service",
    "flag",
    "src_bytes",
    "dst_bytes",
    "land",
    "wrong_fragment",
    "urgent",
    "hot",
    "num_failed_logins",
    "logged_in",
    "num_compromised",
    "root_shell",
    "su_attempted",
    "num_root",
    "num_file_creations",
    "num_shells",
    "num_access_files",
    "num_outbound_cmds",
    "is_host_login",
    "is_guest_login",
    "count",
    "srv_count",
    "serror_rate",
    "srv_serror_rate",
    "rerror_rate",
    "srv_rerror_rate",
    "same_srv_rate",
    "diff_srv_rate",
    "srv_diff_host_rate",
    "dst_host_count",
    "dst_host_srv_count",
    "dst_host_same_srv_rate",
    "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate",
    "dst_host_srv_diff_host_rate",
    "dst_host_serror_rate",
    "dst_host_srv_serror_rate",
    "dst_host_rerror_rate",
    "dst_host_srv_rerror_rate",
    "label",
    "difficulty",
]

CATEGORICAL_COLUMNS = ["protocol_type", "service", "flag"]

# Attack type categories
ATTACK_CATEGORIES = {
    "normal": ["normal"],
    "dos": [
        "neptune",
        "smurf",
        "pod",
        "teardrop",
        "land",
        "back",
        "apache2",
        "udpstorm",
        "processtable",
        "mailbomb",
    ],
    "probe": ["portsweep", "ipsweep", "nmap", "satan", "mscan", "saint"],
    "r2l": [
        "warezclient",
        "guess_passwd",
        "warezmaster",
        "imap",
        "ftp_write",
        "multihop",
        "phf",
        "spy",
        "sendmail",
        "named",
        "snmpgetattack",
        "snmpguess",
        "xlock",
        "xsnoop",
        "worm",
        "httptunnel",
    ],
    "u2r": [
        "buffer_overflow",
        "rootkit",
        "loadmodule",
        "perl",
        "sqlattack",
        "xterm",
        "ps",
    ],
}


def get_attack_category(label: str) -> str:
    """Map attack label to its category."""
    label_lower = label.lower().strip()
    for category, attacks in ATTACK_CATEGORIES.items():
        if label_lower in attacks:
            return category
    return "unknown_attack" if label_lower != "normal" else "normal"


def load_nsl_kdd_raw(
    train_path: str, test_path: str, verbose: bool = True
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Load raw NSL-KDD dataset from files.

    Args:
        train_path: Path to KDDTrain+.txt
        test_path: Path to KDDTest+.txt
        verbose: Print progress

    Returns:
        Tuple of (train_df, test_df)
    """
    if verbose:
        print("=== Loading NSL-KDD Dataset ===")

    train_df = pd.read_csv(train_path, header=None, names=NSL_KDD_COLUMNS)
    test_df = pd.read_csv(test_path, header=None, names=NSL_KDD_COLUMNS)

    if verbose:
        print(f"  Training samples: {len(train_df)}")
        print(f"  Test samples: {len(test_df)}")

    return train_df, test_df


def preprocess_nsl_kdd(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    binary: bool = True,
    verbose: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict]:
    """
    Preprocess NSL-KDD dataset.

    Args:
        train_df: Training DataFrame
        test_df: Test DataFrame
        binary: If True, create binary labels (normal vs attack)
        verbose: Print progress

    Returns:
        Tuple of (processed train_df, processed test_df, encoders)
    """
    if verbose:
        print("\n=== Preprocessing NSL-KDD ===")

    # Drop duplicates
    train_df = train_df.drop_duplicates().reset_index(drop=True)
    test_df = test_df.drop_duplicates().reset_index(drop=True)

    if verbose:
        print(f"  After deduplication - Train: {len(train_df)}, Test: {len(test_df)}")

    # Encode categorical features
    encoders = {}
    for col in CATEGORICAL_COLUMNS:
        le = LabelEncoder()
        # Fit on combined data to handle unseen categories
        combined = pd.concat([train_df[col], test_df[col]])
        le.fit(combined)

        train_df[col] = le.transform(train_df[col])
        test_df[col] = le.transform(test_df[col])
        encoders[col] = le

    # Create labels
    if binary:
        train_df["binary_label"] = train_df["label"].apply(
            lambda x: -1 if x.lower().strip() == "normal" else 1
        )
        test_df["binary_label"] = test_df["label"].apply(
            lambda x: -1 if x.lower().strip() == "normal" else 1
        )
    else:
        train_df["attack_category"] = train_df["label"].apply(get_attack_category)
        test_df["attack_category"] = test_df["label"].apply(get_attack_category)

    if verbose:
        label_col = "binary_label" if binary else "attack_category"
        print(f"\n  Class distribution (train):")
        print(train_df[label_col].value_counts())

    return train_df, test_df, encoders


def load_nsl_kdd_data(
    train_path: str = "data/raw/kdd/KDDTrain+.txt",
    test_path: str = "data/raw/kdd/KDDTest+.txt",
    n_features: int = 10,
    max_train_samples: int = None,
    max_test_samples: int = None,
    val_ratio: float = 0.2,
    binary: bool = True,
    random_state: int = 42,
    verbose: bool = True,
) -> Dict[str, Any]:
    """
    Load and preprocess NSL-KDD data for WMK-QSVM.

    This function performs the full preprocessing pipeline:
    1. Load raw data
    2. Encode categorical features
    3. Handle missing/infinite values
    4. Remove constant features
    5. Select top features by mutual information
    6. Min-max scale to [0, 1]
    7. Split into train/val/test

    Args:
        train_path: Path to training file
        test_path: Path to test file
        n_features: Number of features to select (= number of qubits)
        max_train_samples: Maximum training samples (None for all)
        max_test_samples: Maximum test samples (None for all)
        val_ratio: Ratio of training data to use for validation
        binary: If True, use binary classification
        random_state: Random seed
        verbose: Print progress

    Returns:
        Dictionary with:
            - X_train, X_val, X_test: Feature matrices
            - y_train, y_val, y_test: Labels
            - feature_indices: Selected feature indices
            - feature_names: Names of selected features
            - scaling_params: Min-max scaling parameters
            - preprocessing_info: Additional preprocessing info
    """
    np.random.seed(random_state)

    # Load raw data
    train_df, test_df = load_nsl_kdd_raw(train_path, test_path, verbose)

    # Preprocess
    train_df, test_df, encoders = preprocess_nsl_kdd(train_df, test_df, binary, verbose)

    # Get feature columns (exclude label columns)
    exclude_cols = ["label", "difficulty", "binary_label", "attack_category"]
    feature_cols = [c for c in train_df.columns if c not in exclude_cols]

    # Extract features and labels
    X_train_full = train_df[feature_cols].values.astype(np.float64)
    X_test_full = test_df[feature_cols].values.astype(np.float64)

    label_col = "binary_label" if binary else "attack_category"
    y_train_full = train_df[label_col].values
    y_test_full = test_df[label_col].values

    # Handle missing values
    if verbose:
        print("\n=== Cleaning Data ===")

    X_train_full, missing_mask = handle_missing_values(X_train_full)
    X_test_full = X_test_full[:, missing_mask]
    feature_cols = [feature_cols[i] for i, m in enumerate(missing_mask) if m]

    # Remove constant features
    X_train_full, const_mask = remove_constant_features(X_train_full)
    X_test_full = X_test_full[:, const_mask]
    feature_cols = [feature_cols[i] for i, m in enumerate(const_mask) if m]

    if verbose:
        print(f"  Features after cleaning: {len(feature_cols)}")

    # Sample if needed
    if max_train_samples and len(X_train_full) > max_train_samples:
        indices = np.random.choice(len(X_train_full), max_train_samples, replace=False)
        X_train_full = X_train_full[indices]
        y_train_full = y_train_full[indices]
        if verbose:
            print(f"  Sampled training data: {max_train_samples} samples")

    if max_test_samples and len(X_test_full) > max_test_samples:
        indices = np.random.choice(len(X_test_full), max_test_samples, replace=False)
        X_test_full = X_test_full[indices]
        y_test_full = y_test_full[indices]
        if verbose:
            print(f"  Sampled test data: {max_test_samples} samples")

    # Feature selection using mutual information
    if verbose:
        print(f"\n=== Feature Selection (MI) ===")
        print(f"  Selecting top {n_features} features...")

    feature_indices, mi_scores = select_features_mi(
        X_train_full, y_train_full, n_features, random_state
    )

    X_train_selected = X_train_full[:, feature_indices]
    X_test_selected = X_test_full[:, feature_indices]
    selected_feature_names = [feature_cols[i] for i in feature_indices]

    if verbose:
        print(f"  Selected features: {selected_feature_names}")

    # Min-max scaling
    if verbose:
        print(f"\n=== Scaling ===")

    X_train_scaled, X_test_scaled, scaling_params = min_max_scale(
        X_train_selected, X_test_selected, feature_range=(0, 1)
    )

    if verbose:
        print(f"  Scaled to range [0, 1]")

    # Train/validation split
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_scaled,
        y_train_full,
        test_size=val_ratio,
        stratify=y_train_full,
        random_state=random_state,
    )

    if verbose:
        print(f"\n=== Final Dataset Sizes ===")
        print(f"  Train: {X_train.shape}")
        print(f"  Validation: {X_val.shape}")
        print(f"  Test: {X_test_scaled.shape}")
        print(f"  Number of features (qubits): {n_features}")

        print(f"\n  Class distribution:")
        print(
            f"    Train - Normal: {np.sum(y_train == -1)}, Attack: {np.sum(y_train == 1)}"
        )
        print(f"    Val - Normal: {np.sum(y_val == -1)}, Attack: {np.sum(y_val == 1)}")
        print(
            f"    Test - Normal: {np.sum(y_test_full == -1)}, Attack: {np.sum(y_test_full == 1)}"
        )

    return {
        "X_train": X_train,
        "X_val": X_val,
        "X_test": X_test_scaled,
        "y_train": y_train,
        "y_val": y_val,
        "y_test": y_test_full,
        "feature_indices": feature_indices,
        "feature_names": selected_feature_names,
        "scaling_params": scaling_params,
        "encoders": encoders,
        "preprocessing_info": {
            "n_features": n_features,
            "binary": binary,
            "val_ratio": val_ratio,
            "random_state": random_state,
        },
    }
