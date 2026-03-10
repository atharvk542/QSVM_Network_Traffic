"""
CICIDS-2017 Data Loader for WMK-QSVM

This module handles:
- Loading CICIDS-2017 dataset from CSV files
- Preprocessing pipeline
- Feature selection
- Train/val/test splitting
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Tuple, Optional, Dict, Any, List
import glob
from sklearn.model_selection import train_test_split

from utils import (
    select_features_mi,
    remove_constant_features,
    handle_missing_values,
    min_max_scale,
)


# Feature columns for CICIDS-2017
CICIDS_FEATURE_COLUMNS = [
    "Flow Duration",
    "Total Fwd Packets",
    "Total Backward Packets",
    "Total Length of Fwd Packets",
    "Total Length of Bwd Packets",
    "Fwd Packet Length Max",
    "Fwd Packet Length Min",
    "Fwd Packet Length Mean",
    "Fwd Packet Length Std",
    "Bwd Packet Length Max",
    "Bwd Packet Length Min",
    "Bwd Packet Length Mean",
    "Bwd Packet Length Std",
    "Flow Bytes/s",
    "Flow Packets/s",
    "Flow IAT Mean",
    "Flow IAT Std",
    "Flow IAT Max",
    "Flow IAT Min",
    "Fwd IAT Total",
    "Fwd IAT Mean",
    "Fwd IAT Std",
    "Fwd IAT Max",
    "Fwd IAT Min",
    "Bwd IAT Total",
    "Bwd IAT Mean",
    "Bwd IAT Std",
    "Bwd IAT Max",
    "Bwd IAT Min",
    "Fwd PSH Flags",
    "Bwd PSH Flags",
    "Fwd URG Flags",
    "Bwd URG Flags",
    "Fwd Header Length",
    "Bwd Header Length",
    "Fwd Packets/s",
    "Bwd Packets/s",
    "Min Packet Length",
    "Max Packet Length",
    "Packet Length Mean",
    "Packet Length Std",
    "Packet Length Variance",
    "FIN Flag Count",
    "SYN Flag Count",
    "RST Flag Count",
    "PSH Flag Count",
    "ACK Flag Count",
    "URG Flag Count",
    "CWE Flag Count",
    "ECE Flag Count",
    "Down/Up Ratio",
    "Average Packet Size",
    "Avg Fwd Segment Size",
    "Avg Bwd Segment Size",
    "Fwd Header Length.1",
    "Fwd Avg Bytes/Bulk",
    "Fwd Avg Packets/Bulk",
    "Fwd Avg Bulk Rate",
    "Bwd Avg Bytes/Bulk",
    "Bwd Avg Packets/Bulk",
    "Bwd Avg Bulk Rate",
    "Subflow Fwd Packets",
    "Subflow Fwd Bytes",
    "Subflow Bwd Packets",
    "Subflow Bwd Bytes",
    "Init_Win_bytes_forward",
    "Init_Win_bytes_backward",
    "act_data_pkt_fwd",
    "min_seg_size_forward",
    "Active Mean",
    "Active Std",
    "Active Max",
    "Active Min",
    "Idle Mean",
    "Idle Std",
    "Idle Max",
    "Idle Min",
]

# Columns to exclude (identifiers and timestamps)
EXCLUDE_COLUMNS = [
    "Flow ID",
    "Source IP",
    "Src IP",
    "Source Port",
    "Src Port",
    "Destination IP",
    "Dst IP",
    "Destination Port",
    "Dst Port",
    "Timestamp",
    "Protocol",
    "Label",
]

# Attack type mapping
ATTACK_TYPES = {
    "BENIGN": "normal",
    "FTP-Patator": "brute_force",
    "SSH-Patator": "brute_force",
    "DoS slowloris": "dos",
    "DoS Slowhttptest": "dos",
    "DoS Hulk": "dos",
    "DoS GoldenEye": "dos",
    "Heartbleed": "heartbleed",
    "Web Attack – Brute Force": "web_attack",
    "Web Attack – XSS": "web_attack",
    "Web Attack – Sql Injection": "web_attack",
    "Infiltration": "infiltration",
    "Bot": "botnet",
    "PortScan": "port_scan",
    "DDoS": "ddos",
}


def load_cicids_raw(
    data_path: str,
    verbose: bool = True,
    include_source: bool = False,
) -> pd.DataFrame:
    """
    Load raw CICIDS-2017 dataset from CSV files.

    Args:
        data_path: Path pattern for CSV files (supports glob)
        verbose: Print progress

    Returns:
        Combined DataFrame
    """
    if verbose:
        print("=== Loading CICIDS-2017 Dataset ===")

    csv_files = glob.glob(data_path)

    if len(csv_files) == 0:
        raise FileNotFoundError(f"No CSV files found at {data_path}")

    if verbose:
        print(f"  Found {len(csv_files)} CSV file(s)")

    dfs = []
    for csv_file in csv_files:
        try:
            df_temp = pd.read_csv(csv_file, low_memory=False)
            # Strip whitespace from column names
            df_temp.columns = df_temp.columns.str.strip()

            if "Label" not in df_temp.columns:
                if verbose:
                    print(f"    Warning: 'Label' not found in {csv_file}, skipping")
                continue

            if include_source:
                df_temp["__source_file"] = Path(csv_file).name
            dfs.append(df_temp)
            if verbose:
                print(f"    ✓ {Path(csv_file).name}: {len(df_temp)} rows")
        except Exception as e:
            if verbose:
                print(f"    ✗ Failed to load {csv_file}: {e}")

    if len(dfs) == 0:
        raise ValueError("No valid CSV files loaded")

    df_combined = pd.concat(dfs, ignore_index=True)

    if verbose:
        print(f"\n  Combined dataset: {len(df_combined)} rows")

    return df_combined


def preprocess_cicids(
    df: pd.DataFrame, binary: bool = True, verbose: bool = True, keep_source: bool = False
) -> Tuple[pd.DataFrame, Dict]:
    """
    Preprocess CICIDS-2017 dataset.

    Args:
        df: Raw DataFrame
        binary: If True, create binary labels
        verbose: Print progress

    Returns:
        Tuple of (processed DataFrame, preprocessing info)
    """
    if verbose:
        print("\n=== Preprocessing CICIDS-2017 ===")

    # Strip whitespace from Label column
    df["Label"] = df["Label"].str.strip()

    # Get available feature columns
    available_features = [c for c in CICIDS_FEATURE_COLUMNS if c in df.columns]
    missing_features = [c for c in CICIDS_FEATURE_COLUMNS if c not in df.columns]

    if verbose and missing_features:
        print(f"  Missing features: {len(missing_features)}")

    # Select feature columns and label
    cols_to_keep = available_features + ["Label"]
    if keep_source and "__source_file" in df.columns:
        cols_to_keep.append("__source_file")
    df = df[cols_to_keep].copy()

    # Replace inf with nan
    df.replace([np.inf, -np.inf], np.nan, inplace=True)

    # Drop rows with missing values
    original_len = len(df)
    df.dropna(inplace=True)

    if verbose:
        print(f"  Rows after cleaning: {len(df)} (removed {original_len - len(df)})")

    # Create labels
    if binary:
        df["binary_label"] = df["Label"].apply(
            lambda x: -1 if "BENIGN" in str(x).upper() else 1
        )
    else:
        df["attack_category"] = df["Label"].apply(
            lambda x: ATTACK_TYPES.get(str(x).strip(), "unknown")
        )

    if verbose:
        label_col = "binary_label" if binary else "attack_category"
        print(f"\n  Class distribution:")
        print(df[label_col].value_counts())

    preprocessing_info = {
        "available_features": available_features,
        "missing_features": missing_features,
        "binary": binary,
    }

    return df, preprocessing_info


def load_cicids_data(
    data_path: str = "data/raw/cicids/*.csv",
    n_features: int = 10,
    max_samples: int = 5000,
    val_ratio: float = 0.2,
    test_ratio: float = 0.2,
    binary: bool = True,
    balance_classes: bool = True,
    stratify_attack_types: bool = False,
    attack_families: Optional[List[str]] = None,
    split_by_file: bool = False,
    test_files: Optional[List[str]] = None,
    random_state: int = 42,
    verbose: bool = True,
) -> Dict[str, Any]:
    """
    Load and preprocess CICIDS-2017 data for WMK-QSVM.

    This function performs the full preprocessing pipeline:
    1. Load raw CSV files
    2. Clean data (handle missing/infinite values)
    3. Remove constant features
    4. Select top features by mutual information
    5. Min-max scale to [0, 1]
    6. Split into train/val/test

    Args:
        data_path: Path pattern for CSV files
        n_features: Number of features to select (= number of qubits)
        max_samples: Maximum total samples to use
        val_ratio: Ratio of data for validation
        test_ratio: Ratio of data for testing
        binary: If True, use binary classification
        balance_classes: If True, balance classes in sampling
        stratify_attack_types: If True, sample equal counts per attack family (train-time)
        attack_families: List of attack families to include when stratifying
        split_by_file: If True, split train/test by source file (temporal split)
        test_files: Optional list of source file name substrings for test split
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
    df_raw = load_cicids_raw(data_path, verbose, include_source=split_by_file)

    # Preprocess
    # If stratifying by attack type, load attack categories first
    if stratify_attack_types:
        df, prep_info = preprocess_cicids(
            df_raw, binary=False, verbose=verbose, keep_source=split_by_file
        )
        if binary:
            df["binary_label"] = df["Label"].apply(
                lambda x: -1 if "BENIGN" in str(x).upper() else 1
            )
    else:
        df, prep_info = preprocess_cicids(
            df_raw, binary, verbose, keep_source=split_by_file
        )

    # Get feature columns
    label_col = "binary_label" if binary else "attack_category"
    feature_cols = [
        c for c in df.columns
        if c not in ["Label", "binary_label", "attack_category", "__source_file"]
    ]

    # Sample data
    if max_samples and len(df) > max_samples:
        if stratify_attack_types:
            # Stratified sampling by attack family + normal
            if attack_families is None:
                attack_families = ["dos", "port_scan", "web_attack", "infiltration"]
            families = ["normal"] + attack_families

            n_per_family = max_samples // len(families)
            sampled_parts = []
            short_families = []
            for fam in families:
                fam_df = df[df["attack_category"] == fam]
                if len(fam_df) == 0:
                    continue
                if len(fam_df) < n_per_family:
                    short_families.append((fam, len(fam_df)))
                sampled_parts.append(
                    fam_df.sample(min(len(fam_df), n_per_family), random_state=random_state)
                )
            if len(sampled_parts) == 0:
                df_sampled = df.sample(max_samples, random_state=random_state)
            else:
                df_sampled = pd.concat(sampled_parts, ignore_index=True)
                if len(df_sampled) < max_samples:
                    deficit = max_samples - len(df_sampled)
                    remaining = df.drop(df_sampled.index, errors="ignore")
                    if len(remaining) > 0:
                        extra = remaining.sample(min(deficit, len(remaining)), random_state=random_state)
                        df_sampled = pd.concat([df_sampled, extra], ignore_index=True)
                df_sampled = df_sampled.sample(len(df_sampled), random_state=random_state).reset_index(drop=True)

            if verbose:
                print("\n  Stratified sampling by attack family:")
                print(df_sampled["attack_category"].value_counts())
                if short_families:
                    print("  Warning: some families had fewer rows than target:")
                    for fam, count in short_families:
                        print(f"    {fam}: {count} rows (target {n_per_family})")
        elif balance_classes:
            # Stratified sampling by label
            n_per_class = max_samples // df[label_col].nunique()
            df_sampled = (
                df.groupby(label_col, group_keys=False)
                .apply(
                    lambda x: x.sample(
                        min(len(x), n_per_class), random_state=random_state
                    )
                )
                .reset_index(drop=True)
            )
        else:
            df_sampled = df.sample(max_samples, random_state=random_state)

        if verbose:
            print(f"\n  Sampled to {len(df_sampled)} samples")
    else:
        df_sampled = df

    # Extract features and labels
    X_full = df_sampled[feature_cols].values.astype(np.float64)
    y_full = df_sampled[label_col].values

    # Handle any remaining missing values
    X_full, missing_mask = handle_missing_values(X_full)
    feature_cols = [feature_cols[i] for i, m in enumerate(missing_mask) if m]

    # Remove constant features
    X_full, const_mask = remove_constant_features(X_full)
    feature_cols = [feature_cols[i] for i, m in enumerate(const_mask) if m]

    if verbose:
        print(f"  Features after cleaning: {len(feature_cols)}")

    # Train/test split first (to keep test set separate)
    if split_by_file and "__source_file" in df_sampled.columns:
        if test_files is None:
            test_files = ["Friday"]
        test_mask = df_sampled["__source_file"].apply(
            lambda x: any(t in str(x) for t in test_files)
        ).values
        if not np.any(test_mask) or np.all(test_mask):
            if verbose:
                print("\n  Warning: file-based split failed, falling back to random split")
            X_trainval, X_test, y_trainval, y_test = train_test_split(
                X_full, y_full, test_size=test_ratio, stratify=y_full, random_state=random_state
            )
        else:
            X_trainval = X_full[~test_mask]
            y_trainval = y_full[~test_mask]
            X_test = X_full[test_mask]
            y_test = y_full[test_mask]
            if verbose:
                train_files = df_sampled.loc[~test_mask, "__source_file"].unique()
                test_files_used = df_sampled.loc[test_mask, "__source_file"].unique()
                print("\n  File-based split:")
                print(f"    Train files: {len(train_files)}")
                print(f"    Test files: {len(test_files_used)}")
    else:
        X_trainval, X_test, y_trainval, y_test = train_test_split(
            X_full, y_full, test_size=test_ratio, stratify=y_full, random_state=random_state
        )

    # Feature selection using mutual information (on train+val only)
    if n_features is None or n_features >= X_trainval.shape[1]:
        feature_indices = np.arange(X_trainval.shape[1])
        mi_scores = None
        X_trainval_selected = X_trainval
        X_test_selected = X_test
        selected_feature_names = feature_cols
        if verbose:
            print(f"\n=== Feature Selection (MI) ===")
            print("  Using all available features")
    else:
        if verbose:
            print(f"\n=== Feature Selection (MI) ===")
            print(f"  Selecting top {n_features} features...")

        feature_indices, mi_scores = select_features_mi(
            X_trainval, y_trainval, n_features, random_state
        )

        X_trainval_selected = X_trainval[:, feature_indices]
        X_test_selected = X_test[:, feature_indices]
        selected_feature_names = [feature_cols[i] for i in feature_indices]

    if verbose:
        print(f"  Selected features: {selected_feature_names[:5]}...")  # Show first 5

    # Min-max scaling
    if verbose:
        print(f"\n=== Scaling ===")

    X_trainval_scaled, X_test_scaled, scaling_params = min_max_scale(
        X_trainval_selected, X_test_selected, feature_range=(0, 1)
    )

    if verbose:
        print(f"  Scaled to range [0, 1]")

    # Train/validation split
    adjusted_val_ratio = val_ratio / (1 - test_ratio)
    X_train, X_val, y_train, y_val = train_test_split(
        X_trainval_scaled,
        y_trainval,
        test_size=adjusted_val_ratio,
        stratify=y_trainval,
        random_state=random_state,
    )

    if verbose:
        print(f"\n=== Final Dataset Sizes ===")
        print(f"  Train: {X_train.shape}")
        print(f"  Validation: {X_val.shape}")
        print(f"  Test: {X_test_scaled.shape}")
        print(f"  Number of features (qubits): {n_features}")

        print(f"\n  Class distribution:")
        if binary:
            print(
                f"    Train - Normal: {np.sum(y_train == -1)}, Attack: {np.sum(y_train == 1)}"
            )
            print(
                f"    Val - Normal: {np.sum(y_val == -1)}, Attack: {np.sum(y_val == 1)}"
            )
            print(
                f"    Test - Normal: {np.sum(y_test == -1)}, Attack: {np.sum(y_test == 1)}"
            )

    return {
        "X_train": X_train,
        "X_val": X_val,
        "X_test": X_test_scaled,
        "y_train": y_train,
        "y_val": y_val,
        "y_test": y_test,
        "feature_indices": feature_indices,
        "feature_names": selected_feature_names,
        "scaling_params": scaling_params,
        "preprocessing_info": {
            **prep_info,
            "n_features": n_features,
            "max_samples": max_samples,
            "val_ratio": val_ratio,
            "test_ratio": test_ratio,
            "random_state": random_state,
        },
    }