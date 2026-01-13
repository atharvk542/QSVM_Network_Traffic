"""
NSL-KDD Data Loading and Preprocessing Module

This module handles:
1. Loading NSL-KDD dataset (KDDTrain+.txt, KDDTest+.txt)
2. Categorical feature encoding
3. Min-Max scaling to [0,1] then [0, π]
4. Binary classification setup (Normal vs Attack)
5. Class imbalance handling
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, LabelEncoder
from imblearn.under_sampling import RandomUnderSampler
from imblearn.over_sampling import SMOTE
import os

# NSL-KDD Column Names (41 features + label + difficulty)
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

# Categorical columns that need encoding
CATEGORICAL_COLUMNS = ["protocol_type", "service", "flag"]

# Attack type categories for curriculum learning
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


def get_attack_category(label):
    """Map attack label to its category."""
    label_lower = label.lower().strip()
    for category, attacks in ATTACK_CATEGORIES.items():
        if label_lower in attacks:
            return category
    # Default to unknown attack type as 'attack'
    if label_lower != "normal":
        return "unknown_attack"
    return "normal"


def load_nsl_kdd(train_path, test_path, verbose=True):
    """
    Load NSL-KDD dataset from text files.

    Args:
        train_path: Path to KDDTrain+.txt
        test_path: Path to KDDTest+.txt
        verbose: Print progress information

    Returns:
        train_df, test_df: DataFrames with loaded data
    """
    if verbose:
        print("=== Loading NSL-KDD Dataset ===")

    # Load training data
    train_df = pd.read_csv(train_path, header=None, names=NSL_KDD_COLUMNS)
    if verbose:
        print(f"Training data: {len(train_df)} samples")

    # Load test data
    test_df = pd.read_csv(test_path, header=None, names=NSL_KDD_COLUMNS)
    if verbose:
        print(f"Test data: {len(test_df)} samples")

    return train_df, test_df


def encode_categorical_features(train_df, test_df, verbose=True):
    """
    Encode categorical features using Label Encoding.
    Fits on combined data to ensure consistent encoding.

    Args:
        train_df, test_df: DataFrames with data
        verbose: Print progress information

    Returns:
        train_df, test_df: DataFrames with encoded features
        encoders: Dictionary of fitted LabelEncoders
    """
    if verbose:
        print("\n=== Encoding Categorical Features ===")

    encoders = {}
    train_df = train_df.copy()
    test_df = test_df.copy()

    for col in CATEGORICAL_COLUMNS:
        # Fit on combined unique values
        combined_values = pd.concat([train_df[col], test_df[col]]).unique()

        encoder = LabelEncoder()
        encoder.fit(combined_values)

        train_df[col] = encoder.transform(train_df[col])
        test_df[col] = encoder.transform(test_df[col])

        encoders[col] = encoder

        if verbose:
            print(f"  {col}: {len(combined_values)} unique values")

    return train_df, test_df, encoders


def create_binary_labels(df, verbose=True):
    """
    Convert multi-class labels to binary:
    - Normal: -1
    - Attack (all types): +1

    Also adds attack_category column for curriculum learning.
    """
    df = df.copy()

    # Add attack category
    df["attack_category"] = df["label"].apply(get_attack_category)

    # Binary label: -1 for normal, +1 for attack
    df["binary_label"] = df["label"].apply(
        lambda x: -1 if x.lower().strip() == "normal" else 1
    )

    if verbose:
        print("\n=== Binary Label Distribution ===")
        print(f"  Normal (-1): {(df['binary_label'] == -1).sum()}")
        print(f"  Attack (+1): {(df['binary_label'] == 1).sum()}")
        print("\n=== Attack Category Distribution ===")
        print(df["attack_category"].value_counts().to_string())

    return df


def handle_class_imbalance(
    X, y, method="undersample", ratio=3.0, random_state=42, verbose=True
):
    """
    Handle class imbalance in training data.

    Args:
        X: Feature matrix
        y: Labels
        method: "undersample" or "smote"
        ratio: Maximum allowed imbalance ratio
        random_state: Random seed
        verbose: Print progress

    Returns:
        X_resampled, y_resampled
    """
    if verbose:
        print("\n=== Handling Class Imbalance ===")

    # Check current imbalance
    n_minority = min(np.sum(y == -1), np.sum(y == 1))
    n_majority = max(np.sum(y == -1), np.sum(y == 1))
    current_ratio = n_majority / max(n_minority, 1)

    if verbose:
        print(f"  Current ratio: {current_ratio:.2f}:1")

    if current_ratio <= ratio:
        if verbose:
            print(
                f"  Imbalance within acceptable ratio ({ratio}:1). No resampling needed."
            )
        return X, y

    if method == "undersample":
        sampler = RandomUnderSampler(
            sampling_strategy=1 / ratio, random_state=random_state
        )
    elif method == "smote":
        sampler = SMOTE(
            sampling_strategy=1 / ratio,
            random_state=random_state,
            k_neighbors=min(5, n_minority - 1),
        )
    else:
        raise ValueError(f"Unknown method: {method}")

    X_resampled, y_resampled = sampler.fit_resample(X, y)

    if verbose:
        n_new_minority = min(np.sum(y_resampled == -1), np.sum(y_resampled == 1))
        n_new_majority = max(np.sum(y_resampled == -1), np.sum(y_resampled == 1))
        new_ratio = n_new_majority / max(n_new_minority, 1)
        print(f"  After {method}: {len(y_resampled)} samples, ratio {new_ratio:.2f}:1")

    return X_resampled, y_resampled


def scale_features(X_train, X_test, scale_to_pi=True, verbose=True):
    """
    Apply Min-Max scaling to [0,1], optionally scale to [0, π].

    Args:
        X_train, X_test: Feature matrices
        scale_to_pi: If True, scale to [0, π] for quantum gates
        verbose: Print progress

    Returns:
        X_train_scaled, X_test_scaled, scaler
    """
    if verbose:
        print("\n=== Feature Scaling ===")

    scaler = MinMaxScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    if scale_to_pi:
        X_train_scaled = X_train_scaled * np.pi
        X_test_scaled = X_test_scaled * np.pi
        if verbose:
            print(f"  Scaled to [0, π]")
    else:
        if verbose:
            print(f"  Scaled to [0, 1]")

    return X_train_scaled, X_test_scaled, scaler


def remove_high_correlation_features(X, feature_names, threshold=0.95, verbose=True):
    """
    Remove highly correlated features.

    Args:
        X: Feature matrix
        feature_names: List of feature names
        threshold: Correlation threshold above which to remove
        verbose: Print progress

    Returns:
        X_reduced, selected_feature_names, selected_indices
    """
    if verbose:
        print(f"\n=== Removing High Correlation Features (threshold={threshold}) ===")

    # Compute correlation matrix
    corr_matrix = np.corrcoef(X, rowvar=False)

    # Find features to remove
    n_features = X.shape[1]
    to_remove = set()

    for i in range(n_features):
        if i in to_remove:
            continue
        for j in range(i + 1, n_features):
            if j in to_remove:
                continue
            if abs(corr_matrix[i, j]) > threshold:
                # Remove feature with higher index (arbitrary choice)
                to_remove.add(j)

    # Create mask
    selected_indices = [i for i in range(n_features) if i not in to_remove]
    X_reduced = X[:, selected_indices]
    selected_feature_names = [feature_names[i] for i in selected_indices]

    if verbose:
        print(f"  Removed {len(to_remove)} features")
        print(f"  Remaining features: {len(selected_indices)}")

    return X_reduced, selected_feature_names, selected_indices


def prepare_nsl_kdd_data(
    data_dir="data/raw/kdd",
    max_train_samples=None,
    balance_method="undersample",
    balance_ratio=3.0,
    scale_to_pi=True,
    remove_correlation=True,
    correlation_threshold=0.95,
    verbose=True,
):
    """
    Complete data preparation pipeline for NSL-KDD.

    Args:
        data_dir: Directory containing KDDTrain+.txt and KDDTest+.txt
        max_train_samples: Maximum training samples (None for all)
        balance_method: "undersample", "smote", or None
        balance_ratio: Maximum imbalance ratio
        scale_to_pi: Scale features to [0, π]
        remove_correlation: Remove highly correlated features
        correlation_threshold: Threshold for correlation removal
        verbose: Print progress

    Returns:
        Dictionary with processed data and metadata
    """
    train_path = os.path.join(data_dir, "KDDTrain+.txt")
    test_path = os.path.join(data_dir, "KDDTest+.txt")

    # Load data
    train_df, test_df = load_nsl_kdd(train_path, test_path, verbose)

    # Encode categorical features
    train_df, test_df, encoders = encode_categorical_features(
        train_df, test_df, verbose
    )

    # Create binary labels
    train_df = create_binary_labels(train_df, verbose)
    test_df = create_binary_labels(test_df, verbose)

    # Extract features (exclude label, difficulty, attack_category, binary_label)
    feature_columns = [
        c
        for c in train_df.columns
        if c not in ["label", "difficulty", "attack_category", "binary_label"]
    ]

    X_train = train_df[feature_columns].values.astype(np.float64)
    y_train = train_df["binary_label"].values
    attack_categories_train = train_df["attack_category"].values

    X_test = test_df[feature_columns].values.astype(np.float64)
    y_test = test_df["binary_label"].values
    attack_categories_test = test_df["attack_category"].values

    feature_names = feature_columns.copy()

    if verbose:
        print(f"\n=== Initial Feature Shape ===")
        print(f"  Training: {X_train.shape}")
        print(f"  Test: {X_test.shape}")

    # Remove high correlation features (before scaling)
    if remove_correlation:
        X_train, feature_names, selected_indices = remove_high_correlation_features(
            X_train, feature_names, correlation_threshold, verbose
        )
        X_test = X_test[:, selected_indices]

    # Handle class imbalance (training only)
    if balance_method:
        X_train, y_train = handle_class_imbalance(
            X_train,
            y_train,
            method=balance_method,
            ratio=balance_ratio,
            verbose=verbose,
        )
        # Note: attack_categories_train is now invalid after resampling
        attack_categories_train = None

    # Subsample if needed
    if max_train_samples and len(X_train) > max_train_samples:
        if verbose:
            print(f"\n=== Subsampling Training Data ===")
        indices = np.random.choice(len(X_train), max_train_samples, replace=False)
        X_train = X_train[indices]
        y_train = y_train[indices]
        if verbose:
            print(f"  Subsampled to {len(X_train)} samples")

    # Scale features
    X_train_scaled, X_test_scaled, scaler = scale_features(
        X_train, X_test, scale_to_pi, verbose
    )

    # Handle any NaN or Inf values
    X_train_scaled = np.nan_to_num(X_train_scaled, nan=0.0, posinf=np.pi, neginf=0.0)
    X_test_scaled = np.nan_to_num(X_test_scaled, nan=0.0, posinf=np.pi, neginf=0.0)

    if verbose:
        print(f"\n=== Final Data Summary ===")
        print(f"  Training samples: {X_train_scaled.shape[0]}")
        print(f"  Test samples: {X_test_scaled.shape[0]}")
        print(f"  Features: {X_train_scaled.shape[1]}")
        print(
            f"  Training class balance: Normal={np.sum(y_train == -1)}, Attack={np.sum(y_train == 1)}"
        )
        print(
            f"  Test class balance: Normal={np.sum(y_test == -1)}, Attack={np.sum(y_test == 1)}"
        )

    return {
        "X_train": X_train_scaled,
        "X_test": X_test_scaled,
        "y_train": y_train,
        "y_test": y_test,
        "feature_names": feature_names,
        "scaler": scaler,
        "encoders": encoders,
        "attack_categories_train": attack_categories_train,
        "attack_categories_test": attack_categories_test,
        "train_df": train_df,
        "test_df": test_df,
    }


def prepare_curriculum_data(
    train_df, feature_columns, scaler=None, scale_to_pi=True, verbose=True
):
    """
    Prepare data for curriculum learning stages.

    Stages:
    1. Normal vs DoS (easiest)
    2. Normal vs DoS + Probe
    3. Normal vs DoS + Probe + R2L
    4. Full dataset (Normal vs all attacks including U2R)

    Args:
        train_df: Training DataFrame with attack_category column
        feature_columns: List of feature column names
        scaler: Pre-fitted scaler (or None to fit new)
        scale_to_pi: Scale to [0, π]
        verbose: Print progress

    Returns:
        List of (X, y) tuples for each curriculum stage
    """
    if verbose:
        print("\n=== Preparing Curriculum Learning Data ===")

    stages = []
    stage_names = [
        ("Stage 1: Normal vs DoS", ["normal", "dos"]),
        ("Stage 2: + Probe", ["normal", "dos", "probe"]),
        ("Stage 3: + R2L", ["normal", "dos", "probe", "r2l"]),
        (
            "Stage 4: Full (+ U2R)",
            ["normal", "dos", "probe", "r2l", "u2r", "unknown_attack"],
        ),
    ]

    for stage_name, categories in stage_names:
        # Filter data for this stage
        mask = train_df["attack_category"].isin(categories)
        stage_df = train_df[mask].copy()

        X = stage_df[feature_columns].values.astype(np.float64)
        y = stage_df["binary_label"].values

        # Scale
        if scaler is None:
            from sklearn.preprocessing import MinMaxScaler

            scaler = MinMaxScaler()
            X_scaled = scaler.fit_transform(X)
        else:
            X_scaled = scaler.transform(X)

        if scale_to_pi:
            X_scaled = X_scaled * np.pi

        # Handle NaN/Inf
        X_scaled = np.nan_to_num(X_scaled, nan=0.0, posinf=np.pi, neginf=0.0)

        stages.append((X_scaled, y))

        if verbose:
            print(
                f"  {stage_name}: {len(y)} samples "
                f"(Normal={np.sum(y == -1)}, Attack={np.sum(y == 1)})"
            )

    return stages, scaler


if __name__ == "__main__":
    # Test data loading
    data = prepare_nsl_kdd_data(
        data_dir="data/raw/kdd",
        max_train_samples=5000,
        balance_method="undersample",
        balance_ratio=2.0,
        verbose=True,
    )

    print("\n" + "=" * 50)
    print("Data preparation complete!")
    print(f"X_train shape: {data['X_train'].shape}")
    print(f"X_test shape: {data['X_test'].shape}")
