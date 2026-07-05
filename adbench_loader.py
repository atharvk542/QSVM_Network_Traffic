from __future__ import annotations

import os
from typing import Any, Dict

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler


def _find_adbench_npz(data_path: str, dataset_name: str) -> str:
    direct = os.path.join(data_path, f"{dataset_name}.npz")
    if os.path.isfile(direct):
        return direct

    for entry in os.scandir(data_path):
        if not entry.is_dir():
            continue
        for fname in os.listdir(entry.path):
            if not fname.endswith(".npz"):
                continue
            stem = fname[:-4]
            if stem == dataset_name or stem.split("_", 1)[-1] == dataset_name:
                return os.path.join(entry.path, fname)

    raise FileNotFoundError(
        f"ADBench dataset '{dataset_name}' not found under '{data_path}'"
    )


def load_adbench_data(
    data_path: str,
    dataset_name: str = "satellite",
    max_samples: int = 5000,
    val_ratio: float = 0.2,
    test_ratio: float = 0.2,
    random_state: int = 42,
    verbose: bool = True,
) -> Dict[str, Any]:
    npz_path = _find_adbench_npz(data_path, dataset_name)

    if verbose:
        print(f"=== Loading ADBench dataset: {dataset_name} ===")
        print(f"  Path: {npz_path}")

    data = np.load(npz_path)
    X = data["X"].astype(np.float64)
    y = data["y"].astype(int)

    n_features = X.shape[1]
    feature_names = [f"F{i}" for i in range(n_features)]

    if verbose:
        u, c = np.unique(y, return_counts=True)
        print(f"  Samples: {len(X)}  Features: {n_features}")
        print(f"  Class distribution: {dict(zip(u.tolist(), c.tolist()))}")

    if max_samples and len(X) > max_samples:
        rng = np.random.default_rng(random_state)
        normal_idx = np.where(y == 0)[0]
        anom_idx = np.where(y == 1)[0]
        n_normal = max_samples // 2
        n_anom = max_samples - n_normal
        sel_normal = rng.choice(normal_idx, min(n_normal, len(normal_idx)), replace=False)
        sel_anom = rng.choice(anom_idx, min(n_anom, len(anom_idx)), replace=False)
        sel_idx = np.concatenate([sel_normal, sel_anom])
        rng.shuffle(sel_idx)
        X, y = X[sel_idx], y[sel_idx]
        if verbose:
            print(f"  Subsampled to {len(X)}")

    X_trainval, X_test, y_trainval, y_test = train_test_split(
        X, y,
        test_size=test_ratio,
        stratify=y,
        random_state=random_state,
    )

    adj_val = val_ratio / (1.0 - test_ratio)
    X_train, X_val, y_train, y_val = train_test_split(
        X_trainval, y_trainval,
        test_size=adj_val,
        stratify=y_trainval,
        random_state=random_state,
    )

    scaler = MinMaxScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = np.clip(scaler.transform(X_test), 0.0, 1.0)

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
        "y_test": y_test,
        "feature_names": feature_names,
        "n_features": n_features,
    }