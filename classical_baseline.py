"""Classical (non-quantum) baselines: RBF-SVM, Linear-SVM, Random Forest.

Returns result dicts shaped like `run_single_experiment`'s output so they can
be appended directly to the same results file and consumed by analysis.py.
"""

from __future__ import annotations

import time
from typing import Any, Dict, List

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.utils.class_weight import compute_class_weight


def _fit_svm(kernel: str, X_train, y_train, C: float, random_state: int) -> SVC:
    classes = np.unique(y_train)
    cw = compute_class_weight("balanced", classes=classes, y=y_train)
    model = SVC(
        kernel=kernel,
        C=C,
        gamma="scale",
        class_weight=dict(zip(classes, cw)),
        random_state=random_state,
    )
    model.fit(X_train, y_train)
    return model


def _score(model, X_test, y_test) -> Dict[str, float]:
    y_pred = model.predict(X_test)
    if hasattr(model, "decision_function"):
        y_score = model.decision_function(X_test)
    else:
        y_score = model.predict_proba(X_test)[:, 1]
    return {
        "test_f1": float(f1_score(y_test, y_pred)),
        "test_balanced_accuracy": float(balanced_accuracy_score(y_test, y_pred)),
        "test_roc_auc": float(roc_auc_score(y_test, y_score)),
    }


def run_classical_baseline(
    dataset_name: str,
    data: Dict[str, Any],
    random_state: int = 42,
    C: float = 10.0,
) -> List[Dict[str, Any]]:
    """Fit RBF-SVM, Linear-SVM, and Random Forest on `data` and return
    one flat result dict per model, matching run_single_experiment's schema.
    """
    X_train, y_train = data["X_train"], data["y_train"]
    X_test, y_test = data["X_test"], data["y_test"]

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    results = []

    for kernel_type, kernel in (("rbf_svm", "rbf"), ("linear_svm", "linear")):
        t0 = time.perf_counter()
        model = _fit_svm(kernel, X_train_s, y_train, C=C, random_state=random_state)
        train_time = time.perf_counter() - t0
        metrics = _score(model, X_test_s, y_test)
        results.append({
            "dataset": dataset_name,
            "grouping_strategy": "none",
            "kernel_type": kernel_type,
            "random_state": random_state,
            "train_time_s": float(train_time),
            **metrics,
        })

    t0 = time.perf_counter()
    rf = RandomForestClassifier(
        n_estimators=200,
        class_weight="balanced",
        random_state=random_state,
        n_jobs=-1,
    )
    rf.fit(X_train, y_train)
    train_time = time.perf_counter() - t0
    metrics = _score(rf, X_test, y_test)
    results.append({
        "dataset": dataset_name,
        "grouping_strategy": "none",
        "kernel_type": "random_forest",
        "random_state": random_state,
        "train_time_s": float(train_time),
        **metrics,
    })

    return results
