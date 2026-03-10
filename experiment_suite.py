import argparse
import time
from typing import Dict, List, Tuple

import numpy as np
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.utils.class_weight import compute_class_weight
from scipy.stats import ttest_rel

from cicids_loader import load_cicids_data
from utils import select_features_mi
from ensemble_qsvm_improved import (
    EnsembleQSVM,
    GroupQSVM,
    ZZFeatureMapQulacs,
    get_cicids_feature_groups,
)
from qcnn_cicids import QCNNClassifier


def _timer():
    return time.perf_counter()


def _compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    return {
        "f1": f1_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred),
        "recall": recall_score(y_true, y_pred),
    }


def _measure_inference_time(predict_fn, X: np.ndarray) -> float:
    start = _timer()
    _ = predict_fn(X)
    elapsed = _timer() - start
    return elapsed / max(len(X), 1)


def load_dataset(
    max_samples: int = 2000,
    random_state: int = 42,
    attack_families: List[str] = None,
    stratify_attack_types: bool = True,
    n_features: int = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[str]]:
    data = load_cicids_data(
        data_path="data/raw/cicids/*.csv",
        n_features=n_features,
        max_samples=max_samples,
        test_ratio=0.2,
        stratify_attack_types=stratify_attack_types,
        attack_families=attack_families,
        random_state=random_state,
        verbose=False,
    )

    X_train = data["X_train"]
    X_val = data["X_val"]
    X_test = data["X_test"]
    y_train = (data["y_train"] == 1).astype(int)
    y_val = (data["y_val"] == 1).astype(int)
    y_test = (data["y_test"] == 1).astype(int)
    feature_names = data.get("feature_names", [])

    return X_train, X_val, X_test, y_train, y_val, y_test, feature_names


def run_random_forest(X_train, y_train, X_test, y_test) -> Dict[str, float]:
    start = _timer()
    rf = RandomForestClassifier(
        n_estimators=200,
        max_depth=20,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
    rf.fit(X_train, y_train)
    train_time = _timer() - start

    infer_time = _measure_inference_time(rf.predict, X_test)
    y_pred = rf.predict(X_test)

    metrics = _compute_metrics(y_test, y_pred)
    metrics.update({"train_time": train_time, "infer_time": infer_time})
    return metrics


def run_gradient_boosting(X_train, y_train, X_test, y_test) -> Dict[str, float]:
    classes = np.unique(y_train)
    class_weights = compute_class_weight("balanced", classes=classes, y=y_train)
    class_weight_dict = dict(zip(classes, class_weights))
    sample_weights = np.array([class_weight_dict[label] for label in y_train])

    start = _timer()
    gb = GradientBoostingClassifier(
        n_estimators=200,
        max_depth=5,
        learning_rate=0.1,
        random_state=42,
    )
    gb.fit(X_train, y_train, sample_weight=sample_weights)
    train_time = _timer() - start

    infer_time = _measure_inference_time(gb.predict, X_test)
    y_pred = gb.predict(X_test)

    metrics = _compute_metrics(y_test, y_pred)
    metrics.update({"train_time": train_time, "infer_time": infer_time})
    return metrics


def run_qcnn(
    X_train, y_train, X_val, y_val, X_test, y_test,
    n_qubits: int = 16, n_epochs: int = 50, batch_size: int = 32,
    learning_rate: float = 0.01, patience: int = 10,
) -> Dict[str, float]:
    """Train a real QCNN and return metrics."""
    # The QCNN expects exactly n_qubits features.
    # If data has more features, select top-n via MI.
    n_feat = X_train.shape[1]
    if n_feat > n_qubits:
        from utils import select_features_mi
        idx, _ = select_features_mi(X_train, y_train, n_qubits, random_state=42)
        X_train = X_train[:, idx]
        X_val   = X_val[:, idx]
        X_test  = X_test[:, idx]
    elif n_feat < n_qubits:
        n_qubits = 2 ** int(np.ceil(np.log2(n_feat)))  # next power of 2
        X_train = X_train[:, :n_qubits]
        X_val   = X_val[:, :n_qubits]
        X_test  = X_test[:, :n_qubits]

    # Scale features to [0, 2π] for angle encoding
    X_train_enc = X_train * 2 * np.pi
    X_val_enc   = X_val   * 2 * np.pi
    X_test_enc  = X_test  * 2 * np.pi

    qcnn = QCNNClassifier(
        n_qubits=n_qubits,
        learning_rate=learning_rate,
        n_epochs=n_epochs,
        batch_size=batch_size,
        patience=patience,
        random_state=42,
        verbose=False,
    )

    start = _timer()
    qcnn.fit(X_train_enc, y_train, X_val_enc, y_val)
    train_time = _timer() - start

    # Tune threshold on validation set
    qcnn.tune_threshold(X_val_enc, y_val)

    infer_time = _measure_inference_time(lambda X: qcnn.predict(X), X_test_enc)
    y_pred = qcnn.predict(X_test_enc)

    metrics = _compute_metrics(y_test, y_pred)
    metrics.update({"train_time": train_time, "infer_time": infer_time})
    return metrics


def run_single_qsvm(X_train, y_train, X_test, y_test, n_jobs: int = -1) -> Dict[str, float]:
    X_trainval = X_train
    y_trainval = y_train

    feature_indices, _ = select_features_mi(X_trainval, y_trainval, 8, random_state=42)
    feature_map = ZZFeatureMapQulacs(n_qubits=8, reps=2, entanglement="linear")
    qsvm = GroupQSVM(feature_indices.tolist(), feature_map, C=1.0)

    start = _timer()
    qsvm.fit(X_trainval, y_trainval, n_jobs=n_jobs)
    train_time = _timer() - start

    infer_time = _measure_inference_time(lambda X: qsvm.predict(X, n_jobs=n_jobs), X_test)
    y_pred = qsvm.predict(X_test, n_jobs=n_jobs)

    metrics = _compute_metrics(y_test, y_pred)
    metrics.update({"train_time": train_time, "infer_time": infer_time})
    return metrics


def run_ensemble(
    X_train,
    y_train,
    X_val,
    y_val,
    X_test,
    y_test,
    feature_names,
    config: Dict,
    n_jobs: int = -1,
) -> Dict[str, float]:
    feature_groups = config["feature_groups"]
    ensemble = EnsembleQSVM(
        feature_groups,
        C=config.get("C", 1.0),
        beta=config.get("beta", 0.90),
        fp_weight=config.get("fp_weight", 1.0),
        threshold_range=config.get("threshold_range", (0.48, 0.68)),
        use_group_weights=config.get("use_group_weights", True),
        meta_classifier_type=config.get("meta_classifier_type", "gboost"),
        weight_temperature=config.get("weight_temperature", 4.0),
    )

    start = _timer()
    ensemble.fit(X_train, y_train, X_val, y_val, n_jobs=n_jobs)
    train_time = _timer() - start

    infer_time = _measure_inference_time(lambda X: ensemble.predict(X, n_jobs=n_jobs), X_test)
    results = ensemble.score(X_test, y_test, n_jobs=n_jobs)
    results.update({"train_time": train_time, "infer_time": infer_time})
    return results


def build_groups(feature_names: List[str]) -> List[Dict]:
    return get_cicids_feature_groups(feature_names)


def build_groups_extended(feature_names: List[str]) -> List[Dict]:
    feature_map = {name: i for i, name in enumerate(feature_names)}

    def get_feature_idx(keyword):
        for name, idx in feature_map.items():
            if keyword.lower() in name.lower():
                return idx
        return None

    def get_features_by_keywords(keywords):
        indices = []
        for kw in keywords:
            idx = get_feature_idx(kw)
            if idx is not None and idx not in indices:
                indices.append(idx)
        return indices

    groups = build_groups(feature_names)

    timing_features = get_features_by_keywords([
        "Flow Duration",
        "Flow IAT Mean",
        "Flow IAT Std",
        "Flow IAT Max",
        "Flow IAT Min",
        "Fwd IAT Total",
    ])
    if len(timing_features) >= 5:
        groups.append({
            "name": "Flow Timing",
            "features": timing_features[:6],
            "feature_map": "zz",
            "reps": 2,
            "entanglement": "linear",
        })

    dir_b_features = get_features_by_keywords([
        "Subflow Fwd Bytes",
        "Subflow Bwd Bytes",
        "Subflow Fwd Packets",
        "Subflow Bwd Packets",
        "Fwd Packets/s",
        "Bwd Packets/s",
    ])
    if len(dir_b_features) >= 5:
        groups.append({
            "name": "Directionality B",
            "features": dir_b_features[:6],
            "feature_map": "pauli",
            "reps": 3,
        })

    flags_b_features = get_features_by_keywords([
        "RST Flag Count",
        "PSH Flag Count",
        "URG Flag Count",
        "ECE Flag Count",
        "CWE Flag Count",
        "FIN Flag Count",
    ])
    if len(flags_b_features) >= 5:
        groups.append({
            "name": "TCP Flags B",
            "features": flags_b_features[:6],
            "feature_map": "zz",
            "reps": 2,
            "entanglement": "linear",
        })

    return groups


def filter_groups(feature_groups: List[Dict], keep_names: List[str]) -> List[Dict]:
    return [g for g in feature_groups if g["name"] in keep_names]


def run_experiment_1(max_samples: int = 2000, n_jobs: int = -1) -> Dict[str, Dict]:
    X_train, X_val, X_test, y_train, y_val, y_test, feature_names = load_dataset(
        max_samples=max_samples,
        random_state=42,
        attack_families=["dos", "port_scan", "web_attack", "infiltration"],
        stratify_attack_types=True,
        n_features=None,
    )

    X_trainval = np.vstack([X_train, X_val])
    y_trainval = np.concatenate([y_train, y_val])

    results = {}
    results["Random Forest"] = run_random_forest(X_trainval, y_trainval, X_test, y_test)
    results["Gradient Boosting"] = run_gradient_boosting(X_trainval, y_trainval, X_test, y_test)
    results["Single QSVM"] = run_single_qsvm(X_trainval, y_trainval, X_test, y_test, n_jobs=n_jobs)
    results["QCNN"] = run_qcnn(
        X_train, y_train, X_val, y_val, X_test, y_test,
        n_qubits=16, n_epochs=50, batch_size=32, patience=10,
    )

    base_groups = build_groups(feature_names)
    ensemble_config = {
        "feature_groups": base_groups,
        "C": 1.0,
        "beta": 0.90,
        "fp_weight": 1.0,
        "threshold_range": (0.48, 0.68),
        "use_group_weights": True,
        "meta_classifier_type": "gboost",
    }
    results["Ensemble QSVM"] = run_ensemble(
        X_train, y_train, X_val, y_val, X_test, y_test, feature_names, ensemble_config, n_jobs=n_jobs
    )

    return results


def run_experiment_2(max_samples: int = 2000, n_jobs: int = -1) -> Dict[str, Dict]:
    X_train, X_val, X_test, y_train, y_val, y_test, feature_names = load_dataset(
        max_samples=max_samples,
        random_state=42,
        attack_families=["dos", "port_scan", "web_attack", "infiltration"],
        stratify_attack_types=True,
        n_features=None,
    )

    base_groups = build_groups(feature_names)
    extended_groups = build_groups_extended(feature_names)

    results = {}

    full_config = {
        "feature_groups": base_groups,
        "C": 1.0,
        "beta": 0.90,
        "fp_weight": 1.0,
        "threshold_range": (0.48, 0.68),
        "use_group_weights": True,
        "meta_classifier_type": "gboost",
    }
    results["Full system"] = run_ensemble(
        X_train, y_train, X_val, y_val, X_test, y_test, feature_names, full_config, n_jobs=n_jobs
    )

    no_weights = {**full_config, "use_group_weights": False}
    results["No weighted groups"] = run_ensemble(
        X_train, y_train, X_val, y_val, X_test, y_test, feature_names, no_weights, n_jobs=n_jobs
    )

    no_iat_groups = [g for g in base_groups if g["name"] != "IAT Statistics"]
    no_iat = {**full_config, "feature_groups": no_iat_groups}
    results["No IAT group"] = run_ensemble(
        X_train, y_train, X_val, y_val, X_test, y_test, feature_names, no_iat, n_jobs=n_jobs
    )

    simple_meta = {**full_config, "meta_classifier_type": "logreg"}
    results["Simple meta-classifier"] = run_ensemble(
        X_train, y_train, X_val, y_val, X_test, y_test, feature_names, simple_meta, n_jobs=n_jobs
    )

    only_two = filter_groups(base_groups, ["Packet Volume A", "TCP Flags A"])
    only_two_cfg = {**full_config, "feature_groups": only_two}
    results["Only 2 groups"] = run_ensemble(
        X_train, y_train, X_val, y_val, X_test, y_test, feature_names, only_two_cfg, n_jobs=n_jobs
    )

    all_six = {**full_config, "feature_groups": extended_groups}
    results["All 6 groups"] = run_ensemble(
        X_train, y_train, X_val, y_val, X_test, y_test, feature_names, all_six, n_jobs=n_jobs
    )

    return results


def run_experiment_3(max_samples_list: List[int], n_jobs: int = -1) -> Dict[int, Dict]:
    results = {}
    for max_samples in max_samples_list:
        X_train, X_val, X_test, y_train, y_val, y_test, feature_names = load_dataset(
            max_samples=max_samples,
            random_state=42,
            attack_families=["dos", "port_scan", "web_attack", "infiltration"],
            stratify_attack_types=True,
            n_features=None,
        )
        base_groups = build_groups(feature_names)
        config = {
            "feature_groups": base_groups,
            "C": 1.0,
            "beta": 0.90,
            "fp_weight": 1.0,
            "threshold_range": (0.48, 0.68),
            "use_group_weights": True,
            "meta_classifier_type": "gboost",
        }
        results[max_samples] = run_ensemble(
            X_train, y_train, X_val, y_val, X_test, y_test, feature_names, config, n_jobs=n_jobs
        )
    return results


def run_experiment_4(C_values: List[float], beta_values: List[float], n_jobs: int = -1) -> Dict[str, Dict]:
    results = {"C": {}, "beta": {}}

    X_train, X_val, X_test, y_train, y_val, y_test, feature_names = load_dataset(
        max_samples=2000,
        random_state=42,
        attack_families=["dos", "port_scan", "web_attack", "infiltration"],
        stratify_attack_types=True,
        n_features=None,
    )
    base_groups = build_groups(feature_names)

    for c in C_values:
        cfg = {
            "feature_groups": base_groups,
            "C": c,
            "beta": 0.90,
            "fp_weight": 1.0,
            "threshold_range": (0.48, 0.68),
            "use_group_weights": True,
            "meta_classifier_type": "gboost",
        }
        results["C"][c] = run_ensemble(
            X_train, y_train, X_val, y_val, X_test, y_test, feature_names, cfg, n_jobs=n_jobs
        )

    for beta in beta_values:
        cfg = {
            "feature_groups": base_groups,
            "C": 1.0,
            "beta": beta,
            "fp_weight": 1.0,
            "threshold_range": (0.48, 0.68),
            "use_group_weights": True,
            "meta_classifier_type": "gboost",
        }
        results["beta"][beta] = run_ensemble(
            X_train, y_train, X_val, y_val, X_test, y_test, feature_names, cfg, n_jobs=n_jobs
        )

    return results


def run_experiment_6(n_jobs: int = -1) -> Dict[str, Dict]:
    families = ["dos", "port_scan", "web_attack", "infiltration"]
    results = {}

    for fam in families:
        X_train, X_val, X_test, y_train, y_val, y_test, feature_names = load_dataset(
            max_samples=2000,
            random_state=42,
            attack_families=[fam],
            stratify_attack_types=True,
            n_features=None,
        )
        base_groups = build_groups(feature_names)
        cfg = {
            "feature_groups": base_groups,
            "C": 1.0,
            "beta": 0.90,
            "fp_weight": 1.0,
            "threshold_range": (0.48, 0.68),
            "use_group_weights": True,
            "meta_classifier_type": "gboost",
        }
        results[fam] = run_ensemble(
            X_train, y_train, X_val, y_val, X_test, y_test, feature_names, cfg, n_jobs=n_jobs
        )

    all_attacks = load_dataset(
        max_samples=2000,
        random_state=42,
        attack_families=["dos", "port_scan", "web_attack", "infiltration"],
        stratify_attack_types=True,
        n_features=None,
    )
    X_train, X_val, X_test, y_train, y_val, y_test, feature_names = all_attacks
    base_groups = build_groups(feature_names)
    cfg = {
        "feature_groups": base_groups,
        "C": 1.0,
        "beta": 0.90,
        "fp_weight": 1.0,
        "threshold_range": (0.48, 0.68),
        "use_group_weights": True,
        "meta_classifier_type": "gboost",
    }
    results["all_attacks"] = run_ensemble(
        X_train, y_train, X_val, y_val, X_test, y_test, feature_names, cfg, n_jobs=n_jobs
    )

    return results


def run_experiment_10(seeds: List[int], n_jobs: int = -1) -> Dict[str, Dict]:
    ensemble_scores = []
    baseline_scores = []

    for seed in seeds:
        X_train, X_val, X_test, y_train, y_val, y_test, feature_names = load_dataset(
            max_samples=2000,
            random_state=seed,
            attack_families=["dos", "port_scan", "web_attack", "infiltration"],
            stratify_attack_types=True,
            n_features=None,
        )
        base_groups = build_groups(feature_names)
        cfg = {
            "feature_groups": base_groups,
            "C": 1.0,
            "beta": 0.90,
            "fp_weight": 1.0,
            "threshold_range": (0.48, 0.68),
            "use_group_weights": True,
            "meta_classifier_type": "gboost",
        }
        ensemble_results = run_ensemble(
            X_train, y_train, X_val, y_val, X_test, y_test, feature_names, cfg, n_jobs=n_jobs
        )
        ensemble_scores.append(ensemble_results["f1"])

        X_trainval = np.vstack([X_train, X_val])
        y_trainval = np.concatenate([y_train, y_val])
        baseline_results = run_single_qsvm(X_trainval, y_trainval, X_test, y_test, n_jobs=n_jobs)
        baseline_scores.append(baseline_results["f1"])

    ensemble_scores = np.array(ensemble_scores)
    baseline_scores = np.array(baseline_scores)

    t_stat, p_val = ttest_rel(ensemble_scores, baseline_scores)

    return {
        "ensemble": {
            "mean": float(np.mean(ensemble_scores)),
            "std": float(np.std(ensemble_scores)),
        },
        "baseline_single_qsvm": {
            "mean": float(np.mean(baseline_scores)),
            "std": float(np.std(baseline_scores)),
        },
        "p_value": float(p_val),
    }


def run_diagnostics(sample_sizes: List[int], n_jobs: int = -1) -> None:
    for max_samples in sample_sizes:
        print("\n" + "=" * 60)
        print(f"DIAGNOSING {max_samples} SAMPLES")
        print("=" * 60)

        data = load_cicids_data(
            max_samples=max_samples,
            random_state=42,
            stratify_attack_types=True,
            attack_families=["dos", "port_scan", "web_attack", "infiltration"],
            n_features=None,
            verbose=False,
        )

        y_train = data["y_train"]
        y_test = data["y_test"]

        train_attack_pct = np.mean(y_train == 1) * 100
        test_attack_pct = np.mean(y_test == 1) * 100

        print(f"Train: {len(y_train)} ({train_attack_pct:.1f}% attack)")
        print(f"Test: {len(y_test)} ({test_attack_pct:.1f}% attack)")
        print(f"Imbalance gap: {abs(train_attack_pct - test_attack_pct):.2f}%")

        feature_groups = get_cicids_feature_groups(data["feature_names"])
        print(f"Groups created: {len(feature_groups)}")
        for g in feature_groups:
            preview = g["features"][:3]
            print(f"  - {g['name']}: {preview}... ({len(g['features'])} total)")

        X_train, X_val, X_test = data["X_train"], data["X_val"], data["X_test"]
        y_train_bin = (data["y_train"] == 1).astype(int)
        y_val_bin = (data["y_val"] == 1).astype(int)
        y_test_bin = (data["y_test"] == 1).astype(int)

        config = {
            "feature_groups": feature_groups,
            "C": 1.0,
            "beta": 0.90,
            "fp_weight": 1.0,
            "threshold_range": (0.48, 0.68),
            "use_group_weights": True,
            "meta_classifier_type": "gboost",
        }
        ensemble = EnsembleQSVM(**config)
        ensemble.fit(X_train, y_train_bin, X_val, y_val_bin, n_jobs=n_jobs)

        ensemble.optimal_threshold = 0.5
        fixed_results = ensemble.score(X_test, y_test_bin, n_jobs=n_jobs)
        print(f"Fixed threshold F1: {fixed_results['f1']:.4f}")


def main():
    parser = argparse.ArgumentParser(description="Experiment suite for Ensemble QSVM")
    parser.add_argument(
        "--suite",
        choices=["must", "recommended", "all", "diagnostic"],
        default="must",
        help="Which experiment suite to run",
    )
    args = parser.parse_args()

    if args.suite in ["must", "all"]:
        print("\n=== Experiment 1: Baseline Comparisons ===")
        print(run_experiment_1())
        print("\n=== Experiment 2: Ablations ===")
        print(run_experiment_2())
        print("\n=== Experiment 10: Statistical Significance ===")
        print(run_experiment_10(list(range(42, 52))))

    if args.suite in ["recommended", "all"]:
        print("\n=== Experiment 3: Sample Size Scaling ===")
        print(run_experiment_3([500, 1000, 2000, 3000, 5000]))
        print("\n=== Experiment 4: Hyperparameter Sensitivity ===")
        print(run_experiment_4([0.1, 0.5, 1.0, 2.0, 5.0, 10.0], [0.80, 0.85, 0.90, 0.95, 1.00]))
        print("\n=== Experiment 6: Attack Type Breakdown ===")
        print(run_experiment_6())

    if args.suite == "diagnostic":
        run_diagnostics([500, 1000, 2000, 5000])


if __name__ == "__main__":
    main()
