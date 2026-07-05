"""Experiment harness: dataset routing, grid runner, result serialization."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

# from cicids_loader import load_cicids_data
from unsw_loader import load_unsw_data
from adbench_loader import load_adbench_data
from nsl_kdd_loader import load_nsl_kdd_data
from grouping import (
    compute_conditional_mi_matrix,
    compute_within_group_cmi,
    get_conditional_mi_groups,
    get_correlation_groups,
    get_feature_groups,
    get_mi_feature_groups,
    get_random_groups,
)
from qsvm_model import FidelityKernelQSVM, ProjectedKernelQSVM
import warnings

warnings.filterwarnings("ignore")

SAMPLE_SIZES = [100, 200, 500, 1000, 2000, 5000]


def compute_group_params(n_features: int, target_group_size: int = 6) -> Tuple[int, int]:
    """
    Returns (n_groups, group_size) such that groups are as large as possible
    without exceeding target_group_size and every group has at least 4 qubits.
    """
    if n_features < 4:
        raise ValueError(
            f"Dataset has only {n_features} features — too few for a meaningful quantum kernel."
        )
    group_size = min(target_group_size, n_features)
    n_groups = n_features // group_size
    if group_size < 4:
        group_size = n_features
        n_groups = 1
    return n_groups, group_size


def load_dataset(
    name: str,
    data_path: str,
    max_samples: int = 5000,
    random_state: int = 42,
) -> Dict[str, Any]:
    """
    Route to the correct loader and return a standard dict.

    All labels are remapped to binary {0=normal, 1=attack} here.
    The standard dict keys: X_train, X_val, X_test, y_train, y_val, y_test,
    feature_names, n_features.
    """
    if name == "cicids":
        raw = load_cicids_data(
            data_path=data_path,
            n_features=None,
            max_samples=max_samples,
            stratify_attack_types=True,
            attack_families=["dos", "port_scan"],
            split_by_file=False,
            random_state=random_state,
            verbose=False,
        )
        # cicids_loader returns {-1, 1} — remap to {0, 1}
        data = {
            "X_train": raw["X_train"],
            "X_val": raw["X_val"],
            "X_test": raw["X_test"],
            "y_train": (raw["y_train"] == 1).astype(int),
            "y_val": (raw["y_val"] == 1).astype(int),
            "y_test": (raw["y_test"] == 1).astype(int),
            "feature_names": raw["feature_names"],
            "n_features": raw["X_train"].shape[1],
        }

    elif name == "unsw":
        raw = load_unsw_data(
            data_path=data_path,
            max_samples=max_samples,
            random_state=random_state,
            verbose=False,
        )
        data = {**raw, "n_features": raw["X_train"].shape[1]}

    elif name == "satellite":
        raw = load_adbench_data(
            data_path=data_path,
            dataset_name="satellite",
            max_samples=max_samples,
            random_state=random_state,
            verbose=False,
        )
        data = {**raw, "n_features": raw["X_train"].shape[1]}
    elif name in ("cardio", "pendigits", "mammography", "thyroid"):
        raw = load_adbench_data(
            data_path=data_path,
            dataset_name=name,
            max_samples=max_samples,
            random_state=random_state,
            verbose=False,
        )
        data = {**raw, "n_features": raw["X_train"].shape[1]}
    elif name == "nsl-kdd":
        raw = load_nsl_kdd_data(
            max_samples=max_samples,
            random_state=random_state,
            verbose=False
        )
        data = {**raw, "n_features": raw["X_train"].shape[1]}
    else:
        raise ValueError(f"Unknown dataset: {name!r}")

    return data


def run_single_experiment(
    dataset_name: str,
    grouping_strategy: str,
    data: Dict[str, Any],
    config: Dict[str, Any],
    random_state: int,
    kernel_type: str = "fidelity",
    use_kta: bool = True,
    observable_set: str = "ZZZ_adj",
) -> Dict[str, Any]:
    """
    Run one (dataset, strategy, seed) cell and return a flat result dict.

    The CMI matrix is always computed — for non-CMI strategies it is computed as
    a pure diagnostic so every group gets a group_cmi_score and can appear in the
    scatter plot.
    """
    X_train = data["X_train"]
    y_train = data["y_train"]
    X_val = data["X_val"]
    y_val = data["y_val"]
    X_test = data["X_test"]
    y_test = data["y_test"]
    feature_names = data["feature_names"]
    n_features = data["X_train"].shape[1]
    n_groups, group_size = compute_group_params(n_features, target_group_size=6)

    cmi_matrix: np.ndarray = None

    if grouping_strategy == "conditional_mi":
        groups, cmi_matrix = get_conditional_mi_groups(
            X_train, y_train, n_groups=n_groups, group_size=group_size
        )
    elif grouping_strategy == "conditional_mi_mst":
        groups, cmi_matrix = get_conditional_mi_groups(
            X_train, y_train, n_groups=n_groups, group_size=group_size, use_mst=True
        )
    elif grouping_strategy == "correlation":
        groups = get_correlation_groups(X_train, n_groups=n_groups, group_size=group_size)
        cmi_matrix = compute_conditional_mi_matrix(X_train, y_train)
    elif grouping_strategy == "marginal_mi":
        groups = get_mi_feature_groups(X_train, y_train)
        cmi_matrix = compute_conditional_mi_matrix(X_train, y_train)
    elif grouping_strategy == "semantic":
        groups = get_feature_groups(feature_names)
        cmi_matrix = compute_conditional_mi_matrix(X_train, y_train)
    elif grouping_strategy == "random":
        groups = get_random_groups(n_features, group_size=group_size, seed=random_state)
        cmi_matrix = compute_conditional_mi_matrix(X_train, y_train)
    else:
        raise ValueError(f"Unknown grouping_strategy: {grouping_strategy!r}")

    entanglement_type = "mst" if grouping_strategy == "conditional_mi_mst" else "circular"

    # Guard: at very small n, landmark count may exceed training size
    n_landmarks = min(config["n_landmarks"], len(X_train))

    if kernel_type == "projected":
        model = ProjectedKernelQSVM(
            feature_groups=groups,
            C=config["C"],
            kta_n_landmarks=n_landmarks,
            kta_n_iter=config["n_iter"],
            kta_lr=config["lr"],
            kta_epsilon=config["epsilon"],
            kta_momentum=config["momentum"],
            use_kta=True,
            observable_set=observable_set,
            n_jobs=-1,
            random_state=random_state,
            verbose=True,
        )
    elif kernel_type == "projected_nokta":
        model = ProjectedKernelQSVM(
            feature_groups=groups,
            C=config["C"],
            kta_n_landmarks=n_landmarks,
            kta_n_iter=config["n_iter"],
            kta_lr=config["lr"],
            kta_epsilon=config["epsilon"],
            kta_momentum=config["momentum"],
            use_kta=False,
            observable_set=observable_set,
            n_jobs=-1,
            random_state=random_state,
            verbose=True,
        )
    else:  # fidelity — existing behavior
        model = FidelityKernelQSVM(
            feature_groups=groups,
            C=config["C"],
            kta_n_landmarks=n_landmarks,
            kta_n_iter=config["n_iter"],
            kta_lr=config["lr"],
            kta_epsilon=config["epsilon"],
            kta_momentum=config["momentum"],
            use_kta=use_kta,
            n_jobs=-1,
            random_state=random_state,
            verbose=True,
        )

    # Compute per-group concentration scores (off-diagonal kernel variance)
    # Uses first 200 samples and raw (unoptimized) circuit
    from qsvm_kernel import fidelity_kernel_from_statevectors

    concentration_scores = []
    for g_cfg in groups:
        from qsvm_kernel import DataReuploadingMap, GroupPreprocessor

        prep_tmp = GroupPreprocessor(g_cfg["features"])
        X_tmp = prep_tmp.fit_transform(X_train[:200])
        fm_tmp = DataReuploadingMap(
            n_qubits=len(g_cfg["features"]),
            n_layers=g_cfg.get("n_layers", 3),
            entanglement=g_cfg.get("entanglement", "circular"),
            seed=random_state,
        )
        from qsvm_kernel import get_statevectors_batch

        Phi_tmp = get_statevectors_batch(fm_tmp, X_tmp, n_jobs=-1)
        K_tmp = fidelity_kernel_from_statevectors(Phi_tmp)
        off_diag = K_tmp[~np.eye(len(K_tmp), dtype=bool)]
        concentration_scores.append(float(np.var(off_diag)))

    import tracemalloc
    import psutil, os

    tracemalloc.start()
    _proc = psutil.Process(os.getpid())
    _rss_before = _proc.memory_info().rss

    t0 = time.perf_counter()
    model.fit(X_train, y_train, X_val, y_val)
    train_time = time.perf_counter() - t0

    _current_mem, _peak_mem = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    _rss_after = _proc.memory_info().rss

    # Kernel metrics logging
    K = getattr(model, "K_train_last", None)
    if K is not None:
        eigs = np.sort(np.maximum(np.linalg.eigvalsh(K), 0))[::-1]
        eff_rank  = float(np.sum(eigs) ** 2 / np.sum(eigs ** 2))
        off_diag  = K[~np.eye(len(K), dtype=bool)]
        conc      = float(np.var(off_diag))
        s_decay   = float(eigs[5] / eigs[0]) if eigs[0] > 1e-12 else 0.0
    else:
        eff_rank = conc = s_decay = None

    # Annotate each group with its within-group CMI score
    model.group_cmi_scores = [
        compute_within_group_cmi(g["features"], cmi_matrix) for g in groups
    ]

    kta_diagnostics = model.get_kta_diagnostics()
    test_metrics = model.score(X_test, y_test)

    # FLOPs estimate for projected feature extraction (per-group assumption)
    from qsvm_kernel import projected_feature_flops
    flops_info = projected_feature_flops(group_size, len(X_train))

    return {
        "dataset": dataset_name,
        "grouping_strategy": grouping_strategy,
        "kernel_type": kernel_type,
        "observable_set": observable_set,
        "entanglement_type": entanglement_type,
        "random_state": random_state,
        "n_features": n_features,
        "n_groups": n_groups,
        "group_size": group_size,
        "groups": [{"name": g["name"], "features": g["features"]} for g in groups],
        "concentration_scores": concentration_scores,
        "mean_concentration_score": float(np.mean(concentration_scores)),
        "kta_diagnostics": kta_diagnostics,
        "test_f1": float(test_metrics["f1"]),
        "test_balanced_accuracy": float(test_metrics["balanced_accuracy"]),
        "test_roc_auc": float(test_metrics["roc_auc"]),
        "train_time_s": float(train_time),
        "kta_circuit_evals": int(model.kta_total_evals),
        "peak_memory_mb": _peak_mem / 1024 ** 2,
        "rss_delta_mb": (_rss_after - _rss_before) / 1024 ** 2,
        "circuit_costs": model.circuit_costs,
        "total_1q_gates": sum(c.get("single_qubit_gates", 0) for c in model.circuit_costs),
        "total_2q_gates": sum(c.get("two_qubit_gates", 0) for c in model.circuit_costs),
        "total_circuit_depth": sum(c.get("circuit_depth", 0) for c in model.circuit_costs),
        "n_observables_per_group": {
            "Z_only": group_size,
            "ZZZ_adj": 2 * group_size - 1,
            "XYZ": 3 * group_size,
            "XYZ_ZZadj": 4 * group_size - 1,
            "XYZ_ZZall": 3 * group_size + group_size * (group_size - 1) // 2,
        }.get(observable_set, 2 * group_size - 1),
        "flops_per_sample": flops_info["flops_per_sample"],
        "total_feature_flops": flops_info["total_flops"],
        "effective_rank": eff_rank,
        "concentration": conc,
        "spectral_decay": s_decay,
    }


def run_full_experiment_grid(config: Dict[str, Any]) -> List[Dict[str, Any]]:
    """
    Run the full strategy × dataset × seed grid.

    Results are saved to results/experiment_results.json after each completed cell.
    Already-completed cells (matched by dataset+strategy+seed) are skipped,
    allowing crash-safe resumption.
    """
    results_path = Path("results/experiment_results.json")
    results_path.parent.mkdir(parents=True, exist_ok=True)

    # Load any previously completed results
    results: List[Dict] = []
    if results_path.exists():
        with open(results_path) as f:
            results = json.load(f)

    def _already_done(ds: str, strat: str, seed: int, kt: str) -> bool:
        return any(
            r["dataset"] == ds
            and r["grouping_strategy"] == strat
            and r["random_state"] == seed
            and r.get("kernel_type", "fidelity") == kt
            for r in results
        )

    PRIMARY_STRATEGIES = ["conditional_mi", "correlation", "random"]
    SECONDARY_STRATEGIES = ["marginal_mi", "conditional_mi_mst"]
    seeds = [42, 123, 456]
    kernel_types = ["fidelity", "projected", "projected_nokta"]
    primary_datasets = ["cicids", "unsw"]

    def _run_cell(dataset_name: str, strategy: str, data: Dict, seed: int, kernel_type: str) -> None:
        if _already_done(dataset_name, strategy, seed, kernel_type):
            print(
                f"  [skip] {dataset_name}/{strategy}/seed={seed}/{kernel_type} already in results"
            )
            return
        print(f"\n  Running: dataset={dataset_name}  strategy={strategy}  seed={seed}  kernel_type={kernel_type}")
        try:
            result = run_single_experiment(
                dataset_name, strategy, data, config, seed, kernel_type=kernel_type
            )
            results.append(result)
        except Exception as exc:
            print(f"  ERROR: {exc}")
            import traceback
            traceback.print_exc()
            return
        with open(results_path, "w") as f:
            json.dump(results, f, indent=2, default=_json_serializable)

    for dataset_name in primary_datasets:
        print(f"\n{'#' * 60}")
        print(f"# Dataset: {dataset_name}")
        print(f"{'#' * 60}")

        data = load_dataset(
            dataset_name,
            config.get(f"{dataset_name}_data_path", ""),
            max_samples=config.get("max_samples", 5000),
        )

        # Primary strategies — all three kernel types × all seeds
        for strategy in PRIMARY_STRATEGIES:
            for seed in seeds:
                for kernel_type in kernel_types:
                    _run_cell(dataset_name, strategy, data, seed, kernel_type)

        # Secondary strategies — fidelity only, seed 42 (ablation table)
        for strategy in SECONDARY_STRATEGIES:
            for seed in [42]:
                for kernel_type in ["fidelity"]:
                    _run_cell(dataset_name, strategy, data, seed, kernel_type)

    # Thyroid: appendix sanity check — only after primary grids are complete
    primary_complete = all(
        _already_done(ds, strat, seed, kt)
        for ds in primary_datasets
        for strat in PRIMARY_STRATEGIES
        for seed in seeds
        for kt in kernel_types
    )

    if primary_complete:
        print(f"\n{'#' * 60}")
        print(f"# Dataset: thyroid (appendix sanity check)")
        print(f"{'#' * 60}")
        thyroid_data = load_dataset(
            "thyroid",
            config.get("thyroid_data_path", ""),
            max_samples=config.get("max_samples", 5000),
        )
        for strategy in SECONDARY_STRATEGIES:
            for seed in [42]:
                for kernel_type in ["fidelity"]:
                    _run_cell("thyroid", strategy, thyroid_data, seed, kernel_type)
    else:
        print("\n  [thyroid] Skipping — primary grids not yet complete.")

    return results


def run_sample_efficiency_grid(config: Dict[str, Any]) -> List[Dict[str, Any]]:
    """
    Sweep training-set size across datasets, sweeping the projected-kernel
    observable set for the quantum runs and running classical baselines once
    per (dataset, seed, n).

    Sample sizes: [100, 200, 500, 1000, 2000]. Seeds: [42, 123, 456].
    Results appended to results/sample_efficiency.json; already-completed
    cells are skipped.
    """
    results_path = Path("results/sample_efficiency.json")
    results_path.parent.mkdir(parents=True, exist_ok=True)

    existing: List[Dict] = []
    if results_path.exists():
        with open(results_path) as f:
            existing = json.load(f)

    def _already_done(ds, kt, gs, seed, n, obs):
        return any(
            r["dataset"] == ds
            and r.get("kernel_type") == kt
            and r.get("grouping_strategy") == gs
            and r["random_state"] == seed
            and r.get("n_train_samples") == n
            and r.get("observable_set", "ZZZ_adj") == obs
            for r in existing
        )

    datasets = ["satellite", "cardio", "pendigits", "mammography", "unsw"]
    seeds = [42, 123, 456]
    sample_sizes = [100, 200, 500, 1000, 2000]
    observable_sets = ["ZZZ_adj", "XYZ", "XYZ_ZZadj", "XYZ_ZZall"]
    classical_specs = ["rbf_svm", "linear_svm", "random_forest"]

    for dataset_name in datasets:
        print(f"\n{'#' * 60}")
        print(f"# Sample efficiency: {dataset_name}")
        print(f"{'#' * 60}")

        data_path = config.get(f"{dataset_name}_data_path", "")

        for n_samples in sample_sizes:
            print(f"\n  --- n_train={n_samples} ---")
            data = load_dataset(
                dataset_name, data_path,
                max_samples=n_samples,
                random_state=42,
            )
            actual_n = int(data["X_train"].shape[0])

            for seed in seeds:
                # Quantum: sweep observable sets
                for obs in observable_sets:
                    kt, gs = "projected_nokta", "conditional_mi"
                    if _already_done(dataset_name, kt, gs, seed, actual_n, obs):
                        print(f"  [skip] {kt}/{obs} seed={seed} n={actual_n}")
                        continue
                    print(f"  Running {kt}/{obs} seed={seed} n={actual_n}")
                    try:
                        result = run_single_experiment(
                            dataset_name, gs, data, config, seed,
                            kernel_type=kt,
                            use_kta=False,
                            observable_set=obs,
                        )
                        result["n_train_samples"] = actual_n
                        existing.append(result)
                        with open(results_path, "w") as f:
                            json.dump(existing, f, indent=2, default=_json_serializable)
                    except Exception as exc:
                        import traceback; traceback.print_exc()

                # Classical: run once per seed/n
                from classical_baseline import run_classical_baseline
                needed = [
                    m for m in classical_specs
                    if not _already_done(dataset_name, m, "none", seed, actual_n, "none")
                ]
                if needed:
                    print(f"  Running classical: {needed} seed={seed} n={actual_n}")
                    try:
                        cl_results = run_classical_baseline(dataset_name, data, random_state=seed)
                        for r in cl_results:
                            if r["kernel_type"] in needed:
                                r["n_train_samples"] = actual_n
                                r["observable_set"] = "none"
                                existing.append(r)
                        with open(results_path, "w") as f:
                            json.dump(existing, f, indent=2, default=_json_serializable)
                    except Exception as exc:
                        import traceback; traceback.print_exc()
                else:
                    print(f"  [skip] all classical seed={seed} n={actual_n}")

    return existing


def _json_serializable(obj: Any) -> Any:
    """Convert numpy types for JSON serialization."""
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"Object of type {type(obj)} is not JSON serializable")


def main() -> None:
    config = {
        "C": 10.0,
        "n_landmarks": 300,
        "n_iter": 0,
        "lr": 0.03,
        "epsilon": 0.01,
        "momentum": 0.9,
        "max_samples": 5000,
        "cicids_data_path": "data/raw/cicids/*.csv",
        "unsw_data_path": "data/raw/unsw",
        "satellite_data_path": "data/raw/adbench",
        "cardio_data_path": "data/raw/adbench",
        "pendigits_data_path": "data/raw/adbench",
        "mammography_data_path": "data/raw/adbench",
        "thyroid_data_path": "data/raw/adbench",
    }

    import sys
    if "--full-grid" in sys.argv:
        results = run_full_experiment_grid(config)
        print(f"\nCompleted {len(results)} experiment cells.")
        print("Results saved to results/experiment_results.json")
    else:
        results = run_sample_efficiency_grid(config)
        print(f"\nSample efficiency grid: {len(results)} total cells.")
        print("Results saved to results/sample_efficiency.json")


if __name__ == "__main__":
    main()
