"""Experiment harness: dataset routing, grid runners, result serialization.

Usage (from the project root)::

    python experiments.py                       # observable-set × training-size grid (main results)
    python experiments.py --matched-gamma       # (A) all observable sets at the baseline's gamma
    python experiments.py --bandwidth-sweep     # (B) gamma sweep for XYZ+ZZadj only
    python experiments.py --optimized-gamma     # (C) per-set gamma chosen on validation F1
    python experiments.py --bandwidth-ablation  # A + B + C
    python experiments.py --full-grid           # legacy grouping-strategy × kernel-type grid

Every grid appends to a JSON file under ``results/`` after each cell and skips
cells that are already present, so runs can be interrupted and resumed.
"""

from __future__ import annotations

import json
import os
import sys
import time
import tracemalloc
import traceback
import warnings
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import psutil

# from cicids_loader import load_cicids_data
from adbench_loader import load_adbench_data
from classical_baseline import run_classical_baseline
from grouping import (
    compute_conditional_mi_matrix,
    compute_within_group_cmi,
    get_conditional_mi_groups,
    get_correlation_groups,
    get_feature_groups,
    get_mi_feature_groups,
    get_random_groups,
)
from nsl_kdd_loader import load_nsl_kdd_data
from qsvm_kernel import (
    DataReuploadingMap,
    GroupPreprocessor,
    fidelity_kernel_from_statevectors,
    get_statevectors_batch,
    projected_feature_flops,
)
from qsvm_model import FidelityKernelQSVM, ProjectedKernelQSVM
from unsw_loader import load_unsw_data

warnings.filterwarnings("ignore")

SAMPLE_SIZES = [100, 200, 500, 1000, 2000, 5000]

# Bandwidth-decoupled evaluation: the four observable sets compared in the
# paper, and the multiplicative factors applied to each cell's own
# scale-convention gamma (13 log-spaced values, ~1.5 decades either side).
OBSERVABLE_SETS = ["ZZZ_adj", "XYZ", "XYZ_ZZadj", "XYZ_ZZall"]
GAMMA_SWEEP_FACTORS = (10.0 ** np.linspace(-1.5, 1.5, 13)).tolist()
BANDWIDTH_ABLATION_DATASETS = ["satellite", "nsl-kdd", "mammography", "unsw"]
BANDWIDTH_ABLATION_SAMPLE_SIZES = [100, 200, 500, 1000, 2000]
BANDWIDTH_ABLATION_SEEDS = [42, 123, 456]

ADBENCH_DATASETS = ("satellite", "cardio", "pendigits", "mammography", "thyroid")


# ─────────────────────────────────────────────────────────────────────────────
# Data
# ─────────────────────────────────────────────────────────────────────────────

def compute_group_params(n_features: int, target_group_size: int = 6) -> Tuple[int, int]:
    """
    Returns (n_groups, group_size) such that groups are as large as possible
    without exceeding target_group_size and every group has at least 4 qubits.
    Surplus features (n_features % group_size) are dropped by the grouping step.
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

    All labels are binary {0=normal, 1=attack/anomaly}. Keys: X_train, X_val,
    X_test, y_train, y_val, y_test, feature_names, n_features.
    """
    if name == "cicids":
        # NOTE: requires cicids_loader, whose import is commented out above.
        raw = load_cicids_data(  # noqa: F821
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
        return {
            "X_train": raw["X_train"],
            "X_val": raw["X_val"],
            "X_test": raw["X_test"],
            "y_train": (raw["y_train"] == 1).astype(int),
            "y_val": (raw["y_val"] == 1).astype(int),
            "y_test": (raw["y_test"] == 1).astype(int),
            "feature_names": raw["feature_names"],
            "n_features": raw["X_train"].shape[1],
        }

    if name == "unsw":
        raw = load_unsw_data(
            data_path=data_path, max_samples=max_samples,
            random_state=random_state, verbose=False,
        )
    elif name in ADBENCH_DATASETS:
        raw = load_adbench_data(
            data_path=data_path, dataset_name=name, max_samples=max_samples,
            random_state=random_state, verbose=False,
        )
    elif name == "nsl-kdd":
        raw = load_nsl_kdd_data(
            max_samples=max_samples, random_state=random_state, verbose=False,
        )
    else:
        raise ValueError(f"Unknown dataset: {name!r}")

    return {**raw, "n_features": raw["X_train"].shape[1]}


# ─────────────────────────────────────────────────────────────────────────────
# Result-file helpers
# ─────────────────────────────────────────────────────────────────────────────

def _json_serializable(obj: Any) -> Any:
    """Convert numpy types for JSON serialization."""
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"Object of type {type(obj)} is not JSON serializable")


def _load_results(path: Path) -> List[Dict]:
    """Load an existing results list (or start a new one), creating the folder if needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        with open(path) as f:
            return json.load(f)
    return []


def _save_results(path: Path, results: List[Dict]) -> None:
    with open(path, "w") as f:
        json.dump(results, f, indent=2, default=_json_serializable)


def _print_header(text: str) -> None:
    print(f"\n{'#' * 60}")
    print(f"# {text}")
    print(f"{'#' * 60}")


# ─────────────────────────────────────────────────────────────────────────────
# Single experiment cell
# ─────────────────────────────────────────────────────────────────────────────

def _make_groups(
    grouping_strategy: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    feature_names: List[str],
    n_groups: int,
    group_size: int,
    random_state: int,
) -> Tuple[List[Dict], np.ndarray]:
    """
    Build feature groups for ``grouping_strategy``.

    The CMI matrix is always returned — for non-CMI strategies it is computed
    purely as a diagnostic so every group gets a ``group_cmi_score``.
    """
    if grouping_strategy == "conditional_mi":
        return get_conditional_mi_groups(
            X_train, y_train, n_groups=n_groups, group_size=group_size
        )
    if grouping_strategy == "conditional_mi_mst":
        return get_conditional_mi_groups(
            X_train, y_train, n_groups=n_groups, group_size=group_size, use_mst=True
        )

    if grouping_strategy == "correlation":
        groups = get_correlation_groups(X_train, n_groups=n_groups, group_size=group_size)
    elif grouping_strategy == "marginal_mi":
        groups = get_mi_feature_groups(X_train, y_train)
    elif grouping_strategy == "semantic":
        groups = get_feature_groups(feature_names)
    elif grouping_strategy == "random":
        groups = get_random_groups(X_train.shape[1], group_size=group_size, seed=random_state)
    else:
        raise ValueError(f"Unknown grouping_strategy: {grouping_strategy!r}")
    return groups, compute_conditional_mi_matrix(X_train, y_train)


def _build_model(
    kernel_type: str,
    groups: List[Dict],
    config: Dict[str, Any],
    n_landmarks: int,
    random_state: int,
    use_kta: bool,
    observable_set: str,
    gamma_mode: str,
    fixed_gamma: Optional[float],
):
    """Instantiate the QSVM for ``kernel_type`` ('projected', 'projected_nokta', or 'fidelity')."""
    kta_kwargs = dict(
        kta_n_landmarks=n_landmarks,
        kta_n_iter=config["n_iter"],
        kta_lr=config["lr"],
        kta_epsilon=config["epsilon"],
        kta_momentum=config["momentum"],
    )
    if kernel_type in ("projected", "projected_nokta"):
        return ProjectedKernelQSVM(
            feature_groups=groups,
            C=config["C"],
            gamma_mode=gamma_mode,
            fixed_gamma=fixed_gamma,
            use_kta=(kernel_type == "projected"),
            observable_set=observable_set,
            n_jobs=-1,
            random_state=random_state,
            verbose=True,
            **kta_kwargs,
        )
    # Anything else falls back to the fidelity kernel.
    return FidelityKernelQSVM(
        feature_groups=groups,
        C=config["C"],
        use_kta=use_kta,
        n_jobs=-1,
        random_state=random_state,
        verbose=True,
        **kta_kwargs,
    )


def _raw_concentration_scores(
    groups: List[Dict], X_train: np.ndarray, random_state: int
) -> List[float]:
    """
    Per-group kernel concentration: variance of the off-diagonal fidelity
    kernel entries, using the first 200 training samples and an untrained circuit.
    """
    scores = []
    for g_cfg in groups:
        X_g = GroupPreprocessor(g_cfg["features"]).fit_transform(X_train[:200])
        fm = DataReuploadingMap(
            n_qubits=len(g_cfg["features"]),
            n_layers=g_cfg.get("n_layers", 3),
            entanglement=g_cfg.get("entanglement", "circular"),
            seed=random_state,
        )
        K = fidelity_kernel_from_statevectors(get_statevectors_batch(fm, X_g, n_jobs=-1))
        scores.append(float(np.var(K[~np.eye(len(K), dtype=bool)])))
    return scores


def kernel_spectrum_metrics(K: Optional[np.ndarray]):
    """
    Return (effective_rank, concentration, spectral_decay) for a kernel matrix.

    * effective rank   = (Σλ)² / Σλ²   (participation ratio, paper Eq. 8)
    * concentration    = variance of the off-diagonal entries
    * spectral decay   = λ5 / λ1       (paper Eq. 9)

    Returns (None, None, None) if K is None.
    """
    if K is None:
        return None, None, None
    eigs = np.sort(np.maximum(np.linalg.eigvalsh(K), 0))[::-1]
    eff_rank = float(np.sum(eigs) ** 2 / np.sum(eigs ** 2))
    conc = float(np.var(K[~np.eye(len(K), dtype=bool)]))
    s_decay = float(eigs[4] / eigs[0]) if eigs[0] > 1e-12 else 0.0
    return eff_rank, conc, s_decay


def n_observables_per_group(observable_set: str, group_size: int) -> int:
    """Projected feature dimension per group for each observable set (paper Table I)."""
    return {
        "Z_only": group_size,
        "ZZZ_adj": 2 * group_size - 1,
        "XYZ": 3 * group_size,
        "XYZ_ZZadj": 4 * group_size - 1,
        "XYZ_ZZall": 3 * group_size + group_size * (group_size - 1) // 2,
    }.get(observable_set, 2 * group_size - 1)


def run_single_experiment(
    dataset_name: str,
    grouping_strategy: str,
    data: Dict[str, Any],
    config: Dict[str, Any],
    random_state: int,
    kernel_type: str = "fidelity",
    use_kta: bool = True,
    observable_set: str = "ZZZ_adj",
    gamma_mode: str = "scale",
    fixed_gamma: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Run one (dataset, strategy, seed, kernel) cell and return a flat result dict.

    ``use_kta`` only applies to the fidelity kernel; for projected kernels it
    is implied by ``kernel_type`` ('projected' = KTA on, 'projected_nokta' = off).
    """
    X_train, y_train = data["X_train"], data["y_train"]
    X_val, y_val = data["X_val"], data["y_val"]
    X_test, y_test = data["X_test"], data["y_test"]
    n_features = X_train.shape[1]
    n_groups, group_size = compute_group_params(n_features, target_group_size=6)

    groups, cmi_matrix = _make_groups(
        grouping_strategy, X_train, y_train, data["feature_names"],
        n_groups, group_size, random_state,
    )
    entanglement_type = "mst" if grouping_strategy == "conditional_mi_mst" else "circular"

    # Guard: at very small n, landmark count may exceed training size
    n_landmarks = min(config["n_landmarks"], len(X_train))

    model = _build_model(
        kernel_type, groups, config, n_landmarks, random_state,
        use_kta, observable_set, gamma_mode, fixed_gamma,
    )

    concentration_scores = _raw_concentration_scores(groups, X_train, random_state)

    # ── Train, measuring wall time and memory ────────────────────────────────
    tracemalloc.start()
    proc = psutil.Process(os.getpid())
    rss_before = proc.memory_info().rss

    t0 = time.perf_counter()
    model.fit(X_train, y_train, X_val, y_val)
    train_time = time.perf_counter() - t0

    _, peak_mem = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    rss_after = proc.memory_info().rss

    # Kernel diagnostics (only the projected model stores K_train_last)
    eff_rank, conc, s_decay = kernel_spectrum_metrics(getattr(model, "K_train_last", None))

    model.group_cmi_scores = [
        compute_within_group_cmi(g["features"], cmi_matrix) for g in groups
    ]

    kta_diagnostics = model.get_kta_diagnostics()
    test_metrics = model.score(X_test, y_test)

    # FLOPs estimate for projected feature extraction (per-group assumption)
    flops_info = projected_feature_flops(group_size, len(X_train))
    costs = model.circuit_costs

    return {
        "dataset": dataset_name,
        "grouping_strategy": grouping_strategy,
        "kernel_type": kernel_type,
        "observable_set": observable_set,
        "gamma_mode": gamma_mode,
        "fixed_gamma": fixed_gamma,
        "effective_gamma": float(getattr(model, "_effective_gamma", float("nan"))),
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
        "peak_memory_mb": peak_mem / 1024 ** 2,
        "rss_delta_mb": (rss_after - rss_before) / 1024 ** 2,
        "circuit_costs": costs,
        "total_1q_gates": sum(c.get("single_qubit_gates", 0) for c in costs),
        "total_2q_gates": sum(c.get("two_qubit_gates", 0) for c in costs),
        "total_circuit_depth": sum(c.get("circuit_depth", 0) for c in costs),
        "n_observables_per_group": n_observables_per_group(observable_set, group_size),
        "flops_per_sample": flops_info["flops_per_sample"],
        "total_feature_flops": flops_info["total_flops"],
        "effective_rank": eff_rank,
        "concentration": conc,
        "spectral_decay": s_decay,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Grid: grouping strategy × kernel type (legacy)
# ─────────────────────────────────────────────────────────────────────────────

def run_full_experiment_grid(config: Dict[str, Any]) -> List[Dict[str, Any]]:
    """
    Run the full strategy × dataset × seed × kernel-type grid.

    Results are saved to results/experiment_results.json after each cell.
    Already-completed cells (matched by dataset+strategy+seed+kernel) are skipped.
    """
    results_path = Path("results/experiment_results.json")
    results = _load_results(results_path)

    def already_done(ds: str, strat: str, seed: int, kt: str) -> bool:
        return any(
            r["dataset"] == ds
            and r["grouping_strategy"] == strat
            and r["random_state"] == seed
            and r.get("kernel_type", "fidelity") == kt
            for r in results
        )

    primary_strategies = ["conditional_mi", "correlation", "random"]
    secondary_strategies = ["marginal_mi", "conditional_mi_mst"]
    seeds = [42, 123, 456]
    kernel_types = ["fidelity", "projected", "projected_nokta"]
    primary_datasets = ["cicids", "unsw"]

    def run_cell(dataset_name: str, strategy: str, data: Dict, seed: int, kernel_type: str) -> None:
        if already_done(dataset_name, strategy, seed, kernel_type):
            print(f"  [skip] {dataset_name}/{strategy}/seed={seed}/{kernel_type} already in results")
            return
        print(f"\n  Running: dataset={dataset_name}  strategy={strategy}  "
              f"seed={seed}  kernel_type={kernel_type}")
        try:
            results.append(run_single_experiment(
                dataset_name, strategy, data, config, seed, kernel_type=kernel_type
            ))
        except Exception as exc:
            print(f"  ERROR: {exc}")
            traceback.print_exc()
            return
        _save_results(results_path, results)

    for dataset_name in primary_datasets:
        _print_header(f"Dataset: {dataset_name}")
        data = load_dataset(
            dataset_name,
            config.get(f"{dataset_name}_data_path", ""),
            max_samples=config.get("max_samples", 5000),
        )

        # Primary strategies — all kernel types × all seeds
        for strategy in primary_strategies:
            for seed in seeds:
                for kernel_type in kernel_types:
                    run_cell(dataset_name, strategy, data, seed, kernel_type)

        # Secondary strategies — fidelity only, seed 42 (ablation table)
        for strategy in secondary_strategies:
            run_cell(dataset_name, strategy, data, 42, "fidelity")

    # Thyroid: appendix sanity check — only after the primary grids are complete
    primary_complete = all(
        already_done(ds, strat, seed, kt)
        for ds in primary_datasets
        for strat in primary_strategies
        for seed in seeds
        for kt in kernel_types
    )

    if primary_complete:
        _print_header("Dataset: thyroid (appendix sanity check)")
        thyroid_data = load_dataset(
            "thyroid",
            config.get("thyroid_data_path", ""),
            max_samples=config.get("max_samples", 5000),
        )
        for strategy in secondary_strategies:
            run_cell("thyroid", strategy, thyroid_data, 42, "fidelity")
    else:
        print("\n  [thyroid] Skipping — primary grids not yet complete.")

    return results


# ─────────────────────────────────────────────────────────────────────────────
# Grid: observable set × training size (main paper results)
# ─────────────────────────────────────────────────────────────────────────────

def run_sample_efficiency_grid(config: Dict[str, Any]) -> List[Dict[str, Any]]:
    """
    Sweep training-set size across datasets. For each (dataset, n, seed):
    run the projected kernel (no KTA, CMI grouping) for every observable set,
    plus classical baselines once.

    Results appended to results/sample_efficiency.json; completed cells are skipped.
    """
    results_path = Path("results/sample_efficiency.json")
    existing = _load_results(results_path)

    def already_done(ds, kt, gs, seed, n, obs):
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
    classical_specs = ["rbf_svm", "linear_svm", "random_forest"]
    kernel_type, grouping = "projected_nokta", "conditional_mi"

    for dataset_name in datasets:
        _print_header(f"Sample efficiency: {dataset_name}")
        data_path = config.get(f"{dataset_name}_data_path", "")

        for n_samples in sample_sizes:
            print(f"\n  --- n_train={n_samples} ---")
            data = load_dataset(dataset_name, data_path, max_samples=n_samples, random_state=42)
            actual_n = int(data["X_train"].shape[0])

            for seed in seeds:
                # Quantum: one run per observable set
                for obs in OBSERVABLE_SETS:
                    if already_done(dataset_name, kernel_type, grouping, seed, actual_n, obs):
                        print(f"  [skip] {kernel_type}/{obs} seed={seed} n={actual_n}")
                        continue
                    print(f"  Running {kernel_type}/{obs} seed={seed} n={actual_n}")
                    try:
                        result = run_single_experiment(
                            dataset_name, grouping, data, config, seed,
                            kernel_type=kernel_type,
                            use_kta=False,
                            observable_set=obs,
                        )
                        result["n_train_samples"] = actual_n
                        existing.append(result)
                        _save_results(results_path, existing)
                    except Exception:
                        traceback.print_exc()

                # Classical: once per (seed, n)
                needed = [
                    m for m in classical_specs
                    if not already_done(dataset_name, m, "none", seed, actual_n, "none")
                ]
                if not needed:
                    print(f"  [skip] all classical seed={seed} n={actual_n}")
                    continue
                print(f"  Running classical: {needed} seed={seed} n={actual_n}")
                try:
                    for r in run_classical_baseline(dataset_name, data, random_state=seed):
                        if r["kernel_type"] in needed:
                            r["n_train_samples"] = actual_n
                            r["observable_set"] = "none"
                            existing.append(r)
                    _save_results(results_path, existing)
                except Exception:
                    traceback.print_exc()

    return existing


# ─────────────────────────────────────────────────────────────────────────────
# Bandwidth ablations (paper Section IV-C)
# ─────────────────────────────────────────────────────────────────────────────

def _build_conditional_mi_groups(data: Dict[str, Any]) -> List[Dict]:
    n_groups, group_size = compute_group_params(data["X_train"].shape[1], target_group_size=6)
    groups, _ = get_conditional_mi_groups(
        data["X_train"], data["y_train"], n_groups=n_groups, group_size=group_size
    )
    return groups


def _run_bandwidth_grid(
    title: str,
    config: Dict[str, Any],
    results_path: Path,
    is_done: Callable[[List[Dict], str, int, int, Any], bool],
    cell_keys: List[Any],
    skip_message: str,
    run_cell: Callable[[Dict, str, int, int, List[Dict], Path], None],
) -> List[Dict[str, Any]]:
    """
    Shared outer loop for the three bandwidth ablations:
    dataset × training size × seed, skipping cells whose ``cell_keys`` are all done.
    """
    existing = _load_results(results_path)

    for dataset_name in BANDWIDTH_ABLATION_DATASETS:
        _print_header(f"{title}: {dataset_name}")
        data_path = config.get(f"{dataset_name}_data_path", "")

        for n_samples in BANDWIDTH_ABLATION_SAMPLE_SIZES:
            print(f"\n  --- n_train={n_samples} ---")
            data = load_dataset(dataset_name, data_path, max_samples=n_samples, random_state=42)
            actual_n = int(data["X_train"].shape[0])

            for seed in BANDWIDTH_ABLATION_SEEDS:
                if all(is_done(existing, dataset_name, seed, actual_n, k) for k in cell_keys):
                    print(f"  [skip] {skip_message} seed={seed} n={actual_n}")
                    continue
                run_cell(data, dataset_name, seed, actual_n, existing, results_path)

    return existing


def _obs_done(existing, ds, seed, n, obs) -> bool:
    return any(
        r["dataset"] == ds and r["random_state"] == seed
        and r.get("n_train_samples") == n and r.get("observable_set") == obs
        for r in existing
    )


def _gamma_factor_done(existing, ds, seed, n, factor) -> bool:
    return any(
        r["dataset"] == ds and r["random_state"] == seed
        and r.get("n_train_samples") == n
        and abs(r.get("gamma_factor", -1.0) - factor) < 1e-9
        for r in existing
    )


def _extract_all_observable_features(model, data):
    """Feature extraction shared by the matched- and optimized-gamma grids (None on error)."""
    try:
        return model.extract_multi_observable_features(
            data["X_train"], data["y_train"], data["X_val"], data["y_val"],
            data["X_test"], observable_sets=OBSERVABLE_SETS,
        )
    except Exception as exc:
        print(f"  ERROR extracting features: {exc}")
        traceback.print_exc()
        return None


def run_matched_gamma_grid(config: Dict[str, Any]) -> List[Dict[str, Any]]:
    """
    (A) Matched-bandwidth comparison.

    For each (dataset, n_train, seed), extract features for all four
    observable sets from one circuit pass, compute gamma* from the baseline
    (Z+ZZ-adj) set's scale-convention value, and evaluate every set at that
    single shared gamma. The baseline therefore keeps its natural bandwidth;
    only the richer sets are moved off theirs.

    Answers: at equal bandwidth, does a richer observable set still win?
    Results: results/matched_gamma.json.
    """

    def run_cell(data, dataset_name, seed, actual_n, existing, results_path):
        model = ProjectedKernelQSVM(
            feature_groups=_build_conditional_mi_groups(data), C=config["C"], use_kta=False,
            n_jobs=-1, random_state=seed, verbose=False,
        )
        extracted = _extract_all_observable_features(model, data)
        if extracted is None:
            return
        features, y_tr, y_va = extracted

        gamma_star = model._estimate_gamma(features["ZZZ_adj"][0])

        for obs in OBSERVABLE_SETS:
            if _obs_done(existing, dataset_name, seed, actual_n, obs):
                print(f"  [skip] {obs} seed={seed} n={actual_n}")
                continue
            Z_tr, Z_va, Z_te = features[obs]
            model.fit_at_gamma(Z_tr, y_tr, Z_va, y_va, gamma_star)
            metrics = model.score_from_Z(Z_te, data["y_test"])
            existing.append({
                "dataset": dataset_name,
                "observable_set": obs,
                "random_state": seed,
                "n_train_samples": actual_n,
                "gamma_star": float(gamma_star),
                "test_f1": float(metrics["f1"]),
                "test_roc_auc": float(metrics["roc_auc"]),
                "test_balanced_accuracy": float(metrics["balanced_accuracy"]),
            })
            _save_results(results_path, existing)
            print(f"  {obs}: F1={metrics['f1']:.4f}  (gamma*={gamma_star:.5f})")

    return _run_bandwidth_grid(
        "Matched-gamma ablation", config, Path("results/matched_gamma.json"),
        _obs_done, OBSERVABLE_SETS, "all observable sets", run_cell,
    )


def run_bandwidth_sweep_grid(config: Dict[str, Any]) -> List[Dict[str, Any]]:
    """
    (B) Bandwidth-alone sweep (reference curve).

    Fixes the observable set to X+Y+Z+ZZ-adj and sweeps gamma over
    GAMMA_SWEEP_FACTORS × each cell's own scale-convention gamma.

    Answers: how much F1 movement does bandwidth alone buy? This calibrates
    whether the observable-set gaps are large or small.
    Results: results/gamma_sweep.json.
    """
    observable_set = "XYZ_ZZadj"

    def run_cell(data, dataset_name, seed, actual_n, existing, results_path):
        model = ProjectedKernelQSVM(
            feature_groups=_build_conditional_mi_groups(data), C=config["C"], use_kta=False,
            observable_set=observable_set, n_jobs=-1, random_state=seed, verbose=False,
        )
        try:
            Z_tr, y_tr, Z_va, y_va, Z_te = model.extract_projected_features(
                data["X_train"], data["y_train"], data["X_val"], data["y_val"], data["X_test"],
            )
        except Exception as exc:
            print(f"  ERROR extracting features: {exc}")
            traceback.print_exc()
            return

        gamma_convention = model._estimate_gamma(Z_tr)

        for factor in GAMMA_SWEEP_FACTORS:
            if _gamma_factor_done(existing, dataset_name, seed, actual_n, factor):
                continue
            gamma_val = gamma_convention * factor
            model.fit_at_gamma(Z_tr, y_tr, Z_va, y_va, gamma_val)
            metrics = model.score_from_Z(Z_te, data["y_test"])
            existing.append({
                "dataset": dataset_name,
                "observable_set": observable_set,
                "random_state": seed,
                "n_train_samples": actual_n,
                "gamma_factor": float(factor),
                "gamma": float(gamma_val),
                "gamma_convention": float(gamma_convention),
                "test_f1": float(metrics["f1"]),
                "test_roc_auc": float(metrics["roc_auc"]),
            })
            _save_results(results_path, existing)
        print(f"  seed={seed} n={actual_n}: swept {len(GAMMA_SWEEP_FACTORS)} gamma values"
              f" around convention gamma={gamma_convention:.5f}")

    return _run_bandwidth_grid(
        "Bandwidth sweep", config, Path("results/gamma_sweep.json"),
        _gamma_factor_done, GAMMA_SWEEP_FACTORS, "all gamma factors", run_cell,
    )


def run_optimized_gamma_grid(config: Dict[str, Any]) -> List[Dict[str, Any]]:
    """
    (C) Per-set optimized bandwidth.

    For each observable set, sweep gamma over GAMMA_SWEEP_FACTORS (relative to
    that set's own scale-convention gamma), select the value with the best
    *validation* F1, and report test metrics at that gamma.

    Answers: if every observable set gets its own best bandwidth, does the
    ordering survive? Results: results/optimized_gamma.json.
    """

    def run_cell(data, dataset_name, seed, actual_n, existing, results_path):
        model = ProjectedKernelQSVM(
            feature_groups=_build_conditional_mi_groups(data), C=config["C"], use_kta=False,
            n_jobs=-1, random_state=seed, verbose=False,
        )
        extracted = _extract_all_observable_features(model, data)
        if extracted is None:
            return
        features, y_tr, y_va = extracted

        for obs in OBSERVABLE_SETS:
            if _obs_done(existing, dataset_name, seed, actual_n, obs):
                print(f"  [skip] {obs} seed={seed} n={actual_n}")
                continue
            Z_tr, Z_va, Z_te = features[obs]
            gamma_convention = model._estimate_gamma(Z_tr)

            best_val_f1, best_gamma, best_test_metrics = -1.0, gamma_convention, None
            for factor in GAMMA_SWEEP_FACTORS:
                gamma_val = gamma_convention * factor
                model.fit_at_gamma(Z_tr, y_tr, Z_va, y_va, gamma_val)
                if model.val_f1_at_gamma > best_val_f1:
                    best_val_f1 = model.val_f1_at_gamma
                    best_gamma = gamma_val
                    best_test_metrics = model.score_from_Z(Z_te, data["y_test"])

            existing.append({
                "dataset": dataset_name,
                "observable_set": obs,
                "random_state": seed,
                "n_train_samples": actual_n,
                "gamma_selected": float(best_gamma),
                "gamma_convention": float(gamma_convention),
                "val_f1_at_selected_gamma": float(best_val_f1),
                "test_f1": float(best_test_metrics["f1"]),
                "test_roc_auc": float(best_test_metrics["roc_auc"]),
            })
            _save_results(results_path, existing)
            print(f"  {obs}: gamma*={best_gamma:.5f}  test F1={best_test_metrics['f1']:.4f}"
                  f"  (val F1={best_val_f1:.4f})")

    return _run_bandwidth_grid(
        "Per-set optimized gamma", config, Path("results/optimized_gamma.json"),
        _obs_done, OBSERVABLE_SETS, "all observable sets", run_cell,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

DEFAULT_CONFIG: Dict[str, Any] = {
    "C": 10.0,
    "n_landmarks": 300,
    "n_iter": 0,  # 0 disables KTA optimization (the paper's setting)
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


def main() -> None:
    config = dict(DEFAULT_CONFIG)

    if "--full-grid" in sys.argv:
        results = run_full_experiment_grid(config)
        print(f"\nCompleted {len(results)} experiment cells.")
        print("Results saved to results/experiment_results.json")
    elif "--matched-gamma" in sys.argv:
        results = run_matched_gamma_grid(config)
        print(f"\nMatched-gamma grid: {len(results)} total cells.")
        print("Results saved to results/matched_gamma.json")
    elif "--bandwidth-sweep" in sys.argv:
        results = run_bandwidth_sweep_grid(config)
        print(f"\nBandwidth sweep grid: {len(results)} total cells.")
        print("Results saved to results/gamma_sweep.json")
    elif "--optimized-gamma" in sys.argv:
        results = run_optimized_gamma_grid(config)
        print(f"\nOptimized-gamma grid: {len(results)} total cells.")
        print("Results saved to results/optimized_gamma.json")
    elif "--bandwidth-ablation" in sys.argv:
        matched = run_matched_gamma_grid(config)
        sweep = run_bandwidth_sweep_grid(config)
        optimized = run_optimized_gamma_grid(config)
        print(f"\nBandwidth ablation complete: "
              f"{len(matched)} matched-gamma, {len(sweep)} sweep, "
              f"{len(optimized)} optimized-gamma cells.")
    else:
        results = run_sample_efficiency_grid(config)
        print(f"\nSample efficiency grid: {len(results)} total cells.")
        print("Results saved to results/sample_efficiency.json")


if __name__ == "__main__":
    main()
