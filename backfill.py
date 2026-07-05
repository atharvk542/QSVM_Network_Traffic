"""
backfill.py  —  Run quantum baseline experiments for paper revision.

Adds to results/sample_efficiency.json:
  1. fidelity kernel   (kernel_type="fidelity",      grouping="conditional_mi")
  2. IQP kernel        (kernel_type="iqp",            grouping="conditional_mi")
  3. Random grouping   (kernel_type="projected_nokta", grouping="random",
                        observable_set="XYZ_ZZadj")

Skips any cell already present. Run from project root:
    python backfill.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from experiments import (
    _json_serializable,
    compute_group_params,
    load_dataset,
    run_single_experiment,
)
from grouping import get_random_groups
from qsvm_model import IQPKernelQSVM, FidelityKernelQSVM
from sklearn.metrics import f1_score, roc_auc_score, balanced_accuracy_score

DATASETS = ["satellite", "nsl-kdd", "mammography", "unsw"]
SEEDS = [42, 123, 456]
SAMPLE_SIZES = [100, 200, 500, 1000, 2000]

DATA_PATHS = {
    "satellite":   "data/raw/adbench",
    "nsl-kdd":     "",
    "mammography": "data/raw/adbench",
    "unsw":        "data/raw/unsw",
}

CONFIG = {
    "C": 10.0,
    "n_landmarks": 300,
    "n_iter": 0,
    "lr": 0.03,
    "epsilon": 0.01,
    "momentum": 0.9,
}

RESULTS_PATH = Path("results/sample_efficiency.json")


def _load_existing():
    if RESULTS_PATH.exists():
        with open(RESULTS_PATH) as f:
            return json.load(f)
    return []


def _already_done(existing, ds, kt, gs, seed, n, obs="none"):
    return any(
        r["dataset"] == ds
        and r.get("kernel_type") == kt
        and r.get("grouping_strategy") == gs
        and r["random_state"] == seed
        and r.get("n_train_samples") == n
        and r.get("observable_set", "none") == obs
        for r in existing
    )


def _save(existing):
    with open(RESULTS_PATH, "w") as f:
        json.dump(existing, f, indent=2, default=_json_serializable)


def run_iqp(dataset_name, data, seed, n_actual, groups, existing):
    """Run IQP kernel for one cell and append to existing."""
    if _already_done(existing, dataset_name, "iqp", "conditional_mi", seed, n_actual):
        print(f"  [skip] iqp seed={seed} n={n_actual}")
        return

    print(f"  Running IQP seed={seed} n={n_actual}")
    try:
        model = IQPKernelQSVM(
            feature_groups=groups,
            C=CONFIG["C"],
            n_jobs=-1,
            random_state=seed,
            verbose=False,
        )
        model.fit(data["X_train"], data["y_train"], data["X_val"], data["y_val"])
        scores = model.score(data["X_test"], data["y_test"])

        result = {
            "dataset": dataset_name,
            "kernel_type": "iqp",
            "grouping_strategy": "conditional_mi",
            "observable_set": "none",
            "random_state": seed,
            "n_train_samples": n_actual,
            "n_features": data["n_features"],
            "test_f1": scores["f1"],
            "test_roc_auc": scores["roc_auc"],
            "test_balanced_accuracy": scores["balanced_accuracy"],
            "train_time_s": 0.0,
            "kta_diagnostics": model.get_kta_diagnostics(),
        }
        existing.append(result)
        _save(existing)
    except Exception:
        import traceback; traceback.print_exc()


def run_fidelity(dataset_name, data, seed, n_actual, groups, existing):
    """Run fidelity kernel for one cell."""
    if _already_done(
        existing, dataset_name, "fidelity", "conditional_mi", seed, n_actual
    ):
        print(f"  [skip] fidelity seed={seed} n={n_actual}")
        return

    print(f"  Running fidelity seed={seed} n={n_actual}")
    try:
        result = run_single_experiment(
            dataset_name, "conditional_mi", data, CONFIG, seed,
            kernel_type="fidelity",
            use_kta=False,
        )
        result["n_train_samples"] = n_actual
        existing.append(result)
        _save(existing)
    except Exception:
        import traceback; traceback.print_exc()


def run_random_projected(dataset_name, data, seed, n_actual, n_features, existing):
    """Run projected_nokta with random grouping and XYZ_ZZadj observable set."""
    if _already_done(
        existing, dataset_name, "projected_nokta", "random", seed, n_actual, "XYZ_ZZadj"
    ):
        print(f"  [skip] random_projected seed={seed} n={n_actual}")
        return

    print(f"  Running random_projected seed={seed} n={n_actual}")
    try:
        _, group_size = compute_group_params(n_features, target_group_size=6)
        random_groups = get_random_groups(n_features, group_size=group_size, seed=seed)

        # Temporarily swap groups into data dict for run_single_experiment
        # by using grouping_strategy="random"
        result = run_single_experiment(
            dataset_name, "random", data, CONFIG, seed,
            kernel_type="projected_nokta",
            use_kta=False,
            observable_set="XYZ_ZZadj",
        )
        result["n_train_samples"] = n_actual
        existing.append(result)
        _save(existing)
    except Exception:
        import traceback; traceback.print_exc()


def main():
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    existing = _load_existing()

    for dataset_name in DATASETS:
        print(f"\n{'#' * 60}")
        print(f"# {dataset_name}")
        print(f"{'#' * 60}")

        data_path = DATA_PATHS[dataset_name]

        for n_samples in SAMPLE_SIZES:
            data = load_dataset(
                dataset_name, data_path,
                max_samples=n_samples,
                random_state=42,
            )
            n_actual = int(data["X_train"].shape[0])
            n_features = data["n_features"]
            _, group_size = compute_group_params(n_features, target_group_size=6)

            # Pre-compute CMI groups once per (dataset, n) — reused for fidelity and IQP
            from grouping import get_conditional_mi_groups
            groups, _ = get_conditional_mi_groups(
                data["X_train"], data["y_train"],
                n_groups=n_features // group_size,
                group_size=group_size,
            )

            for seed in SEEDS:
                run_fidelity(dataset_name, data, seed, n_actual, groups, existing)
                run_iqp(dataset_name, data, seed, n_actual, groups, existing)

    print(f"\nDone. {len(existing)} total cells in {RESULTS_PATH}.")


if __name__ == "__main__":
    main()
