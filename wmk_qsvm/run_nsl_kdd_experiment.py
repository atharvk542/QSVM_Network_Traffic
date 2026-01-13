"""
NSL-KDD Experiment Script for WMK-QSVM

This script runs a complete WMK-QSVM experiment on the NSL-KDD dataset.
Results are saved and can be used for analysis and visualization.

Usage:
    python run_nsl_kdd_experiment.py

Or import and use programmatically:
    from wmk_qsvm.run_nsl_kdd_experiment import run_nsl_kdd_experiment
    results = run_nsl_kdd_experiment(n_qubits=10)
"""

import numpy as np
import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from wmk_qsvm import (
    WMKQSVMClassifier,
    load_nsl_kdd_data,
    ExperimentRunner,
    ExperimentResults,
    compute_metrics,
    save_results,
)


def run_nsl_kdd_experiment(
    train_path: str = "data/raw/kdd/KDDTrain+.txt",
    test_path: str = "data/raw/kdd/KDDTest+.txt",
    n_qubits: int = 10,
    kernel_types: list = None,
    max_train_samples: int = 2000,
    max_test_samples: int = 1000,
    val_ratio: float = 0.2,
    C: float = 1.0,
    class_weighted: bool = True,
    weight_optimization: str = "auto",
    random_state: int = 42,
    results_dir: str = "results/nsl_kdd",
    verbose: bool = True,
) -> ExperimentResults:
    """
    Run complete WMK-QSVM experiment on NSL-KDD dataset.

    Parameters
    ----------
    train_path : str
        Path to KDDTrain+.txt
    test_path : str
        Path to KDDTest+.txt
    n_qubits : int
        Number of qubits (= number of selected features)
    kernel_types : list
        Quantum kernel types to use
    max_train_samples : int
        Maximum training samples to use
    max_test_samples : int
        Maximum test samples to use
    val_ratio : float
        Validation split ratio
    C : float
        SVM regularization parameter
    class_weighted : bool
        Use class-weighted SVM
    weight_optimization : str
        Weight optimization method
    random_state : int
        Random seed
    results_dir : str
        Directory to save results
    verbose : bool
        Print progress

    Returns
    -------
    results : ExperimentResults
        Complete experiment results
    """
    if kernel_types is None:
        kernel_types = ["zz", "data_reuploading", "sparse"]

    if verbose:
        print("\n" + "=" * 70)
        print(" WMK-QSVM Experiment on NSL-KDD Dataset")
        print("=" * 70)

    # Load and preprocess data
    if verbose:
        print("\n[1/4] Loading and preprocessing NSL-KDD data...")

    data = load_nsl_kdd_data(
        train_path=train_path,
        test_path=test_path,
        n_features=n_qubits,
        max_train_samples=max_train_samples,
        max_test_samples=max_test_samples,
        val_ratio=val_ratio,
        binary=True,
        random_state=random_state,
        verbose=verbose,
    )

    # Run experiment
    if verbose:
        print("\n[2/4] Running WMK-QSVM experiment...")

    runner = ExperimentRunner(
        results_dir=results_dir, run_baselines=True, verbose=verbose
    )

    results = runner.run_experiment(
        X_train=data["X_train"],
        y_train=data["y_train"],
        X_val=data["X_val"],
        y_val=data["y_val"],
        X_test=data["X_test"],
        y_test=data["y_test"],
        dataset_name="NSL-KDD",
        n_qubits=n_qubits,
        kernel_types=kernel_types,
        C=C,
        class_weighted=class_weighted,
        weight_optimization=weight_optimization,
        random_state=random_state,
    )

    # Add feature information to results
    results.additional_info["selected_features"] = data["feature_names"]
    results.additional_info["preprocessing_info"] = data["preprocessing_info"]

    # Save updated results
    if verbose:
        print("\n[3/4] Saving results...")

    results_path = Path(results_dir) / f"{results.experiment_id}_NSL-KDD_full.json"
    results.save(str(results_path))

    if verbose:
        print(f"  Results saved to: {results_path}")

    # Print final summary
    if verbose:
        print("\n[4/4] Experiment Complete!")
        print(results.summary())

    return results


def run_ablation_study(
    train_path: str = "data/raw/kdd/KDDTrain+.txt",
    test_path: str = "data/raw/kdd/KDDTest+.txt",
    n_qubits: int = 10,
    max_train_samples: int = 1000,
    results_dir: str = "results/nsl_kdd/ablation",
    verbose: bool = True,
) -> dict:
    """
    Run ablation study comparing different kernel combinations.

    Returns dictionary of results for different kernel configurations.
    """
    if verbose:
        print("\n" + "=" * 70)
        print(" WMK-QSVM Ablation Study on NSL-KDD")
        print("=" * 70)

    # Load data once
    data = load_nsl_kdd_data(
        train_path=train_path,
        test_path=test_path,
        n_features=n_qubits,
        max_train_samples=max_train_samples,
        verbose=False,
    )

    # Kernel configurations to test
    kernel_configs = [
        ["zz"],
        ["data_reuploading"],
        ["sparse"],
        ["randomized"],
        ["zz", "data_reuploading"],
        ["zz", "sparse"],
        ["data_reuploading", "sparse"],
        ["zz", "data_reuploading", "sparse"],
        ["zz", "data_reuploading", "sparse", "randomized"],
    ]

    ablation_results = {}

    for kernels in kernel_configs:
        config_name = "+".join(kernels)
        if verbose:
            print(f"\n--- Testing configuration: {config_name} ---")

        runner = ExperimentRunner(
            results_dir=results_dir, run_baselines=False, verbose=False
        )

        try:
            results = runner.run_experiment(
                X_train=data["X_train"],
                y_train=data["y_train"],
                X_val=data["X_val"],
                y_val=data["y_val"],
                X_test=data["X_test"],
                y_test=data["y_test"],
                dataset_name="NSL-KDD_ablation",
                n_qubits=n_qubits,
                kernel_types=kernels,
            )

            ablation_results[config_name] = {
                "accuracy": results.test_metrics["accuracy"],
                "f1_macro": results.test_metrics["f1_macro"],
                "kernel_weights": results.kernel_weights,
                "training_time": results.training_time_seconds,
            }

            if verbose:
                print(
                    f"  Accuracy: {results.test_metrics['accuracy']:.4f}, "
                    f"F1: {results.test_metrics['f1_macro']:.4f}"
                )

        except Exception as e:
            if verbose:
                print(f"  Failed: {e}")
            ablation_results[config_name] = {"error": str(e)}

    # Save ablation results
    save_results(ablation_results, f"{results_dir}/ablation_summary.json")

    return ablation_results


if __name__ == "__main__":
    # Run default experiment
    results = run_nsl_kdd_experiment(
        n_qubits=10, max_train_samples=2000, max_test_samples=1000, verbose=True
    )
