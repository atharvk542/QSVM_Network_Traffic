"""
CICIDS-2017 Experiment Script for WMK-QSVM

This script runs a complete WMK-QSVM experiment on the CICIDS-2017 dataset.
Results are saved and can be used for analysis and visualization.

Usage:
    python run_cicids_experiment.py

Or import and use programmatically:
    from wmk_qsvm.run_cicids_experiment import run_cicids_experiment
    results = run_cicids_experiment(n_qubits=10)
"""

import numpy as np
import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from wmk_qsvm import (
    WMKQSVMClassifier,
    load_cicids_data,
    ExperimentRunner,
    ExperimentResults,
    compute_metrics,
    save_results,
)


def run_cicids_experiment(
    data_path: str = "data/raw/cicids/*.csv",
    n_qubits: int = 10,
    kernel_types: list = None,
    max_samples: int = 3000,
    val_ratio: float = 0.2,
    test_ratio: float = 0.2,
    C: float = 1.0,
    class_weighted: bool = True,
    weight_optimization: str = "auto",
    balance_classes: bool = True,
    random_state: int = 42,
    results_dir: str = "results/cicids",
    verbose: bool = True,
) -> ExperimentResults:
    """
    Run complete WMK-QSVM experiment on CICIDS-2017 dataset.

    Parameters
    ----------
    data_path : str
        Glob pattern for CSV files
    n_qubits : int
        Number of qubits (= number of selected features)
    kernel_types : list
        Quantum kernel types to use
    max_samples : int
        Maximum total samples to use
    val_ratio : float
        Validation split ratio
    test_ratio : float
        Test split ratio
    C : float
        SVM regularization parameter
    class_weighted : bool
        Use class-weighted SVM
    weight_optimization : str
        Weight optimization method
    balance_classes : bool
        Balance classes during sampling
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
        print(" WMK-QSVM Experiment on CICIDS-2017 Dataset")
        print("=" * 70)

    # Load and preprocess data
    if verbose:
        print("\n[1/4] Loading and preprocessing CICIDS-2017 data...")

    data = load_cicids_data(
        data_path=data_path,
        n_features=n_qubits,
        max_samples=max_samples,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        binary=True,
        balance_classes=balance_classes,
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
        dataset_name="CICIDS-2017",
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

    results_path = Path(results_dir) / f"{results.experiment_id}_CICIDS-2017_full.json"
    results.save(str(results_path))

    if verbose:
        print(f"  Results saved to: {results_path}")

    # Print final summary
    if verbose:
        print("\n[4/4] Experiment Complete!")
        print(results.summary())

    return results


def run_attack_type_analysis(
    data_path: str = "data/raw/cicids/*.csv",
    n_qubits: int = 10,
    max_samples_per_type: int = 500,
    results_dir: str = "results/cicids/attack_analysis",
    verbose: bool = True,
) -> dict:
    """
    Run analysis on different attack types in CICIDS-2017.

    Tests model performance on different attack categories.
    """
    import pandas as pd
    import glob

    if verbose:
        print("\n" + "=" * 70)
        print(" WMK-QSVM Attack Type Analysis on CICIDS-2017")
        print("=" * 70)

    # Load all data
    csv_files = glob.glob(data_path)
    dfs = []
    for f in csv_files:
        try:
            df = pd.read_csv(f, low_memory=False)
            df.columns = df.columns.str.strip()
            if "Label" in df.columns:
                dfs.append(df)
        except:
            pass

    df_all = pd.concat(dfs, ignore_index=True)
    df_all["Label"] = df_all["Label"].str.strip()

    # Get attack types
    attack_types = df_all["Label"].unique()
    attack_types = [a for a in attack_types if "BENIGN" not in str(a).upper()]

    if verbose:
        print(f"  Found {len(attack_types)} attack types")

    attack_results = {}

    for attack_type in attack_types:
        if verbose:
            print(f"\n--- Analyzing: {attack_type} ---")

        # Filter data for this attack type vs benign
        df_attack = df_all[df_all["Label"] == attack_type]
        df_benign = df_all[df_all["Label"].str.upper() == "BENIGN"]

        if len(df_attack) < 50:
            if verbose:
                print(f"  Skipping: only {len(df_attack)} samples")
            continue

        # Sample data
        n_attack = min(len(df_attack), max_samples_per_type)
        n_benign = min(len(df_benign), max_samples_per_type)

        df_subset = pd.concat(
            [
                df_attack.sample(n_attack, random_state=42),
                df_benign.sample(n_benign, random_state=42),
            ],
            ignore_index=True,
        )

        try:
            # Create temporary files and run experiment
            # This is a simplified version - full implementation would
            # properly preprocess and run the experiment

            attack_results[attack_type] = {"n_samples": n_attack, "status": "pending"}

        except Exception as e:
            attack_results[attack_type] = {"error": str(e)}

    return attack_results


def run_ablation_study(
    data_path: str = "data/raw/cicids/*.csv",
    n_qubits: int = 10,
    max_samples: int = 2000,
    results_dir: str = "results/cicids/ablation",
    verbose: bool = True,
) -> dict:
    """
    Run ablation study comparing different kernel combinations on CICIDS-2017.
    """
    if verbose:
        print("\n" + "=" * 70)
        print(" WMK-QSVM Ablation Study on CICIDS-2017")
        print("=" * 70)

    # Load data once
    data = load_cicids_data(
        data_path=data_path, n_features=n_qubits, max_samples=max_samples, verbose=False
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
                dataset_name="CICIDS-2017_ablation",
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
    Path(results_dir).mkdir(parents=True, exist_ok=True)
    save_results(ablation_results, f"{results_dir}/ablation_summary.json")

    return ablation_results


if __name__ == "__main__":
    # Run default experiment
    results = run_cicids_experiment(n_qubits=10, max_samples=3000, verbose=True)
