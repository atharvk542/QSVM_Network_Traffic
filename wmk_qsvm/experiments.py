"""
Experiment Runner for WMK-QSVM

This module provides:
- ExperimentRunner for systematic experiments
- ExperimentResults for storing and analyzing results
- Comparison with baseline methods
"""

import numpy as np
import time
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass, field, asdict
from pathlib import Path
from datetime import datetime
import json

from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, f1_score

from .classifier import WMKQSVMClassifier, WMKQSVMMulticlass
from .utils import (
    compute_metrics,
    print_metrics,
    save_results,
    load_results,
    generate_experiment_id,
)


@dataclass
class ExperimentResults:
    """
    Container for experiment results.

    Stores all relevant information from an experiment including
    metrics, timing, and model configuration.
    """

    experiment_id: str
    timestamp: str
    dataset: str
    model_type: str

    # Model configuration
    n_qubits: int
    kernel_types: List[str]
    kernel_weights: Dict[str, float]

    # Training info
    training_time_seconds: float
    n_train_samples: int
    n_val_samples: int
    n_test_samples: int

    # Metrics
    train_metrics: Dict[str, Any] = field(default_factory=dict)
    val_metrics: Dict[str, Any] = field(default_factory=dict)
    test_metrics: Dict[str, Any] = field(default_factory=dict)

    # Baseline comparisons
    baseline_results: Dict[str, Dict[str, Any]] = field(default_factory=dict)

    # Additional info
    additional_info: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict:
        """Convert to dictionary."""
        return asdict(self)

    def save(self, filepath: str):
        """Save results to file."""
        save_results(self.to_dict(), filepath)

    @classmethod
    def load(cls, filepath: str) -> "ExperimentResults":
        """Load results from file."""
        data = load_results(filepath)
        return cls(**data)

    def summary(self) -> str:
        """Generate human-readable summary."""
        lines = [
            f"\n{'=' * 60}",
            f" Experiment: {self.experiment_id}",
            f"{'=' * 60}",
            f"  Dataset: {self.dataset}",
            f"  Model: {self.model_type}",
            f"  Qubits: {self.n_qubits}",
            f"  Kernels: {self.kernel_types}",
            f"  Training time: {self.training_time_seconds:.2f}s",
            f"\n  Test Results:",
            f"    Accuracy: {self.test_metrics.get('accuracy', 'N/A'):.4f}",
            f"    F1 (macro): {self.test_metrics.get('f1_macro', 'N/A'):.4f}",
            f"    F1 (weighted): {self.test_metrics.get('f1_weighted', 'N/A'):.4f}",
        ]

        if self.baseline_results:
            lines.append("\n  Baseline Comparisons:")
            for name, metrics in self.baseline_results.items():
                lines.append(
                    f"    {name}: Acc={metrics.get('accuracy', 0):.4f}, "
                    f"F1={metrics.get('f1_macro', 0):.4f}"
                )

        lines.append(f"{'=' * 60}")

        return "\n".join(lines)


class ExperimentRunner:
    """
    Runner for systematic WMK-QSVM experiments.

    Handles:
    - Model training and evaluation
    - Baseline comparisons
    - Results storage and analysis

    Parameters
    ----------
    results_dir : str, default='results'
        Directory to save results
    run_baselines : bool, default=True
        Whether to run baseline comparisons
    verbose : bool, default=True
        Print progress information
    """

    def __init__(
        self,
        results_dir: str = "results",
        run_baselines: bool = True,
        verbose: bool = True,
    ):
        self.results_dir = Path(results_dir)
        self.results_dir.mkdir(parents=True, exist_ok=True)
        self.run_baselines = run_baselines
        self.verbose = verbose

        self.experiment_history: List[ExperimentResults] = []

    def run_experiment(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        X_test: np.ndarray,
        y_test: np.ndarray,
        dataset_name: str,
        n_qubits: int = None,
        kernel_types: List[str] = None,
        C: float = 1.0,
        class_weighted: bool = True,
        weight_optimization: str = "auto",
        multiclass: bool = False,
        random_state: int = 42,
        **model_kwargs,
    ) -> ExperimentResults:
        """
        Run a complete WMK-QSVM experiment.

        Parameters
        ----------
        X_train, y_train : Training data and labels
        X_val, y_val : Validation data and labels
        X_test, y_test : Test data and labels
        dataset_name : Name of the dataset
        n_qubits : Number of qubits (default: number of features)
        kernel_types : List of kernel types to use
        C : SVM regularization parameter
        class_weighted : Use class-weighted SVM
        weight_optimization : Weight optimization method
        multiclass : Use multiclass classifier
        random_state : Random seed
        **model_kwargs : Additional model arguments

        Returns
        -------
        results : ExperimentResults
            Complete experiment results
        """
        experiment_id = generate_experiment_id()

        if n_qubits is None:
            n_qubits = X_train.shape[1]

        if kernel_types is None:
            kernel_types = ["zz", "data_reuploading", "sparse"]

        if self.verbose:
            print(f"\n{'#' * 60}")
            print(f" Starting Experiment: {experiment_id}")
            print(f"{'#' * 60}")
            print(f"  Dataset: {dataset_name}")
            print(f"  Qubits: {n_qubits}")
            print(f"  Kernels: {kernel_types}")

        # Create model
        if multiclass or len(np.unique(y_train)) > 2:
            model = WMKQSVMMulticlass(
                n_qubits=n_qubits,
                kernel_types=kernel_types,
                C=C,
                class_weighted=class_weighted,
                weight_optimization=weight_optimization,
                random_state=random_state,
                verbose=self.verbose,
                **model_kwargs,
            )
        else:
            model = WMKQSVMClassifier(
                n_qubits=n_qubits,
                kernel_types=kernel_types,
                C=C,
                class_weighted=class_weighted,
                weight_optimization=weight_optimization,
                random_state=random_state,
                verbose=self.verbose,
                **model_kwargs,
            )

        # Train model
        start_time = time.time()
        model.fit(X_train, y_train, X_val, y_val)
        training_time = time.time() - start_time

        # Evaluate on all splits
        if self.verbose:
            print(f"\n--- Evaluating on Test Set ---")

        train_metrics = model.evaluate(X_train, y_train, print_results=False)
        val_metrics = model.evaluate(X_val, y_val, print_results=False)
        test_metrics = model.evaluate(X_test, y_test, print_results=self.verbose)

        # Get kernel weights
        if hasattr(model, "get_kernel_weights"):
            kernel_weights = model.get_kernel_weights()
        else:
            kernel_weights = {}

        # Run baseline comparisons
        baseline_results = {}
        if self.run_baselines:
            baseline_results = self._run_baselines(
                X_train, y_train, X_test, y_test, C, random_state
            )

        # Create results object
        results = ExperimentResults(
            experiment_id=experiment_id,
            timestamp=datetime.now().isoformat(),
            dataset=dataset_name,
            model_type="WMKQSVMMulticlass" if multiclass else "WMKQSVMClassifier",
            n_qubits=n_qubits,
            kernel_types=kernel_types,
            kernel_weights=kernel_weights,
            training_time_seconds=training_time,
            n_train_samples=len(X_train),
            n_val_samples=len(X_val),
            n_test_samples=len(X_test),
            train_metrics=train_metrics,
            val_metrics=val_metrics,
            test_metrics=test_metrics,
            baseline_results=baseline_results,
            additional_info={
                "C": C,
                "class_weighted": class_weighted,
                "weight_optimization": weight_optimization,
                "random_state": random_state,
                **model_kwargs,
            },
        )

        # Save results
        results_path = self.results_dir / f"{experiment_id}_{dataset_name}.json"
        results.save(str(results_path))

        # Store in history
        self.experiment_history.append(results)

        if self.verbose:
            print(results.summary())

        return results

    def _run_baselines(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_test: np.ndarray,
        y_test: np.ndarray,
        C: float,
        random_state: int,
    ) -> Dict[str, Dict[str, Any]]:
        """Run baseline classifier comparisons."""
        if self.verbose:
            print(f"\n--- Running Baseline Comparisons ---")

        baseline_results = {}

        # Classical SVM with RBF kernel
        try:
            if self.verbose:
                print("  Training Classical SVM (RBF)...")

            svm_rbf = SVC(
                kernel="rbf", C=C, class_weight="balanced", random_state=random_state
            )
            svm_rbf.fit(X_train, y_train)
            y_pred_rbf = svm_rbf.predict(X_test)

            baseline_results["SVM_RBF"] = compute_metrics(y_test, y_pred_rbf)

            if self.verbose:
                print(
                    f"    SVM (RBF) - Acc: {baseline_results['SVM_RBF']['accuracy']:.4f}, "
                    f"F1: {baseline_results['SVM_RBF']['f1_macro']:.4f}"
                )
        except Exception as e:
            if self.verbose:
                print(f"    SVM (RBF) failed: {e}")

        # Classical SVM with Linear kernel
        try:
            if self.verbose:
                print("  Training Classical SVM (Linear)...")

            svm_linear = SVC(
                kernel="linear", C=C, class_weight="balanced", random_state=random_state
            )
            svm_linear.fit(X_train, y_train)
            y_pred_linear = svm_linear.predict(X_test)

            baseline_results["SVM_Linear"] = compute_metrics(y_test, y_pred_linear)

            if self.verbose:
                print(
                    f"    SVM (Linear) - Acc: {baseline_results['SVM_Linear']['accuracy']:.4f}, "
                    f"F1: {baseline_results['SVM_Linear']['f1_macro']:.4f}"
                )
        except Exception as e:
            if self.verbose:
                print(f"    SVM (Linear) failed: {e}")

        # Classical SVM with Polynomial kernel
        try:
            if self.verbose:
                print("  Training Classical SVM (Polynomial)...")

            svm_poly = SVC(
                kernel="poly",
                degree=3,
                C=C,
                class_weight="balanced",
                random_state=random_state,
            )
            svm_poly.fit(X_train, y_train)
            y_pred_poly = svm_poly.predict(X_test)

            baseline_results["SVM_Poly"] = compute_metrics(y_test, y_pred_poly)

            if self.verbose:
                print(
                    f"    SVM (Poly) - Acc: {baseline_results['SVM_Poly']['accuracy']:.4f}, "
                    f"F1: {baseline_results['SVM_Poly']['f1_macro']:.4f}"
                )
        except Exception as e:
            if self.verbose:
                print(f"    SVM (Poly) failed: {e}")

        return baseline_results

    def compare_experiments(self, experiment_ids: List[str] = None) -> Dict[str, Any]:
        """
        Compare multiple experiments.

        Parameters
        ----------
        experiment_ids : list of str, optional
            Experiment IDs to compare. If None, compares all in history.

        Returns
        -------
        comparison : dict
            Comparison summary
        """
        if experiment_ids is None:
            experiments = self.experiment_history
        else:
            experiments = [
                e for e in self.experiment_history if e.experiment_id in experiment_ids
            ]

        if not experiments:
            return {}

        comparison = {
            "experiments": [e.experiment_id for e in experiments],
            "metrics": {},
        }

        for metric in ["accuracy", "f1_macro", "f1_weighted"]:
            values = [e.test_metrics.get(metric, 0) for e in experiments]
            comparison["metrics"][metric] = {
                "values": values,
                "mean": np.mean(values),
                "std": np.std(values),
                "best_experiment": experiments[np.argmax(values)].experiment_id,
            }

        return comparison

    def load_experiment(self, filepath: str) -> ExperimentResults:
        """Load a saved experiment."""
        results = ExperimentResults.load(filepath)
        self.experiment_history.append(results)
        return results


def quick_experiment(
    data: Dict[str, Any],
    dataset_name: str,
    n_qubits: int = 10,
    kernel_types: List[str] = None,
    verbose: bool = True,
) -> ExperimentResults:
    """
    Convenience function for quick experiments.

    Parameters
    ----------
    data : dict
        Dictionary with X_train, X_val, X_test, y_train, y_val, y_test
    dataset_name : str
        Name of the dataset
    n_qubits : int
        Number of qubits
    kernel_types : list of str
        Kernel types to use
    verbose : bool
        Print progress

    Returns
    -------
    results : ExperimentResults
    """
    runner = ExperimentRunner(verbose=verbose)

    return runner.run_experiment(
        X_train=data["X_train"],
        y_train=data["y_train"],
        X_val=data["X_val"],
        y_val=data["y_val"],
        X_test=data["X_test"],
        y_test=data["y_test"],
        dataset_name=dataset_name,
        n_qubits=n_qubits,
        kernel_types=kernel_types,
    )
