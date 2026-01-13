"""
Weighted Multi-Kernel QSVM (WMK-QSVM) for Network Intrusion Detection

This package implements a binary/multiclass classifier that combines multiple
quantum kernels into a single weighted kernel for network intrusion detection.

Main components:
- WMKQSVMClassifier: Main classifier class
- WMKQSVMMulticlass: One-vs-rest multiclass extension
- QuantumKernelManager: Manages multiple quantum kernels
- Data loaders for NSL-KDD and CICIDS-2017 datasets
- Experiment runner for systematic evaluation
- Visualization tools for results analysis

Usage:
    from wmk_qsvm import WMKQSVMClassifier, load_nsl_kdd_data, load_cicids_data

    # Load data
    data = load_nsl_kdd_data(n_features=10)

    # Create and train model
    model = WMKQSVMClassifier(n_qubits=10, kernel_types=['zz', 'data_reuploading', 'sparse'])
    model.fit(data['X_train'], data['y_train'], data['X_val'], data['y_val'])

    # Predict and evaluate
    metrics = model.evaluate(data['X_test'], data['y_test'])
"""

from .classifier import WMKQSVMClassifier, WMKQSVMMulticlass
from .kernels import QuantumKernelManager, get_backend_info, create_kernel
from .nsl_kdd_loader import load_nsl_kdd_data, preprocess_nsl_kdd
from .cicids_loader import load_cicids_data, preprocess_cicids
from .experiments import ExperimentRunner, ExperimentResults, quick_experiment
from .optimization import optimize_kernel_weights
from .utils import (
    compute_metrics,
    print_metrics,
    select_features_mi,
    get_class_weights,
    compute_sample_weights,
    save_results,
    load_results,
    min_max_scale,
)
from .visualization import (
    plot_kernel_weights,
    plot_confusion_matrix,
    plot_performance_comparison,
    plot_kernel_matrix,
    plot_training_history,
    plot_ablation_study,
    create_results_report,
)

__version__ = "1.0.0"
__all__ = [
    # Classifiers
    "WMKQSVMClassifier",
    "WMKQSVMMulticlass",
    # Kernels
    "QuantumKernelManager",
    "get_backend_info",
    "create_kernel",
    # Data loaders
    "load_nsl_kdd_data",
    "preprocess_nsl_kdd",
    "load_cicids_data",
    "preprocess_cicids",
    # Experiments
    "ExperimentRunner",
    "ExperimentResults",
    "quick_experiment",
    # Optimization
    "optimize_kernel_weights",
    # Utilities
    "compute_metrics",
    "print_metrics",
    "select_features_mi",
    "get_class_weights",
    "compute_sample_weights",
    "save_results",
    "load_results",
    "min_max_scale",
    # Visualization
    "plot_kernel_weights",
    "plot_confusion_matrix",
    "plot_performance_comparison",
    "plot_kernel_matrix",
    "plot_training_history",
    "plot_ablation_study",
    "create_results_report",
]
