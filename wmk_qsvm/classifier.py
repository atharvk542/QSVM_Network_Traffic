"""
WMK-QSVM Classifier

Main classifier class that combines multiple quantum kernels with learned weights.
"""

import numpy as np
from typing import List, Dict, Optional, Any, Tuple
from sklearn.svm import SVC
from sklearn.base import BaseEstimator, ClassifierMixin
import warnings
import time

from .kernels import QuantumKernelManager, get_backend_info
from .optimization import optimize_kernel_weights
from .utils import compute_sample_weights, compute_metrics, print_metrics


class WMKQSVMClassifier(BaseEstimator, ClassifierMixin):
    """
    Weighted Multi-Kernel Quantum SVM Classifier.

    This classifier combines multiple quantum kernels using learned weights
    for improved classification performance on imbalanced datasets.

    Key features:
    - Multiple quantum kernel types (ZZ, data reuploading, sparse, randomized)
    - Learnable kernel weights via grid search or evolutionary optimization
    - Class-weighted SVM for handling imbalanced data
    - One-vs-rest multiclass extension

    Parameters
    ----------
    n_qubits : int
        Number of qubits (must equal number of features)
    kernel_types : list of str
        Quantum kernel types to use. Options:
        - 'zz' or 'shallow_zz': Shallow ZZ feature map
        - 'data_reuploading' or 'reuploading': Data re-uploading feature map
        - 'sparse' or 'sparse_entanglement': Sparse entanglement map
        - 'randomized' or 'random': Randomized parameterized map
    kernel_configs : dict, optional
        Additional configuration for each kernel type
    C : float, default=1.0
        SVM regularization parameter
    class_weighted : bool, default=True
        Whether to use class-weighted SVM
    weight_optimization : str, default='auto'
        Weight optimization method: 'grid', 'evolutionary', or 'auto'
    optimization_metric : str, default='f1_macro'
        Metric to optimize: 'f1_macro', 'f1_weighted', 'balanced_accuracy'
    random_state : int, default=42
        Random seed for reproducibility
    verbose : bool, default=True
        Print progress information

    Attributes
    ----------
    kernel_manager_ : QuantumKernelManager
        Manager for quantum kernels
    kernel_weights_ : ndarray
        Learned kernel weights
    svm_ : SVC
        Trained SVM classifier
    classes_ : ndarray
        Unique class labels
    is_fitted_ : bool
        Whether the classifier has been fitted
    training_info_ : dict
        Information about the training process
    """

    def __init__(
        self,
        n_qubits: int,
        kernel_types: List[str] = None,
        kernel_configs: Dict[str, dict] = None,
        C: float = 1.0,
        class_weighted: bool = True,
        weight_optimization: str = "auto",
        optimization_metric: str = "f1_macro",
        random_state: int = 42,
        verbose: bool = True,
    ):
        self.n_qubits = n_qubits
        self.kernel_types = kernel_types or ["zz", "data_reuploading", "sparse"]
        self.kernel_configs = kernel_configs or {}
        self.C = C
        self.class_weighted = class_weighted
        self.weight_optimization = weight_optimization
        self.optimization_metric = optimization_metric
        self.random_state = random_state
        self.verbose = verbose

        # Will be set during fit
        self.kernel_manager_ = None
        self.kernel_weights_ = None
        self.svm_ = None
        self.classes_ = None
        self.is_fitted_ = False
        self.training_info_ = {}

        # Stored data for prediction
        self.X_train_ = None
        self.y_train_ = None

    def _validate_data(self, X: np.ndarray, y: np.ndarray = None):
        """Validate input data."""
        X = np.asarray(X, dtype=np.float64)

        if X.ndim != 2:
            raise ValueError(f"X must be 2D, got shape {X.shape}")

        if X.shape[1] != self.n_qubits:
            raise ValueError(
                f"X has {X.shape[1]} features but n_qubits={self.n_qubits}"
            )

        if y is not None:
            y = np.asarray(y)
            if len(y) != len(X):
                raise ValueError(f"X has {len(X)} samples but y has {len(y)}")

        return X, y

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray = None,
        y_val: np.ndarray = None,
    ) -> "WMKQSVMClassifier":
        """
        Fit the WMK-QSVM classifier.

        Parameters
        ----------
        X_train : ndarray of shape (n_samples, n_features)
            Training data
        y_train : ndarray of shape (n_samples,)
            Training labels
        X_val : ndarray of shape (n_val_samples, n_features), optional
            Validation data for weight optimization
        y_val : ndarray of shape (n_val_samples,), optional
            Validation labels

        Returns
        -------
        self : WMKQSVMClassifier
            Fitted classifier
        """
        start_time = time.time()

        # Validate data
        X_train, y_train = self._validate_data(X_train, y_train)

        if X_val is not None:
            X_val, y_val = self._validate_data(X_val, y_val)
        else:
            # Use part of training data for validation if not provided
            from sklearn.model_selection import train_test_split

            X_train, X_val, y_train, y_val = train_test_split(
                X_train,
                y_train,
                test_size=0.2,
                stratify=y_train,
                random_state=self.random_state,
            )

        self.classes_ = np.unique(y_train)

        if self.verbose:
            backend_info = get_backend_info()
            print(f"\n{'=' * 60}")
            print(f" WMK-QSVM Training")
            print(f"{'=' * 60}")
            print(f"  Backend: {backend_info['backend']}")
            print(f"  Qubits: {self.n_qubits}")
            print(f"  Kernel types: {self.kernel_types}")
            print(f"  Training samples: {len(X_train)}")
            print(f"  Validation samples: {len(X_val)}")
            print(f"  Classes: {self.classes_}")

        # Store training data for prediction
        self.X_train_ = X_train.copy()
        self.y_train_ = y_train.copy()

        # Initialize kernel manager
        self.kernel_manager_ = QuantumKernelManager(
            n_qubits=self.n_qubits,
            kernel_types=self.kernel_types,
            kernel_configs=self.kernel_configs,
        )

        # Set sparse entanglement pairs based on feature correlations
        self.kernel_manager_.set_sparse_entanglement_pairs(X_train)

        # Compute training kernel matrices
        if self.verbose:
            print(f"\n--- Computing Training Kernel Matrices ---")

        kernel_matrices_train = self.kernel_manager_.compute_all_kernel_matrices(
            X_train, verbose=self.verbose
        )

        # Compute validation kernel matrices
        if self.verbose:
            print(f"\n--- Computing Validation Kernel Matrices ---")

        kernel_matrices_val = {}
        for ktype, kernel in self.kernel_manager_.kernels.items():
            K_val = kernel.compute_kernel_matrix(X_val, X_train, verbose=False)
            # Normalize using training diagonal mean
            diag_mean = np.mean(np.diag(kernel_matrices_train[ktype]))
            if diag_mean > 1e-10:
                K_val = K_val / diag_mean
            kernel_matrices_val[ktype] = K_val

        # Optimize kernel weights
        if self.verbose:
            print(f"\n--- Optimizing Kernel Weights ---")

        kernel_order = self.kernel_manager_.get_kernel_names()

        self.kernel_weights_, best_score, opt_info = optimize_kernel_weights(
            kernel_matrices_train=kernel_matrices_train,
            kernel_matrices_val=kernel_matrices_val,
            y_train=y_train,
            y_val=y_val,
            kernel_order=kernel_order,
            method=self.weight_optimization,
            C=self.C,
            class_weighted=self.class_weighted,
            metric=self.optimization_metric,
            random_state=self.random_state,
            verbose=self.verbose,
        )

        # Combine kernels with optimal weights
        K_combined = sum(
            w * kernel_matrices_train[k]
            for w, k in zip(self.kernel_weights_, kernel_order)
        )

        # Train final SVM
        if self.verbose:
            print(f"\n--- Training Final SVM ---")

        sample_weights = (
            compute_sample_weights(y_train, self.C) if self.class_weighted else None
        )

        self.svm_ = SVC(kernel="precomputed", C=self.C)
        self.svm_.fit(K_combined, y_train, sample_weight=sample_weights)

        # Store training info
        training_time = time.time() - start_time
        self.training_info_ = {
            "training_time_seconds": training_time,
            "kernel_weights": dict(zip(kernel_order, self.kernel_weights_.tolist())),
            "validation_score": best_score,
            "optimization_info": opt_info,
            "n_support_vectors": len(self.svm_.support_),
            "support_vector_indices": self.svm_.support_.tolist(),
        }

        self.is_fitted_ = True

        if self.verbose:
            print(f"\n{'=' * 60}")
            print(f" Training Complete")
            print(f"{'=' * 60}")
            print(f"  Training time: {training_time:.2f} seconds")
            print(f"  Best validation {self.optimization_metric}: {best_score:.4f}")
            print(f"  Kernel weights: {dict(zip(kernel_order, self.kernel_weights_))}")
            print(f"  Support vectors: {len(self.svm_.support_)}")

        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict class labels for samples in X.

        Parameters
        ----------
        X : ndarray of shape (n_samples, n_features)
            Test samples

        Returns
        -------
        y_pred : ndarray of shape (n_samples,)
            Predicted class labels
        """
        if not self.is_fitted_:
            raise ValueError("Classifier has not been fitted. Call fit() first.")

        X, _ = self._validate_data(X)

        # Compute test kernel matrix
        K_test = self._compute_test_kernel(X)

        return self.svm_.predict(K_test)

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        """
        Compute decision function values for samples in X.

        Parameters
        ----------
        X : ndarray of shape (n_samples, n_features)
            Test samples

        Returns
        -------
        decision : ndarray of shape (n_samples,) or (n_samples, n_classes)
            Decision function values
        """
        if not self.is_fitted_:
            raise ValueError("Classifier has not been fitted. Call fit() first.")

        X, _ = self._validate_data(X)
        K_test = self._compute_test_kernel(X)

        return self.svm_.decision_function(K_test)

    def _compute_test_kernel(self, X_test: np.ndarray) -> np.ndarray:
        """Compute combined kernel matrix for test samples."""
        kernel_order = self.kernel_manager_.get_kernel_names()
        K_combined = None

        for i, ktype in enumerate(kernel_order):
            kernel = self.kernel_manager_.kernels[ktype]
            K_test = kernel.compute_kernel_matrix(X_test, self.X_train_, verbose=False)

            # Normalize using training diagonal mean
            if ktype in self.kernel_manager_.kernel_matrices:
                diag_mean = np.mean(
                    np.diag(self.kernel_manager_.kernel_matrices[ktype])
                )
                if diag_mean > 1e-10:
                    K_test = K_test / diag_mean

            weighted_K = self.kernel_weights_[i] * K_test

            if K_combined is None:
                K_combined = weighted_K
            else:
                K_combined = K_combined + weighted_K

        return K_combined

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        """
        Return the mean accuracy on the given test data and labels.

        Parameters
        ----------
        X : ndarray of shape (n_samples, n_features)
            Test samples
        y : ndarray of shape (n_samples,)
            True labels

        Returns
        -------
        score : float
            Mean accuracy
        """
        y_pred = self.predict(X)
        return np.mean(y_pred == y)

    def evaluate(
        self, X: np.ndarray, y: np.ndarray, print_results: bool = True
    ) -> Dict[str, Any]:
        """
        Evaluate classifier with comprehensive metrics.

        Parameters
        ----------
        X : ndarray of shape (n_samples, n_features)
            Test samples
        y : ndarray of shape (n_samples,)
            True labels
        print_results : bool, default=True
            Whether to print results

        Returns
        -------
        metrics : dict
            Dictionary of evaluation metrics
        """
        y_pred = self.predict(X)

        # Get decision values for ROC-AUC
        try:
            y_score = self.decision_function(X)
        except:
            y_score = None

        metrics = compute_metrics(y, y_pred, y_score)

        if print_results:
            print_metrics(metrics, title="WMK-QSVM Evaluation Results")

        return metrics

    def get_kernel_weights(self) -> Dict[str, float]:
        """Get learned kernel weights as a dictionary."""
        if not self.is_fitted_:
            return {}

        kernel_order = self.kernel_manager_.get_kernel_names()
        return dict(zip(kernel_order, self.kernel_weights_.tolist()))

    def get_training_info(self) -> Dict[str, Any]:
        """Get information about the training process."""
        return self.training_info_.copy()


class WMKQSVMMulticlass(BaseEstimator, ClassifierMixin):
    """
    One-vs-Rest multiclass extension of WMK-QSVM.

    This class trains K binary WMK-QSVM classifiers for K classes
    using the one-vs-rest strategy.

    Parameters
    ----------
    n_qubits : int
        Number of qubits
    kernel_types : list of str
        Quantum kernel types to use
    share_weights : bool, default=True
        If True, learn shared kernel weights across all classifiers
    **kwargs : dict
        Additional arguments passed to WMKQSVMClassifier

    Attributes
    ----------
    classifiers_ : dict
        Dictionary of binary classifiers for each class
    classes_ : ndarray
        Unique class labels
    kernel_weights_ : ndarray
        Shared kernel weights (if share_weights=True)
    """

    def __init__(
        self,
        n_qubits: int,
        kernel_types: List[str] = None,
        share_weights: bool = True,
        **kwargs,
    ):
        self.n_qubits = n_qubits
        self.kernel_types = kernel_types or ["zz", "data_reuploading", "sparse"]
        self.share_weights = share_weights
        self.kwargs = kwargs

        self.classifiers_ = {}
        self.classes_ = None
        self.kernel_weights_ = None
        self.is_fitted_ = False

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray = None,
        y_val: np.ndarray = None,
    ) -> "WMKQSVMMulticlass":
        """Fit one-vs-rest classifiers."""
        self.classes_ = np.unique(y_train)
        n_classes = len(self.classes_)

        verbose = self.kwargs.get("verbose", True)

        if verbose:
            print(f"\n{'=' * 60}")
            print(f" WMK-QSVM Multiclass (One-vs-Rest)")
            print(f"{'=' * 60}")
            print(f"  Classes: {self.classes_}")
            print(f"  Training {n_classes} binary classifiers...")

        # Train binary classifier for each class
        for cls in self.classes_:
            if verbose:
                print(f"\n--- Training classifier for class {cls} ---")

            # Create binary labels
            y_binary = np.where(y_train == cls, 1, -1)
            y_val_binary = np.where(y_val == cls, 1, -1) if y_val is not None else None

            # Create and train classifier
            clf = WMKQSVMClassifier(
                n_qubits=self.n_qubits, kernel_types=self.kernel_types, **self.kwargs
            )
            clf.fit(X_train, y_binary, X_val, y_val_binary)

            self.classifiers_[cls] = clf

        # Store shared kernel weights from first classifier
        if self.share_weights:
            first_cls = self.classes_[0]
            self.kernel_weights_ = self.classifiers_[first_cls].kernel_weights_

        self.is_fitted_ = True

        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict class labels using argmax over decision functions."""
        if not self.is_fitted_:
            raise ValueError("Classifier has not been fitted. Call fit() first.")

        # Get decision values for each class
        decision_values = np.zeros((len(X), len(self.classes_)))

        for i, cls in enumerate(self.classes_):
            decision_values[:, i] = self.classifiers_[cls].decision_function(X)

        # Return class with highest decision value
        return self.classes_[np.argmax(decision_values, axis=1)]

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Predict class probabilities using softmax over decision values.

        Note: These are not true probabilities, just softmax-normalized
        decision values.
        """
        if not self.is_fitted_:
            raise ValueError("Classifier has not been fitted. Call fit() first.")

        decision_values = np.zeros((len(X), len(self.classes_)))

        for i, cls in enumerate(self.classes_):
            decision_values[:, i] = self.classifiers_[cls].decision_function(X)

        # Softmax normalization
        exp_values = np.exp(
            decision_values - np.max(decision_values, axis=1, keepdims=True)
        )
        return exp_values / np.sum(exp_values, axis=1, keepdims=True)

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        """Return mean accuracy."""
        return np.mean(self.predict(X) == y)

    def evaluate(
        self, X: np.ndarray, y: np.ndarray, print_results: bool = True
    ) -> Dict[str, Any]:
        """Evaluate with comprehensive metrics."""
        y_pred = self.predict(X)
        metrics = compute_metrics(y, y_pred)

        if print_results:
            print_metrics(metrics, title="WMK-QSVM Multiclass Results")

        return metrics
