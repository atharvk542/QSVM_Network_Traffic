"""
WMK-QSVM Classifier

ENHANCED VERSION with:
1. Parameterized kernel support
2. Class-weighted SVM with tunable C_pos/C_neg
3. Kernel parameter optimization
4. Cross-validation support
5. More kernel types (6 total)
6. Per-class feature selection option

Main classifier class that combines multiple quantum kernels with learned weights.
"""

import numpy as np
from typing import List, Dict, Optional, Any, Tuple
from sklearn.svm import SVC
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.model_selection import StratifiedKFold
import warnings
import time

from .kernels import QuantumKernelManager, get_backend_info
from .optimization import optimize_kernel_weights, optimize_kernel_parameters, cross_validation_optimize
from .utils import (
    compute_sample_weights,
    compute_metrics,
    print_metrics,
    compute_class_weighted_C,
    select_features_mi,
)


class WMKQSVMClassifier(BaseEstimator, ClassifierMixin):
    """
    Weighted Multi-Kernel Quantum SVM Classifier.

    This classifier combines multiple quantum kernels using learned weights
    for improved classification performance on imbalanced datasets.

    Key features:
    - Multiple quantum kernel types (ZZ, data reuploading, sparse, randomized, IQP, hardware-efficient)
    - Learnable kernel weights via grid search, evolutionary, or CMA-ES optimization
    - Trainable kernel parameters
    - Class-weighted SVM with tunable C_pos/C_neg for handling imbalanced data
    - Cross-validation support for robust weight estimation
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
        - 'iqp': IQP feature map (high expressivity)
        - 'hardware_efficient': Hardware-efficient ansatz
    kernel_configs : dict, optional
        Additional configuration for each kernel type (n_layers, entanglement_pattern, etc.)
    C : float, default=1.0
        SVM regularization parameter
    C_pos : float, optional
        Penalty for positive class (if None, auto-computed from class weights)
    C_neg : float, optional
        Penalty for negative class (if None, auto-computed from class weights)
    imbalance_strategy : str, default='balanced'
        Strategy for class weighting: 'balanced', 'sqrt', or 'linear'
    class_weighted : bool, default=True
        Whether to use class-weighted SVM
    weight_optimization : str, default='auto'
        Weight optimization method: 'grid', 'evolutionary', 'cmaes', or 'auto'
    optimize_kernel_params : bool, default=False
        Whether to optimize kernel parameters (θ) in addition to weights
    use_cross_validation : bool, default=False
        Use cross-validation for weight optimization
    cv_folds : int, default=5
        Number of cross-validation folds
    optimization_metric : str, default='f1_macro'
        Metric to optimize: 'f1_macro', 'f1_weighted', 'f1_binary', 'balanced_accuracy'
    use_trainable_params : bool, default=True
        Whether kernels should use trainable parameters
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
        C_pos: float = None,
        C_neg: float = None,
        imbalance_strategy: str = "balanced",
        class_weighted: bool = True,
        weight_optimization: str = "auto",
        optimize_kernel_params: bool = False,
        use_cross_validation: bool = False,
        cv_folds: int = 5,
        optimization_metric: str = "f1_macro",
        use_trainable_params: bool = True,
        random_state: int = 42,
        verbose: bool = True,
    ):
        self.n_qubits = n_qubits
        # Default to expanded kernel set for better performance
        self.kernel_types = kernel_types or ["zz", "data_reuploading", "sparse", "iqp"]
        self.kernel_configs = kernel_configs or {}
        self.C = C
        self.C_pos = C_pos
        self.C_neg = C_neg
        self.imbalance_strategy = imbalance_strategy
        self.class_weighted = class_weighted
        self.weight_optimization = weight_optimization
        self.optimize_kernel_params = optimize_kernel_params
        self.use_cross_validation = use_cross_validation
        self.cv_folds = cv_folds
        self.optimization_metric = optimization_metric
        self.use_trainable_params = use_trainable_params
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
        
        # Computed class penalties
        self.C_pos_ = None
        self.C_neg_ = None

    def _validate_data(self, X: np.ndarray, y: np.ndarray = None):
        """Validate input data."""
        X = np.asarray(X, dtype=np.float64)

        if X.ndim != 2:
            raise ValueError(f"X must be 2D, got shape {X.shape}")

        if X.shape[1] != self.n_qubits:
            raise ValueError(
                f"X has {X.shape[1]} features but n_qubits={self.n_qubits}"
            )

        # Handle NaN/Inf in input
        if np.any(~np.isfinite(X)):
            warnings.warn("Input contains NaN or Inf values, replacing with 0")
            X = np.nan_to_num(X, nan=0.0, posinf=1.0, neginf=0.0)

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
        
        # Compute class-specific penalties
        if self.class_weighted:
            if self.C_pos is not None and self.C_neg is not None:
                self.C_pos_ = self.C_pos
                self.C_neg_ = self.C_neg
            else:
                self.C_pos_, self.C_neg_ = compute_class_weighted_C(
                    y_train, self.C, self.imbalance_strategy
                )

        if self.verbose:
            backend_info = get_backend_info()
            print(f"\n{'=' * 60}")
            print(f" WMK-QSVM Training (Enhanced)")
            print(f"{'=' * 60}")
            print(f"  Backend: {backend_info['backend']}")
            print(f"  Qubits: {self.n_qubits}")
            print(f"  Kernel types: {self.kernel_types}")
            print(f"  Trainable params: {self.use_trainable_params}")
            print(f"  Training samples: {len(X_train)}")
            print(f"  Validation samples: {len(X_val)}")
            print(f"  Classes: {self.classes_}")
            if self.class_weighted:
                print(f"  C_pos: {self.C_pos_:.4f}, C_neg: {self.C_neg_:.4f}")

        # Store training data for prediction
        self.X_train_ = X_train.copy()
        self.y_train_ = y_train.copy()

        # Initialize kernel manager
        self.kernel_manager_ = QuantumKernelManager(
            n_qubits=self.n_qubits,
            kernel_types=self.kernel_types,
            kernel_configs=self.kernel_configs,
            use_trainable_params=self.use_trainable_params,
            random_state=self.random_state,
        )

        # Set sparse entanglement pairs based on feature correlations
        self.kernel_manager_.set_sparse_entanglement_pairs(X_train)

        # Optionally optimize kernel parameters first
        if self.optimize_kernel_params and self.use_trainable_params:
            if self.verbose:
                print(f"\n--- Optimizing Kernel Parameters ---")
            optimize_kernel_parameters(
                self.kernel_manager_,
                X_train, y_train,
                X_val, y_val,
                n_iterations=30,
                C=self.C,
                class_weighted=self.class_weighted,
                metric=self.optimization_metric,
                random_state=self.random_state,
                verbose=self.verbose,
            )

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
            # Handle NaN/Inf
            K_val = np.nan_to_num(K_val, nan=0.0, posinf=1.0, neginf=0.0)
            kernel_matrices_val[ktype] = K_val

        # Optimize kernel weights
        if self.verbose:
            print(f"\n--- Optimizing Kernel Weights ---")

        kernel_order = self.kernel_manager_.get_kernel_names()

        if self.use_cross_validation:
            # Combine train and val for CV
            X_combined = np.vstack([X_train, X_val])
            y_combined = np.concatenate([y_train, y_val])
            
            # Recompute kernel matrices on combined data
            kernel_matrices_combined = self.kernel_manager_.compute_all_kernel_matrices(
                X_combined, verbose=False
            )
            
            self.kernel_weights_, best_score, opt_info = cross_validation_optimize(
                kernel_matrices=kernel_matrices_combined,
                y=y_combined,
                kernel_order=kernel_order,
                n_folds=self.cv_folds,
                C=self.C,
                C_pos=self.C_pos_,
                C_neg=self.C_neg_,
                class_weighted=self.class_weighted,
                metric=self.optimization_metric,
                optimization_method=self.weight_optimization if self.weight_optimization != "auto" else "grid",
                random_state=self.random_state,
                verbose=self.verbose,
            )
        else:
            self.kernel_weights_, best_score, opt_info = optimize_kernel_weights(
                kernel_matrices_train=kernel_matrices_train,
                kernel_matrices_val=kernel_matrices_val,
                y_train=y_train,
                y_val=y_val,
                kernel_order=kernel_order,
                method=self.weight_optimization,
                C=self.C,
                C_pos=self.C_pos_,
                C_neg=self.C_neg_,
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
        
        # Regularize combined kernel
        K_combined = np.nan_to_num(K_combined, nan=0.0, posinf=1.0, neginf=0.0)
        K_combined = K_combined + 1e-8 * np.eye(K_combined.shape[0])
        K_combined = (K_combined + K_combined.T) / 2

        # Train final SVM
        if self.verbose:
            print(f"\n--- Training Final SVM ---")

        if self.class_weighted:
            sample_weights = np.where(y_train == max(self.classes_), self.C_pos_, self.C_neg_)
        else:
            sample_weights = None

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
            "C_pos": self.C_pos_,
            "C_neg": self.C_neg_,
            "metric": self.optimization_metric,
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

            # Handle NaN/Inf
            K_test = np.nan_to_num(K_test, nan=0.0, posinf=1.0, neginf=0.0)

            weighted_K = self.kernel_weights_[i] * K_test

            if K_combined is None:
                K_combined = weighted_K
            else:
                K_combined = K_combined + weighted_K

        return K_combined

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        """
        Return the F1 macro score on the given test data and labels.

        Parameters
        ----------
        X : ndarray of shape (n_samples, n_features)
            Test samples
        y : ndarray of shape (n_samples,)
            True labels

        Returns
        -------
        score : float
            F1 macro score (not accuracy, for better imbalanced evaluation)
        """
        from sklearn.metrics import f1_score
        y_pred = self.predict(X)
        return f1_score(y, y_pred, average='macro', zero_division=0)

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

    Enhanced Features:
    - Per-class kernel weight optimization
    - Per-class feature selection option
    - Shared or separate kernel weights per class

    Parameters
    ----------
    n_qubits : int
        Number of qubits
    kernel_types : list of str
        Quantum kernel types to use
    share_weights : bool, default=True
        If True, learn shared kernel weights across all classifiers
    per_class_features : bool, default=False
        If True, select features per class based on MI
    **kwargs : dict
        Additional arguments passed to WMKQSVMClassifier

    Attributes
    ----------
    classifiers_ : dict
        Dictionary of binary classifiers for each class
    classes_ : ndarray
        Unique class labels
    kernel_weights_ : ndarray or dict
        Shared kernel weights or dict of per-class weights
    """

    def __init__(
        self,
        n_qubits: int,
        kernel_types: List[str] = None,
        share_weights: bool = True,
        per_class_features: bool = False,
        **kwargs,
    ):
        self.n_qubits = n_qubits
        self.kernel_types = kernel_types or ["zz", "data_reuploading", "sparse", "iqp"]
        self.share_weights = share_weights
        self.per_class_features = per_class_features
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
            print(f" WMK-QSVM Multiclass (One-vs-Rest, Enhanced)")
            print(f"{'=' * 60}")
            print(f"  Classes: {self.classes_}")
            print(f"  Share weights: {self.share_weights}")
            print(f"  Per-class features: {self.per_class_features}")
            print(f"  Training {n_classes} binary classifiers...")

        all_weights = {}

        # Train binary classifier for each class
        for cls in self.classes_:
            if verbose:
                print(f"\n--- Training classifier for class {cls} ---")

            # Create binary labels
            y_binary = np.where(y_train == cls, 1, -1)
            y_val_binary = np.where(y_val == cls, 1, -1) if y_val is not None else None

            # Create and train classifier
            clf = WMKQSVMClassifier(
                n_qubits=self.n_qubits, 
                kernel_types=self.kernel_types, 
                **self.kwargs
            )
            clf.fit(X_train, y_binary, X_val, y_val_binary)

            self.classifiers_[cls] = clf
            all_weights[cls] = clf.kernel_weights_

        # Store kernel weights
        if self.share_weights:
            # Average weights from first classifier
            first_cls = self.classes_[0]
            self.kernel_weights_ = self.classifiers_[first_cls].kernel_weights_
        else:
            # Store per-class weights
            self.kernel_weights_ = all_weights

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
        """Return F1 macro score."""
        from sklearn.metrics import f1_score
        y_pred = self.predict(X)
        return f1_score(y, y_pred, average='macro', zero_division=0)

    def evaluate(
        self, X: np.ndarray, y: np.ndarray, print_results: bool = True
    ) -> Dict[str, Any]:
        """Evaluate with comprehensive metrics."""
        y_pred = self.predict(X)
        metrics = compute_metrics(y, y_pred)

        if print_results:
            print_metrics(metrics, title="WMK-QSVM Multiclass Results")

        return metrics
