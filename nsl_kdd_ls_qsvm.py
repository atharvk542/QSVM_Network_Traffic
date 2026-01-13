"""
NSL-KDD LS-QSVM Main Script

Complete implementation of Least-Squares Quantum SVM for NSL-KDD binary classification
with:
- RFE Feature Selection
- NSGA-II Architecture Search
- Curriculum Learning
- Comprehensive evaluation and ablation studies

Target Performance: 93-96% accuracy on NSL-KDD binary classification
"""

import numpy as np
import pandas as pd
import time
import os
import json
import matplotlib.pyplot as plt
from scipy.linalg import solve, LinAlgError, cho_factor, cho_solve
import warnings

warnings.filterwarnings("ignore")

# Scikit-learn imports
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay,
    roc_curve,
    auc,
)
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.svm import SVC
from sklearn.decomposition import PCA

# Quantum computing imports
import pennylane as qml

# Local imports
from nsl_kdd_data import (
    prepare_nsl_kdd_data,
    prepare_curriculum_data,
    ATTACK_CATEGORIES,
)
from nsl_kdd_rfe import RFEFeatureSelector, quick_rfe_selection
from nsl_kdd_nsga import (
    NSGAII,
    CircuitChromosome,
    EntanglementPattern,
    GateType,
    create_fitness_evaluator,
)
from nsl_kdd_curriculum import CurriculumLearner

# Optional Qulacs backend
try:
    from nsl_kdd_qulacs import QulacsKernel

    _HAS_QULACS = True
except Exception:
    QulacsKernel = None
    _HAS_QULACS = False


# Set random seed
np.random.seed(42)


# ==========================================
# 1. Enhanced Quantum Kernel with Architecture Support
# ==========================================
class QuantumKernelNSLKDD:
    """
    Quantum Kernel Computer with configurable architecture.

    Supports different:
    - Entanglement patterns (linear, circular, all-to-all)
    - Gate types per layer (RY, RZ, RX, combinations)
    - Number of layers
    """

    def __init__(
        self,
        n_qubits: int,
        n_layers: int = 2,
        entanglement: str = "linear",
        gate_types: list = None,
        device_name: str = "default.qubit",
        shots: int = None,
    ):
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        self.entanglement = entanglement
        self.gate_types = gate_types or ["RY-RZ"] * n_layers
        self.device_name = device_name
        self.shots = shots

        self._device = None
        self._qnode = None

    @property
    def device(self):
        if self._device is None:
            try:
                self._device = qml.device(
                    self.device_name, wires=self.n_qubits, shots=self.shots
                )
            except Exception as e:
                print(f"Falling back to default.qubit: {e}")
                self._device = qml.device("default.qubit", wires=self.n_qubits)
        return self._device

    def _apply_rotation_gates(self, x, layer_idx):
        """Apply rotation gates based on gate type for this layer."""
        gate_type = (
            self.gate_types[layer_idx] if layer_idx < len(self.gate_types) else "RY-RZ"
        )

        for j in range(self.n_qubits):
            if "RX" in gate_type:
                qml.RX(x[j], wires=j)
            if "RY" in gate_type:
                qml.RY(x[j], wires=j)
            if "RZ" in gate_type:
                qml.RZ(x[j], wires=j)

    def _apply_entanglement(self, x):
        """Apply entangling gates based on pattern."""
        if self.entanglement == "linear":
            for j in range(self.n_qubits - 1):
                qml.CNOT(wires=[j, j + 1])
                # ZZ interaction
                qml.RZ((np.pi - x[j]) * (np.pi - x[j + 1]), wires=j + 1)
                qml.CNOT(wires=[j, j + 1])

        elif self.entanglement == "circular":
            for j in range(self.n_qubits):
                next_j = (j + 1) % self.n_qubits
                qml.CNOT(wires=[j, next_j])
                qml.RZ((np.pi - x[j]) * (np.pi - x[next_j]), wires=next_j)
                qml.CNOT(wires=[j, next_j])

        elif self.entanglement == "all":
            for j in range(self.n_qubits):
                for k in range(j + 1, self.n_qubits):
                    qml.CNOT(wires=[j, k])
                    qml.RZ((np.pi - x[j]) * (np.pi - x[k]), wires=k)
                    qml.CNOT(wires=[j, k])

    def _build_feature_map(self, x):
        """Build quantum feature map circuit."""
        for layer in range(self.n_layers):
            # Hadamard layer
            for j in range(self.n_qubits):
                qml.Hadamard(wires=j)

            # Rotation gates
            self._apply_rotation_gates(x, layer)

            # Entanglement
            self._apply_entanglement(x)

    def _fidelity_circuit(self, x1, x2):
        """Compute fidelity: |<0|U†(x1)U(x2)|0>|²"""
        self._build_feature_map(x2)
        qml.adjoint(self._build_feature_map)(x1)
        return qml.probs(wires=range(self.n_qubits))

    def kernel_entry(self, x1, x2):
        """Compute single kernel entry K(x1, x2)."""
        if self._qnode is None:
            self._qnode = qml.QNode(self._fidelity_circuit, self.device)

        probs = self._qnode(x1, x2)
        return np.real(np.clip(probs[0], 0.0, 1.0))

    def build_kernel_matrix(self, X, symmetric=True):
        """Build quantum kernel (Gram) matrix."""
        m = X.shape[0]
        K = np.zeros((m, m))

        print(f"Computing {m}x{m} kernel matrix...")
        start_time = time.time()

        total = m * (m + 1) // 2 if symmetric else m * m
        computed = 0

        for i in range(m):
            if i % 20 == 0:
                elapsed = time.time() - start_time
                rate = computed / max(elapsed, 1e-6)
                remaining = (total - computed) / max(rate, 1e-6)
                print(f"  Row {i}/{m} | ~{remaining:.0f}s remaining", end="\r")

            for j in range(i, m) if symmetric else range(m):
                k_ij = self.kernel_entry(X[i], X[j])
                K[i, j] = k_ij
                if symmetric and i != j:
                    K[j, i] = k_ij
                computed += 1

        print(f"  Kernel done in {time.time() - start_time:.1f}s                    ")
        return K

    def build_test_kernel_matrix(self, X_sv, X_test):
        """Build kernel matrix between support vectors and test samples."""
        n_sv, n_test = X_sv.shape[0], X_test.shape[0]
        K = np.zeros((n_sv, n_test))

        print(f"Computing {n_sv}x{n_test} test kernel...")
        start_time = time.time()

        for i in range(n_sv):
            if i % 10 == 0:
                print(f"  SV {i}/{n_sv}", end="\r")
            for j in range(n_test):
                K[i, j] = self.kernel_entry(X_sv[i], X_test[j])

        print(f"  Test kernel done in {time.time() - start_time:.1f}s          ")
        return K


# ==========================================
# 2. Sparse LS-QSVM Solver
# ==========================================
class SparseLSQSVM:
    """
    Least Squares Quantum SVM with Sparsity Injection.

    Features:
    - Analytical solution via linear system
    - Pruning for sparsification
    - Re-estimation of bias after pruning
    - Warm start capability for curriculum learning
    """

    def __init__(self, gamma=1.0, jitter=1e-8, prune_eps=1e-3):
        self.gamma = gamma
        self.jitter = jitter
        self.prune_eps = prune_eps

        # Model parameters
        self.alpha = None
        self.b = 0.0
        self.support_mask = None
        self.n_support = 0
        self.y_sv = None

    def warm_start(self, params):
        """Initialize from previous stage parameters."""
        if "gamma" in params:
            self.gamma = params["gamma"]
        # Note: alpha/b will be recomputed during fit

    def fit(self, K, y, verbose=True):
        """
        Fit LS-QSVM by solving the linear system.

        Linear system:
        [0      y^T    ] [b    ]   [0]
        [y   K+I/gamma] [alpha] = [1]
        """
        n = len(y)

        if verbose:
            print(f"  Fitting LS-QSVM (n={n}, gamma={self.gamma:.4f})...")

        # Regularized kernel
        K_reg = K + (1.0 / self.gamma + self.jitter) * np.eye(n)

        # Build block matrix
        A = np.zeros((n + 1, n + 1))
        A[0, 1:] = y
        A[1:, 0] = y
        A[1:, 1:] = K_reg

        # RHS
        rhs = np.zeros(n + 1)
        rhs[1:] = 1.0

        # Solve
        try:
            # Try Cholesky first (faster for positive definite)
            try:
                # Make positive definite
                A_pd = A.copy()
                A_pd[0, 0] = 1e-10  # Small regularization
                L, lower = cho_factor(A_pd)
                solution = cho_solve((L, lower), rhs)
            except LinAlgError:
                # Fall back to general solver
                solution = solve(A, rhs)

            self.b = solution[0]
            alpha_full = solution[1:]

            # Pruning: remove small alphas
            self.support_mask = np.abs(alpha_full) > self.prune_eps

            if self.support_mask.sum() < 2:
                # Keep at least some support vectors
                top_k = min(10, n)
                top_idx = np.argsort(np.abs(alpha_full))[-top_k:]
                self.support_mask = np.zeros(n, dtype=bool)
                self.support_mask[top_idx] = True

            self.alpha = alpha_full[self.support_mask]
            self.y_sv = y[self.support_mask]
            self.n_support = self.support_mask.sum()

            # Re-estimate bias
            K_sv = K[np.ix_(self.support_mask, self.support_mask)]
            alpha_weighted = self.alpha * self.y_sv
            predictions = K_sv @ alpha_weighted
            self.b = np.mean(self.y_sv - predictions)

            if verbose:
                print(
                    f"  Support vectors: {self.n_support}/{n} "
                    f"({100 * self.n_support / n:.1f}%)"
                )

        except LinAlgError as e:
            print(f"  Linear solve failed: {e}")
            self.alpha = np.zeros(n)
            self.b = 0
            self.support_mask = np.ones(n, dtype=bool)
            self.n_support = n
            self.y_sv = y

        return self

    def decision_function(self, K_test):
        """
        Compute decision function: f(x) = Σ α_i * y_i * K(x_i, x) + b

        K_test shape: (n_support_vectors, n_test_samples)
        """
        alpha_weighted = self.alpha * self.y_sv
        return K_test.T @ alpha_weighted + self.b

    def predict(self, K_test, threshold=0.0):
        """Predict labels with adjustable threshold."""
        decision = self.decision_function(K_test)
        return np.where(decision >= threshold, 1, -1)


# ==========================================
# 3. Evaluation Metrics
# ==========================================
def compute_metrics(y_true, y_pred, verbose=True):
    """Compute comprehensive metrics."""
    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, pos_label=1),
        "recall": recall_score(y_true, y_pred, pos_label=1),
        "f1": f1_score(y_true, y_pred, pos_label=1),
        "fpr": np.sum((y_pred == 1) & (y_true == -1)) / np.sum(y_true == -1),
        "fnr": np.sum((y_pred == -1) & (y_true == 1)) / np.sum(y_true == 1),
    }

    if verbose:
        print(f"\n{'=' * 50}")
        print("  Evaluation Metrics")
        print(f"{'=' * 50}")
        print(f"  Accuracy:  {metrics['accuracy']:.4f}")
        print(f"  Precision: {metrics['precision']:.4f}")
        print(f"  Recall:    {metrics['recall']:.4f}")
        print(f"  F1-Score:  {metrics['f1']:.4f}")
        print(f"  FPR:       {metrics['fpr']:.4f}")
        print(f"  FNR:       {metrics['fnr']:.4f}")

    return metrics


# ==========================================
# 4. Main Training Pipeline
# ==========================================
class NSLKDD_LSQSVM_Pipeline:
    """
    Complete LS-QSVM pipeline for NSL-KDD.

    Components:
    1. Data loading and preprocessing
    2. RFE feature selection
    3. NSGA-II architecture search (optional)
    4. Curriculum learning (optional)
    5. Final model training
    6. Evaluation and ablation studies
    """

    def __init__(
        self,
        data_dir: str = "data/raw/kdd",
        max_train_samples: int = 2000,
        balance_ratio: float = 2.0,
        n_features_select: int = 15,
        use_nsga: bool = True,
        use_curriculum: bool = True,
        gamma: float = 5.0,
        n_layers: int = 2,
        verbose: bool = True,
        smoke_test: bool = False,
        final_train_samples: int = None,
        nsga_n_arch_samples: int = 500,
        stage_sample_caps: dict = None,
        kernel_backend: str = "auto",  # options: 'auto', 'qulacs', 'pennylane'
    ):
        """
        Initialize pipeline.

        Args:
            data_dir: Path to NSL-KDD data
            max_train_samples: Maximum training samples
            balance_ratio: Maximum class imbalance ratio
            n_features_select: Target number of features after RFE
            use_nsga: Use NSGA-II for architecture search
            use_curriculum: Use curriculum learning
            gamma: LS-SVM regularization parameter
            n_layers: Default quantum circuit layers
            verbose: Print progress
            smoke_test: If True, run fast/smoke-mode (smaller samples and surrogate evaluations)
        """
        self.data_dir = data_dir
        self.max_train_samples = max_train_samples
        self.balance_ratio = balance_ratio
        self.n_features_select = n_features_select
        self.use_nsga = use_nsga
        self.use_curriculum = use_curriculum
        self.gamma = gamma
        self.n_layers = n_layers
        self.verbose = verbose
        self.smoke_test = smoke_test
        self.final_train_samples = final_train_samples
        self.nsga_n_arch_samples = nsga_n_arch_samples
        # Optional per-curriculum-stage sample caps (dict: stage_name -> cap)
        self.stage_sample_caps = stage_sample_caps or {
            "Stage 1: Normal vs DoS": 50,
            "Stage 2: + Probe": 80,
            "Stage 3: + R2L": 100,
            "Stage 4: Full (+ U2R)": 120,
        }
        self.kernel_backend = kernel_backend
        # Max qubits allowed
        self.max_qubits = max_qubits if "max_qubits" in locals() else 13
        # Resolve kernel class
        if self.kernel_backend == "auto":
            if _HAS_QULACS:
                self.kernel_backend = "qulacs"
            else:
                self.kernel_backend = "pennylane"
        if self.kernel_backend == "qulacs" and not _HAS_QULACS:
            print("Warning: Qulacs not available, falling back to PennyLane")
            self.kernel_backend = "pennylane"

        # Pipeline state
        self.data_ = None
        self.feature_selector_ = None
        self.best_architecture_ = None
        self.final_model_ = None
        self.final_kernel_ = None
        self.results_ = {}

    def load_data(self):
        """Load and preprocess NSL-KDD data."""
        if self.verbose:
            print("\n" + "=" * 60)
            print("  Step 1: Loading NSL-KDD Data")
            print("=" * 60)

        self.data_ = prepare_nsl_kdd_data(
            data_dir=self.data_dir,
            max_train_samples=self.max_train_samples,
            balance_method="undersample",
            balance_ratio=self.balance_ratio,
            scale_to_pi=True,
            remove_correlation=True,
            verbose=self.verbose,
        )

        return self

    def select_features(self):
        """Run RFE feature selection."""
        if self.verbose:
            print("\n" + "=" * 60)
            print("  Step 2: RFE Feature Selection")
            print("=" * 60)

        # Use unscaled data for RFE
        data_for_rfe = prepare_nsl_kdd_data(
            data_dir=self.data_dir,
            max_train_samples=self.max_train_samples,
            balance_method="undersample",
            balance_ratio=self.balance_ratio,
            scale_to_pi=False,  # RFE works better without π scaling
            remove_correlation=True,
            verbose=False,
        )

        self.feature_selector_ = RFEFeatureSelector(
            min_features=self.n_features_select,
            max_features=self.n_features_select + 5,
            cv_folds=3,
        )

        self.feature_selector_.fit(
            data_for_rfe["X_train"],
            data_for_rfe["y_train"],
            data_for_rfe["feature_names"],
            verbose=self.verbose,
        )

        # Apply to scaled data
        self.data_["X_train_selected"] = self.feature_selector_.transform(
            self.data_["X_train"]
        )
        self.data_["X_test_selected"] = self.feature_selector_.transform(
            self.data_["X_test"]
        )
        self.data_["selected_features"] = self.feature_selector_.selected_feature_names_

        if self.verbose:
            print(f"\nSelected {len(self.data_['selected_features'])} features:")
            print(f"  {self.data_['selected_features']}")

        return self

    def search_architecture(self, n_arch_samples: int = None):
        """Run NSGA-II architecture search.

        If `smoke_test` is enabled, use a fast surrogate evaluator (RBF kernel) and
        much smaller NSGA parameters to make a quick smoke test feasible.
        """
        # Use provided or configured value
        n_arch_samples = (
            n_arch_samples if n_arch_samples is not None else self.nsga_n_arch_samples
        )
        if not self.use_nsga:
            if self.verbose:
                print("\n[Skipping NSGA-II architecture search]")
            self.best_architecture_ = {
                "n_layers": self.n_layers,
                "entanglement": "linear",
                "gate_types": ["RY-RZ"] * self.n_layers,
            }
            return self

        if self.verbose:
            print("\n" + "=" * 60)
            print("  Step 3: NSGA-II Architecture Search")
            print("=" * 60)

        # Subsample for architecture search
        X_arch = self.data_["X_train_selected"]
        y_arch = self.data_["y_train"]

        if len(X_arch) > n_arch_samples:
            indices = np.random.choice(len(X_arch), n_arch_samples, replace=False)
            X_arch = X_arch[indices]
            y_arch = y_arch[indices]

        n_qubits = X_arch.shape[1]

        # If smoke_test: use much smaller settings for a quick run
        if self.smoke_test:
            if self.verbose:
                print("  Running in smoke_test mode: using surrogate evaluator.")
            # Choose NSGA intensity based on available architecture sample budget
            if n_arch_samples and n_arch_samples >= 300:
                population_size = 10
                n_generations = 4
                layer_bounds = (1, 3)
            else:
                population_size = 6
                n_generations = 2
                layer_bounds = (1, 2)
            # Cap sample usage for smoke mode
            n_arch_samples = min(n_arch_samples or self.nsga_n_arch_samples, 400)
        else:
            # When running full NSGA (no surrogate), use smaller config if sample budget is tiny
            if n_arch_samples and n_arch_samples < 250:
                population_size = 6
                n_generations = 3
                layer_bounds = (1, 2)
            else:
                population_size = 10
                n_generations = 5
                layer_bounds = (1, 3)

        # Create fitness evaluator
        kernel_cls = (
            QulacsKernel if self.kernel_backend == "qulacs" else QuantumKernelNSLKDD
        )

        if self.smoke_test:
            # Fast surrogate: use RBF kernel as a cheap proxy instead of quantum kernel
            def evaluate_architecture(chromosome, X, y):
                # Very small subsample
                m = min(len(X), 100)
                if m < 10:
                    return 0.5
                idx = np.random.choice(len(X), m, replace=False)
                X_sub, y_sub = X[idx], y[idx]

                # Simple train/validation split
                split = int(0.6 * m)
                if split < 2 or split >= m:
                    return 0.5
                X_tr, y_tr = X_sub[:split], y_sub[:split]
                X_val, y_val = X_sub[split:], y_sub[split:]

                try:
                    # Surrogate kernel (fast)
                    K_train = rbf_kernel(X_tr)
                    model = SparseLSQSVM(gamma=self.gamma, prune_eps=1e-3)
                    model.fit(K_train, y_tr, verbose=False)

                    # Evaluate using RBF between support vectors and validation
                    X_sv = X_tr[model.support_mask]
                    if len(X_sv) == 0 or len(X_val) == 0:
                        return 0.5
                    K_val = rbf_kernel(X_sv, X_val)
                    y_pred = model.predict(K_val)
                    return accuracy_score(y_val, y_pred)

                except Exception:
                    return 0.5
        else:
            from sklearn.model_selection import StratifiedKFold

            def evaluate_architecture(chromosome, X, y):
                # Subsample for speed
                if len(X) > 300:
                    idx = np.random.choice(len(X), 300, replace=False)
                    X_sub, y_sub = X[idx], y[idx]
                else:
                    X_sub, y_sub = X, y

                # Quick 2-fold CV
                skf = StratifiedKFold(n_splits=2, shuffle=True, random_state=42)
                accs = []

                for train_idx, val_idx in skf.split(X_sub, y_sub):
                    X_tr, X_val = X_sub[train_idx], X_sub[val_idx]
                    y_tr, y_val = y_sub[train_idx], y_sub[val_idx]

                    try:
                        # Build kernel with chromosome architecture using selected backend
                        kernel = kernel_cls(
                            n_qubits=X_tr.shape[1],
                            n_layers=chromosome.num_layers,
                        )

                        # Train
                        K_train = kernel.build_kernel_matrix(X_tr)
                        model = SparseLSQSVM(gamma=self.gamma, prune_eps=1e-3)
                        model.fit(K_train, y_tr, verbose=False)

                        # Evaluate
                        K_val = kernel.build_test_kernel_matrix(
                            X_tr[model.support_mask], X_val
                        )
                        y_pred = model.predict(K_val)
                        accs.append(accuracy_score(y_val, y_pred))

                    except Exception as e:
                        if self.verbose:
                            print(f"    Architecture eval failed: {e}")
                        accs.append(0.5)

                return np.mean(accs) if accs else 0.5

        # Run NSGA-II
        nsga = NSGAII(
            population_size=population_size,
            n_generations=n_generations,
            layer_bounds=layer_bounds,
            fitness_evaluator=evaluate_architecture,
            n_qubits=n_qubits,
            verbose=self.verbose,
        )

        pareto_front = nsga.run(X_arch, y_arch)

        # Select best balanced architecture
        best = nsga.get_best_balanced() or nsga.get_best_accuracy()

        if best:
            self.best_architecture_ = {
                "n_layers": best.num_layers,
                "entanglement": best.entanglement.value,
                "gate_types": [g.value for g in best.gate_types],
                "fitness_accuracy": best.fitness_accuracy,
                "fitness_complexity": best.fitness_complexity,
            }

            if self.verbose:
                print(f"\nBest architecture:")
                print(f"  Layers: {self.best_architecture_['n_layers']}")
                print(f"  Entanglement: {self.best_architecture_['entanglement']}")
                print(f"  Gate types: {self.best_architecture_['gate_types']}")
                print(f"  Estimated accuracy: {best.fitness_accuracy:.4f}")
        else:
            self.best_architecture_ = {
                "n_layers": self.n_layers,
                "entanglement": "linear",
                "gate_types": ["RY-RZ"] * self.n_layers,
            }

        self.results_["nsga"] = self.best_architecture_

        return self

    def train_with_curriculum(self):
        """Train using curriculum learning."""
        if not self.use_curriculum:
            if self.verbose:
                print("\n[Skipping curriculum learning - direct training]")
            return self._train_direct()

        if self.verbose:
            print("\n" + "=" * 60)
            print("  Step 4: Curriculum Learning")
            print("=" * 60)

        # Need original labels for curriculum
        train_df = self.data_.get("train_df")

        if train_df is None:
            if self.verbose:
                print(
                    "  Warning: Original labels not available. Using direct training."
                )
            return self._train_direct()

        # Get feature columns (need to match selected features)
        feature_cols = [
            c
            for c in train_df.columns
            if c not in ["label", "difficulty", "attack_category", "binary_label"]
        ]

        # Prepare curriculum data
        from nsl_kdd_curriculum import CurriculumLearner

        # Model and kernel factories
        def model_factory():
            return SparseLSQSVM(gamma=self.gamma, prune_eps=1e-3)

        arch = self.best_architecture_

        kernel_cls = (
            QulacsKernel if self.kernel_backend == "qulacs" else QuantumKernelNSLKDD
        )

        def kernel_factory(n_qubits, **kwargs):
            # Use chosen kernel backend; QulacsKernel requires n_qubits and n_layers
            if kernel_cls is QulacsKernel:
                return kernel_cls(n_qubits=n_qubits, n_layers=arch["n_layers"])
            else:
                return kernel_cls(
                    n_qubits=n_qubits,
                    n_layers=arch["n_layers"],
                    entanglement=arch["entanglement"],
                    gate_types=arch["gate_types"],
                )

        learner = CurriculumLearner(
            model_factory=model_factory,
            kernel_factory=kernel_factory,
            val_split=0.2,
            verbose=self.verbose,
        )

        # Get labels array
        labels = train_df["label"].values

        # Run curriculum (use selected features)
        results = learner.train(
            X=self.data_["X_train_selected"],
            y=self.data_["y_train"],
            labels=labels[: len(self.data_["y_train"])],  # Match resampled data
            stage_caps=self.stage_sample_caps,
        )

        self.final_model_ = learner.get_final_model()
        self.final_kernel_ = learner.get_final_kernel()
        self.results_["curriculum"] = results

        # Save final training data used by curriculum learner (if available)
        last_stage = learner.stages_[-1] if learner.stages_ else None
        if last_stage and hasattr(last_stage, "X_train_used"):
            self._final_X_train = last_stage.X_train_used
            self._final_y_train = last_stage.y_train_used
        else:
            # Fallback to full selected training set
            self._final_X_train = self.data_["X_train_selected"]
            self._final_y_train = self.data_["y_train"]

        return self

    def _train_direct(self):
        """Direct training without curriculum."""
        if self.verbose:
            print("\n" + "=" * 60)
            print("  Step 4: Direct Training")
            print("=" * 60)

        X_train = self.data_["X_train_selected"]
        y_train = self.data_["y_train"]

        # Optionally subsample for final training to control runtime
        if self.final_train_samples and len(X_train) > self.final_train_samples:
            if self.verbose:
                print(
                    f"  Subsampling final training set to {self.final_train_samples} samples to limit runtime"
                )
            idx = np.random.choice(
                len(X_train), self.final_train_samples, replace=False
            )
            X_train = X_train[idx]
            y_train = y_train[idx]

        arch = self.best_architecture_
        n_qubits = X_train.shape[1]

        # Create kernel and compute training kernel
        if self.smoke_test:
            # Use fast surrogate RBF kernel for final training in smoke_test mode
            if self.verbose:
                print(
                    "  Using RBF surrogate kernel for final training (smoke_test mode)"
                )
            K_train = rbf_kernel(X_train)
            self.final_kernel_ = None
        else:
            self.final_kernel_ = QuantumKernelNSLKDD(
                n_qubits=n_qubits,
                n_layers=arch["n_layers"],
                entanglement=arch["entanglement"],
                gate_types=arch["gate_types"],
            )
            # Compute kernel
            K_train = self.final_kernel_.build_kernel_matrix(X_train)

        # Train model
        self.final_model_ = SparseLSQSVM(gamma=self.gamma, prune_eps=1e-3)
        self.final_model_.fit(K_train, y_train, verbose=self.verbose)

        # Save final training data used for evaluation
        self._final_X_train = X_train
        self._final_y_train = y_train

        return self

    def evaluate(self):
        """Evaluate on test set."""
        if self.verbose:
            print("\n" + "=" * 60)
            print("  Step 5: Evaluation")
            print("=" * 60)

        X_test = self.data_["X_test_selected"]
        y_test = self.data_["y_test"]
        # Use the actual training set used during final training (may be subsampled)
        X_train = getattr(self, "_final_X_train", self.data_["X_train_selected"])
        y_train = getattr(self, "_final_y_train", self.data_["y_train"])

        # Compute test kernel
        X_sv = X_train[self.final_model_.support_mask]
        if self.smoke_test:
            # Surrogate kernel between support vectors and test set
            if self.verbose:
                print("  Using RBF surrogate kernel for testing (smoke_test mode)")
            K_test = rbf_kernel(X_sv, X_test)
        else:
            K_test = self.final_kernel_.build_test_kernel_matrix(X_sv, X_test)

        # Find optimal threshold
        if self.verbose:
            print("\nFinding optimal decision threshold...")

        # Build K between support vectors and training set to compute train scores
        if self.smoke_test:
            K_train_sv = rbf_kernel(X_sv, X_train)
        else:
            K_train_sv = self.final_kernel_.build_test_kernel_matrix(X_sv, X_train)

        train_scores = self.final_model_.decision_function(K_train_sv)

        best_thresh, best_f1 = 0.0, 0.0
        for thresh in np.linspace(-0.5, 0.5, 21):
            train_pred = np.where(train_scores >= thresh, 1, -1)
            # Use the training labels corresponding to the actual training set used (all training samples)
            y_train_used = y_train
            f1 = f1_score(y_train_used, train_pred, average="weighted")
            if f1 > best_f1:
                best_f1, best_thresh = f1, thresh

        if self.verbose:
            print(f"  Optimal threshold: {best_thresh:.3f}")

        # Predict
        y_pred = self.final_model_.predict(K_test, threshold=best_thresh)

        # Compute metrics
        metrics = compute_metrics(y_test, y_pred, verbose=self.verbose)

        self.results_["test_metrics"] = metrics
        self.results_["threshold"] = best_thresh
        self.results_["predictions"] = y_pred

        # Classification report
        if self.verbose:
            print("\nClassification Report:")
            print(
                classification_report(y_test, y_pred, target_names=["Normal", "Attack"])
            )

        return self

    def run_classical_baseline(self):
        """Run classical SVM baseline."""
        if self.verbose:
            print("\n" + "=" * 60)
            print("  Classical SVM Baseline")
            print("=" * 60)

        X_train = self.data_["X_train_selected"]
        y_train = self.data_["y_train"]
        X_test = self.data_["X_test_selected"]
        y_test = self.data_["y_test"]

        # Classical SVM
        svm = SVC(kernel="rbf", C=1.0, gamma="scale", class_weight="balanced")
        svm.fit(X_train, y_train)
        y_pred_svm = svm.predict(X_test)

        metrics_svm = compute_metrics(y_test, y_pred_svm, verbose=self.verbose)
        self.results_["classical_svm"] = metrics_svm

        return self

    def run_ablation_study(self):
        """Run ablation studies."""
        if self.verbose:
            print("\n" + "=" * 60)
            print("  Ablation Studies")
            print("=" * 60)

        ablation_results = {}

        # Store current results as full model
        ablation_results["full_model"] = self.results_.get("test_metrics", {})

        # Ablation 1: No feature selection (use all features)
        if self.verbose:
            print("\n--- Ablation 1: Without RFE ---")

        X_train_all = self.data_["X_train"]
        X_test_all = self.data_["X_test"]
        y_train = self.data_["y_train"]
        y_test = self.data_["y_test"]

        # Limit features for tractability
        n_qubits_ablation = min(10, X_train_all.shape[1])
        X_train_ab = X_train_all[:, :n_qubits_ablation]
        X_test_ab = X_test_all[:, :n_qubits_ablation]

        try:
            kernel_ab = QuantumKernelNSLKDD(
                n_qubits=n_qubits_ablation, n_layers=2, entanglement="linear"
            )
            K_train_ab = kernel_ab.build_kernel_matrix(X_train_ab)
            model_ab = SparseLSQSVM(gamma=self.gamma)
            model_ab.fit(K_train_ab, y_train, verbose=False)

            X_sv_ab = X_train_ab[model_ab.support_mask]
            K_test_ab = kernel_ab.build_test_kernel_matrix(X_sv_ab, X_test_ab)
            y_pred_ab = model_ab.predict(K_test_ab)

            ablation_results["no_rfe"] = compute_metrics(
                y_test, y_pred_ab, verbose=self.verbose
            )
        except Exception as e:
            if self.verbose:
                print(f"  Ablation 1 failed: {e}")
            ablation_results["no_rfe"] = {"accuracy": 0.0}

        self.results_["ablation"] = ablation_results

        return self

    def plot_results(self, save_dir: str = None):
        """Plot comprehensive results."""
        if save_dir:
            os.makedirs(save_dir, exist_ok=True)

        fig, axes = plt.subplots(2, 2, figsize=(14, 12))

        # 1. Confusion Matrix
        y_test = self.data_["y_test"]
        y_pred = self.results_.get("predictions")

        if y_pred is not None:
            cm = confusion_matrix(y_test, y_pred)
            disp = ConfusionMatrixDisplay(cm, display_labels=["Normal", "Attack"])
            disp.plot(ax=axes[0, 0], cmap=plt.cm.Blues)
            axes[0, 0].set_title("Confusion Matrix - Quantum LS-QSVM")

        # 2. Metrics Comparison
        metrics = self.results_.get("test_metrics", {})
        classical = self.results_.get("classical_svm", {})

        metric_names = ["accuracy", "precision", "recall", "f1"]
        x = np.arange(len(metric_names))
        width = 0.35

        quantum_vals = [metrics.get(m, 0) for m in metric_names]
        classical_vals = [classical.get(m, 0) for m in metric_names]

        axes[0, 1].bar(
            x - width / 2,
            quantum_vals,
            width,
            label="Quantum LS-QSVM",
            color="blue",
            alpha=0.7,
        )
        axes[0, 1].bar(
            x + width / 2,
            classical_vals,
            width,
            label="Classical SVM",
            color="orange",
            alpha=0.7,
        )
        axes[0, 1].set_xlabel("Metric")
        axes[0, 1].set_ylabel("Score")
        axes[0, 1].set_title("Quantum vs Classical SVM")
        axes[0, 1].set_xticks(x)
        axes[0, 1].set_xticklabels([m.capitalize() for m in metric_names])
        axes[0, 1].legend()
        axes[0, 1].set_ylim([0, 1.1])
        axes[0, 1].grid(True, alpha=0.3)

        # 3. Feature Importance
        if (
            self.feature_selector_
            and self.feature_selector_.feature_ranking_ is not None
        ):
            importance_df = self.feature_selector_.get_feature_importance(
                self.data_["feature_names"]
            )
            top_features = importance_df[importance_df["selected"]].head(10)

            axes[1, 0].barh(
                range(len(top_features)),
                1 / top_features["ranking"].values,
                color="green",
                alpha=0.7,
            )
            axes[1, 0].set_yticks(range(len(top_features)))
            axes[1, 0].set_yticklabels(top_features["feature"].values)
            axes[1, 0].set_xlabel("Importance (1/rank)")
            axes[1, 0].set_title("Top Selected Features (RFE)")
            axes[1, 0].grid(True, alpha=0.3)

        # 4. Model Summary
        axes[1, 1].axis("off")
        summary_text = "Model Summary\n" + "=" * 40 + "\n\n"

        if self.best_architecture_:
            summary_text += f"Architecture:\n"
            summary_text += (
                f"  - Layers: {self.best_architecture_.get('n_layers', 'N/A')}\n"
            )
            summary_text += f"  - Entanglement: {self.best_architecture_.get('entanglement', 'N/A')}\n\n"

        summary_text += f"Data:\n"
        summary_text += f"  - Training samples: {len(self.data_['y_train'])}\n"
        summary_text += f"  - Test samples: {len(self.data_['y_test'])}\n"
        summary_text += (
            f"  - Selected features: {len(self.data_.get('selected_features', []))}\n\n"
        )

        if self.final_model_:
            summary_text += f"Model:\n"
            summary_text += f"  - Support vectors: {self.final_model_.n_support}\n"
            summary_text += f"  - Gamma: {self.gamma}\n\n"

        summary_text += f"Performance:\n"
        summary_text += f"  - Accuracy: {metrics.get('accuracy', 0):.4f}\n"
        summary_text += f"  - F1-Score: {metrics.get('f1', 0):.4f}\n"
        summary_text += f"  - Recall: {metrics.get('recall', 0):.4f}\n"

        axes[1, 1].text(
            0.1,
            0.9,
            summary_text,
            transform=axes[1, 1].transAxes,
            fontsize=11,
            verticalalignment="top",
            fontfamily="monospace",
            bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5),
        )

        plt.tight_layout()

        if save_dir:
            plt.savefig(
                os.path.join(save_dir, "nsl_kdd_results.png"),
                dpi=150,
                bbox_inches="tight",
            )
            print(f"Results saved to {save_dir}")

        plt.show()

    def save_results(self, filepath: str):
        """Save results to JSON."""

        # Convert numpy types for JSON serialization
        def convert_to_serializable(obj):
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, np.integer):
                return int(obj)
            elif isinstance(obj, np.floating):
                return float(obj)
            elif isinstance(obj, dict):
                return {k: convert_to_serializable(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [convert_to_serializable(v) for v in obj]
            return obj

        results_serializable = convert_to_serializable(self.results_)

        with open(filepath, "w") as f:
            json.dump(results_serializable, f, indent=2)

        print(f"Results saved to {filepath}")

    def run(self):
        """Run complete pipeline."""
        self.load_data()
        self.select_features()
        self.search_architecture()
        self.train_with_curriculum()
        self.evaluate()
        self.run_classical_baseline()

        return self


# ==========================================
# 5. Main Execution
# ==========================================
def main():
    """Main entry point."""
    print("=" * 60)
    print("  NSL-KDD LS-QSVM Binary Classification")
    print("=" * 60)
    print("\nThis implementation includes:")
    print("  1. RFE Feature Selection")
    print("  2. NSGA-II Architecture Search")
    print("  3. Curriculum Learning")
    print("  4. Comprehensive Evaluation")

    # Configuration
    CONFIG = {
        "data_dir": "data/raw/kdd",
        "max_train_samples": 1000,  # Adjust based on compute resources
        "balance_ratio": 2.0,
        "n_features_select": 10,  # Number of features to select
        "use_nsga": False,  # Set True for architecture search
        "use_curriculum": False,  # Set True for curriculum learning
        "gamma": 5.0,
        "n_layers": 2,
        "verbose": True,
        "smoke_test": True,
    }

    print(f"\nConfiguration:")
    for k, v in CONFIG.items():
        print(f"  {k}: {v}")

    # Run pipeline
    pipeline = NSLKDD_LSQSVM_Pipeline(**CONFIG)
    pipeline.run()

    # Run ablation if time permits
    # pipeline.run_ablation_study()

    # Plot and save results
    pipeline.plot_results(save_dir="results")
    pipeline.save_results("results/nsl_kdd_results.json")

    print("\n" + "=" * 60)
    print("  Pipeline Complete!")
    print("=" * 60)

    return pipeline


if __name__ == "__main__":
    pipeline = main()
