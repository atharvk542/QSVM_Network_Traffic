"""
Optimized Least-Squares Quantum SVM (LS-QSVM)
Target Application: Network Anomaly Detection (CIC-IDS-2017)

Based on specification for robust LS-QSVM with:
- Pruning/Sparsification for fast inference
- Grey Wolf Optimizer (GWO) for feature selection + hyperparameter tuning
- ZZFeatureMap-style quantum circuit
- Curriculum learning with balanced sampling
"""

import numpy as np
import pandas as pd
import glob
import os
import time
import matplotlib.pyplot as plt
from scipy.linalg import solve, LinAlgError, cho_factor, cho_solve

# Scikit-learn imports
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay,
    roc_curve,
    auc,
    f1_score,
)

# Quantum computing imports
import pennylane as qml

# Set random seed for reproducibility
np.random.seed(42)


# ==========================================
# 1. Quantum Kernel Engine (ZZFeatureMap style)
# ==========================================
class QuantumKernelComputer:
    """
    Computes quantum kernel matrix using PennyLane.
    Implements ZZFeatureMap-style circuit:
    - Hadamard layer (superposition)
    - RZ layer (data encoding)
    - CNOT layer (entanglement)
    - RZ layer on entangled qubits (correlations)
    """

    def __init__(
        self,
        n_qubits,
        n_layers=2,
        device_name="default.qubit",
        shots=None,
    ):
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        self.shots = shots
        self.device_name = device_name
        self._device = None
        self._qnode = None

    @property
    def device(self):
        if self._device is None:
            try:
                self._device = qml.device(
                    self.device_name, wires=self.n_qubits, shots=self.shots
                )
            except Exception as exc:
                print(f"Falling back to default.qubit due to device error: {exc}")
                self.device_name = "default.qubit"
                self._device = qml.device(
                    self.device_name, wires=self.n_qubits, shots=self.shots
                )
        return self._device

    def _build_zzfeaturemap(self, x):
        """
        ZZFeatureMap-style circuit:
        1. Hadamard layer (superposition)
        2. RZ layer (single-qubit data encoding)
        3. CNOT + RZ layer (two-qubit correlations)
        """
        for layer in range(self.n_layers):
            # Hadamard layer
            for j in range(self.n_qubits):
                qml.Hadamard(wires=j)

            # RZ encoding layer
            for j in range(self.n_qubits):
                qml.RZ(x[j], wires=j)

            # Entanglement + correlation layer (ZZ interactions)
            for j in range(self.n_qubits - 1):
                qml.CNOT(wires=[j, j + 1])
                # ZZ interaction: encode product of features
                qml.RZ((np.pi - x[j]) * (np.pi - x[j + 1]), wires=j + 1)
                qml.CNOT(wires=[j, j + 1])

    def _fidelity_circuit(self, x1, x2):
        """Fidelity circuit: U†(x1) U(x2) |0⟩ measurement."""
        self._build_zzfeaturemap(x2)
        qml.adjoint(self._build_zzfeaturemap)(x1)
        return qml.probs(wires=range(self.n_qubits))

    def kernel_entry(self, x1, x2):
        """Compute single kernel entry K(x1, x2) = |<0|U†(x1)U(x2)|0>|²."""
        if self._qnode is None:
            self._qnode = qml.QNode(self._fidelity_circuit, self.device)
        probs = self._qnode(x1, x2)
        return np.real(np.clip(probs[0], 0.0, 1.0))

    def build_kernel_matrix(self, X, symmetric=True):
        """Build quantum kernel (Gram) matrix for data X."""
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

        print(f"  Kernel computation done in {time.time() - start_time:.2f}s          ")
        return K

    def build_test_kernel_matrix(self, X_sv, X_test):
        """Build kernel matrix between support vectors and test set."""
        m_sv, m_test = X_sv.shape[0], X_test.shape[0]
        K_test = np.zeros((m_sv, m_test))
        print(f"Computing {m_sv}x{m_test} test kernel matrix...")
        start_time = time.time()

        for i in range(m_sv):
            if i % 20 == 0:
                print(f"  Row {i}/{m_sv}", end="\r")
            for j in range(m_test):
                K_test[i, j] = self.kernel_entry(X_sv[i], X_test[j])

        print(f"  Test kernel done in {time.time() - start_time:.2f}s          ")
        return K_test


# ==========================================
# 2. Sparse LS-QSVM Solver
# ==========================================
class SparseLSQSVM:
    """
    Least Squares Quantum SVM with Sparsity Injection.

    Fixes the "dense solution" problem of standard LS-SVM by:
    1. Solving the linear system analytically
    2. Pruning small alphas (sparsification)
    3. Re-estimating bias after pruning

    This dramatically speeds up inference by reducing
    the number of support vectors.
    """

    def __init__(self, gamma=1.0, jitter=1e-8, prune_eps=1e-3):
        self.gamma = gamma
        self.jitter = jitter
        self.prune_eps = prune_eps
        self.alpha = None
        self.b = None
        self.support_mask = None
        self.y_sv = None  # Labels of support vectors
        self.n_support = 0

    def fit(self, K, y, verbose=True):
        """
        Solve the LS-SVM linear system with sparsification.

        System:
        [ 0      y^T       ] [ b ]   [ 0 ]
        [ y   Ω + γ^(-1)I  ] [ α ] = [ 1 ]

        Where Ω_ij = y_i * y_j * K_ij
        """
        m = K.shape[0]
        y = np.asarray(y).reshape(-1, 1)
        y_flat = y.flatten()

        # Construct Omega matrix: Ω_ij = y_i * y_j * K_ij
        Omega = K * (y @ y.T)

        # Regularization: Ω + (1/γ)I + jitter*I
        regularizer = (1.0 / self.gamma + self.jitter) * np.eye(m)
        bottom_right = Omega + regularizer

        # Assemble augmented matrix A
        A = np.zeros((m + 1, m + 1))
        A[0, 0] = self.jitter  # Small value for numerical stability
        A[0, 1:] = y_flat
        A[1:, 0] = y_flat
        A[1:, 1:] = bottom_right

        # RHS: [0; 1_vector]
        rhs = np.zeros(m + 1)
        rhs[1:] = 1.0

        if verbose:
            print("Solving linear system...")

        try:
            # Try Cholesky first (faster for positive definite)
            try:
                c, low = cho_factor(A)
                solution = cho_solve((c, low), rhs)
            except LinAlgError:
                # Fall back to general solver
                solution = solve(A, rhs, assume_a="sym")

            alpha_full = solution[1:]

            # === SPARSIFICATION (Key Fix for LS-SVM) ===
            # Prune small alphas to create sparse solution
            self.support_mask = np.abs(alpha_full) >= self.prune_eps

            if not self.support_mask.any():
                if verbose:
                    print("  Warning: All alphas below threshold; keeping top 10%")
                threshold = np.percentile(np.abs(alpha_full), 90)
                self.support_mask = np.abs(alpha_full) >= threshold

            self.alpha = alpha_full[self.support_mask]
            self.y_sv = y_flat[self.support_mask]
            self.n_support = self.support_mask.sum()

            # === BIAS CORRECTION (Post-pruning) ===
            # Re-estimate bias using remaining support vectors
            alpha_weighted = self.alpha * self.y_sv
            K_sv = K[:, self.support_mask]
            f_train = K_sv @ alpha_weighted
            # Average error on all training points
            self.b = float(np.mean(y_flat - f_train))

            if verbose:
                sparsity = 100 * (1 - self.n_support / m)
                print(
                    f"  Sparsified: {self.n_support}/{m} support vectors ({sparsity:.1f}% pruned)"
                )
                print(f"  Bias b = {self.b:.4f}")

        except LinAlgError as e:
            print(f"  Linear algebra error: {e}")
            raise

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
# 3. Grey Wolf Optimizer (GWO)
# ==========================================
class GreyWolfOptimizer:
    """
    Grey Wolf Optimizer for feature selection and hyperparameter tuning.

    Each wolf encodes:
    - Feature mask (binary): which features to use
    - Gamma (continuous): regularization parameter
    - Circuit depth (integer): quantum circuit layers

    Fitness: w1 * (1 - accuracy) + w2 * n_features
    """

    def __init__(
        self,
        n_features,
        n_wolves=10,
        max_iter=15,
        gamma_bounds=(0.1, 50.0),
        depth_bounds=(1, 3),
        w_accuracy=0.85,
        w_features=0.15,
        min_features=3,
        max_features=10,
    ):
        self.n_features = n_features
        self.n_wolves = n_wolves
        self.max_iter = max_iter
        self.gamma_bounds = gamma_bounds
        self.depth_bounds = depth_bounds
        self.w_accuracy = w_accuracy
        self.w_features = w_features
        self.min_features = min_features
        self.max_features = max_features

    def _init_population(self):
        """Initialize wolf population."""
        wolves = []
        for _ in range(self.n_wolves):
            # Random feature mask
            n_selected = np.random.randint(self.min_features, self.max_features + 1)
            mask = np.zeros(self.n_features, dtype=bool)
            selected_idx = np.random.choice(self.n_features, n_selected, replace=False)
            mask[selected_idx] = True

            # Random gamma (log-scale)
            gamma = np.exp(
                np.random.uniform(
                    np.log(self.gamma_bounds[0]), np.log(self.gamma_bounds[1])
                )
            )

            # Random depth
            depth = np.random.randint(self.depth_bounds[0], self.depth_bounds[1] + 1)

            wolves.append(
                {"mask": mask, "gamma": gamma, "depth": depth, "fitness": np.inf}
            )

        return wolves

    def _compute_fitness(self, wolf, X, y, cv_folds=3):
        """
        Compute fitness using cross-validation on a proxy LS-QSVM.
        Fitness = w1 * (1 - accuracy) + w2 * (n_features / max_features)
        """
        mask = wolf["mask"]
        gamma = wolf["gamma"]
        depth = wolf["depth"]

        n_selected = mask.sum()
        if n_selected < self.min_features:
            return 10.0  # Penalty for too few features

        X_sel = X[:, mask]

        # Quick cross-validation
        skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)
        accuracies = []

        for train_idx, val_idx in skf.split(X_sel, y):
            X_tr, X_val = X_sel[train_idx], X_sel[val_idx]
            y_tr, y_val = y[train_idx], y[val_idx]

            # Build quantum kernel
            qkc = QuantumKernelComputer(n_qubits=n_selected, n_layers=depth)
            K_train = qkc.build_kernel_matrix(X_tr)

            # Train sparse LS-QSVM
            model = SparseLSQSVM(gamma=gamma, prune_eps=1e-3)
            model.fit(K_train, y_tr, verbose=False)

            # Evaluate on validation
            K_val = qkc.build_test_kernel_matrix(X_tr[model.support_mask], X_val)
            y_pred = model.predict(K_val)
            accuracies.append(accuracy_score(y_val, y_pred))

        avg_acc = np.mean(accuracies)
        feature_penalty = n_selected / self.max_features

        fitness = self.w_accuracy * (1 - avg_acc) + self.w_features * feature_penalty
        return fitness

    def _update_position(self, wolf, alpha, beta, delta, a):
        """Update wolf position based on alpha, beta, delta leaders."""
        # Update feature mask (binary)
        for i in range(self.n_features):
            r1, r2 = np.random.random(2)
            A1 = 2 * a * r1 - a
            C1 = 2 * r2

            # Distance to alpha
            D_alpha = abs(C1 * int(alpha["mask"][i]) - int(wolf["mask"][i]))
            X1 = int(alpha["mask"][i]) - A1 * D_alpha

            r1, r2 = np.random.random(2)
            A2 = 2 * a * r1 - a
            C2 = 2 * r2
            D_beta = abs(C2 * int(beta["mask"][i]) - int(wolf["mask"][i]))
            X2 = int(beta["mask"][i]) - A2 * D_beta

            r1, r2 = np.random.random(2)
            A3 = 2 * a * r1 - a
            C3 = 2 * r2
            D_delta = abs(C3 * int(delta["mask"][i]) - int(wolf["mask"][i]))
            X3 = int(delta["mask"][i]) - A3 * D_delta

            # Sigmoid for binary decision
            avg_pos = (X1 + X2 + X3) / 3
            prob = 1 / (1 + np.exp(-avg_pos))
            wolf["mask"][i] = np.random.random() < prob

        # Ensure minimum features selected
        if wolf["mask"].sum() < self.min_features:
            false_idx = np.where(~wolf["mask"])[0]
            to_flip = np.random.choice(
                false_idx, self.min_features - wolf["mask"].sum(), replace=False
            )
            wolf["mask"][to_flip] = True

        # Update gamma (continuous, log-scale)
        r1, r2 = np.random.random(2)
        A1 = 2 * a * r1 - a
        C1 = 2 * r2
        log_gamma = np.log(wolf["gamma"])
        D = abs(C1 * np.log(alpha["gamma"]) - log_gamma)
        X1 = np.log(alpha["gamma"]) - A1 * D

        r1, r2 = np.random.random(2)
        A2 = 2 * a * r1 - a
        C2 = 2 * r2
        D = abs(C2 * np.log(beta["gamma"]) - log_gamma)
        X2 = np.log(beta["gamma"]) - A2 * D

        r1, r2 = np.random.random(2)
        A3 = 2 * a * r1 - a
        C3 = 2 * r2
        D = abs(C3 * np.log(delta["gamma"]) - log_gamma)
        X3 = np.log(delta["gamma"]) - A3 * D

        new_log_gamma = (X1 + X2 + X3) / 3
        wolf["gamma"] = np.clip(
            np.exp(new_log_gamma), self.gamma_bounds[0], self.gamma_bounds[1]
        )

        # Update depth (integer)
        avg_depth = (alpha["depth"] + beta["depth"] + delta["depth"]) / 3
        wolf["depth"] = int(
            np.clip(
                round(avg_depth + np.random.randn() * 0.5),
                self.depth_bounds[0],
                self.depth_bounds[1],
            )
        )

    def optimize(self, X, y):
        """Run GWO optimization."""
        print("\n=== Grey Wolf Optimization ===")
        wolves = self._init_population()

        best_history = []

        for iteration in range(self.max_iter):
            a = 2 - iteration * (2 / self.max_iter)  # Linearly decreasing from 2 to 0

            # Evaluate fitness
            print(f"\nIteration {iteration + 1}/{self.max_iter}")
            for i, wolf in enumerate(wolves):
                wolf["fitness"] = self._compute_fitness(wolf, X, y)
                print(
                    f"  Wolf {i + 1}: fitness={wolf['fitness']:.4f}, features={wolf['mask'].sum()}, gamma={wolf['gamma']:.2f}, depth={wolf['depth']}"
                )

            # Sort by fitness (lower is better)
            wolves.sort(key=lambda w: w["fitness"])
            alpha, beta, delta = wolves[0], wolves[1], wolves[2]

            best_history.append(alpha["fitness"])
            print(
                f"  Best: fitness={alpha['fitness']:.4f}, features={alpha['mask'].sum()}"
            )

            # Update positions (skip leaders)
            for wolf in wolves[3:]:
                self._update_position(wolf, alpha, beta, delta, a)

        # Return best solution
        return {
            "mask": wolves[0]["mask"],
            "gamma": wolves[0]["gamma"],
            "depth": wolves[0]["depth"],
            "fitness": wolves[0]["fitness"],
            "history": best_history,
        }


# ==========================================
# 4. Data Pipeline
# ==========================================
def load_and_preprocess_cicids(path_pattern, max_samples=1000, balance_ratio=1.25):
    """
    Load CIC-IDS-2017 data with proper preprocessing:
    1. Clean inf/nan values
    2. Binary labeling (BENIGN vs Attack)
    3. Stratified sampling with class balancing
    4. Min-Max scaling to [0,1] then [0, π]
    """
    print("=== Data Loading ===")
    csv_files = glob.glob(path_pattern)
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found at {path_pattern}")

    print(f"Found {len(csv_files)} CSV files.")

    # Feature columns for CIC-IDS
    feature_columns = [
        "Flow Duration",
        "Total Fwd Packets",
        "Total Backward Packets",
        "Total Length of Fwd Packets",
        "Total Length of Bwd Packets",
        "Fwd Packet Length Max",
        "Fwd Packet Length Min",
        "Fwd Packet Length Mean",
        "Bwd Packet Length Max",
        "Bwd Packet Length Min",
        "Bwd Packet Length Mean",
        "Flow Bytes/s",
        "Flow Packets/s",
        "Flow IAT Mean",
        "Flow IAT Std",
        "Fwd IAT Total",
        "Fwd IAT Mean",
        "Bwd IAT Total",
        "Bwd IAT Mean",
        "Fwd PSH Flags",
        "Bwd PSH Flags",
        "Fwd URG Flags",
        "Bwd URG Flags",
        "Fwd Header Length",
        "Bwd Header Length",
        "Fwd Packets/s",
        "Bwd Packets/s",
        "Min Packet Length",
        "Max Packet Length",
        "Packet Length Mean",
        "Packet Length Std",
        "Packet Length Variance",
        "FIN Flag Count",
        "SYN Flag Count",
        "RST Flag Count",
        "PSH Flag Count",
        "ACK Flag Count",
        "URG Flag Count",
        "CWE Flag Count",
        "ECE Flag Count",
        "Down/Up Ratio",
        "Average Packet Size",
        "Avg Fwd Segment Size",
        "Avg Bwd Segment Size",
        "Subflow Fwd Packets",
        "Subflow Fwd Bytes",
        "Subflow Bwd Packets",
        "Subflow Bwd Bytes",
        "Init_Win_bytes_forward",
        "Init_Win_bytes_backward",
        "act_data_pkt_fwd",
        "min_seg_size_forward",
        "Active Mean",
        "Active Std",
        "Active Max",
        "Active Min",
        "Idle Mean",
        "Idle Std",
        "Idle Max",
        "Idle Min",
    ]

    dfs = []
    for f in csv_files:
        try:
            df_temp = pd.read_csv(f)
            df_temp.columns = df_temp.columns.str.strip()
            if "Label" in df_temp.columns:
                cols = [c for c in feature_columns if c in df_temp.columns] + ["Label"]
                dfs.append(df_temp[cols])
                print(f"  Loaded {os.path.basename(f)}: {len(df_temp)} rows")
        except Exception as e:
            print(f"  Failed to load {f}: {e}")

    if not dfs:
        raise ValueError("No data loaded.")

    df = pd.concat(dfs, ignore_index=True)

    # Clean data
    print("\n=== Preprocessing ===")
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    df.dropna(inplace=True)
    print(f"After cleaning: {len(df)} samples")

    # Binary labels: BENIGN=-1, Attack=+1
    df["binary_label"] = df["Label"].apply(
        lambda x: -1 if "BENIGN" in str(x).upper() else 1
    )

    # Stratified sampling with class balancing (curriculum learning)
    n_samples = min(len(df), max_samples)
    benign_target = max(1, int(n_samples / (1 + balance_ratio)))
    attack_target = max(1, int(benign_target * balance_ratio))

    sampled_parts = []
    for lbl, target in [(-1, benign_target), (1, attack_target)]:
        grp = df[df["binary_label"] == lbl]
        take = min(len(grp), target)
        sampled_parts.append(grp.sample(take, random_state=42))

    df_sampled = pd.concat(sampled_parts, ignore_index=True)

    X = df_sampled.drop(["Label", "binary_label"], axis=1).values
    y = df_sampled["binary_label"].values
    feature_names = [
        c for c in df_sampled.columns if c not in ["Label", "binary_label"]
    ]

    print(f"Sampled: {X.shape[0]} samples, {X.shape[1]} features")
    print(f"Class balance: Benign={np.sum(y == -1)}, Attack={np.sum(y == 1)}")

    # Min-Max scaling to [0, 1]
    scaler = MinMaxScaler()
    X_scaled = scaler.fit_transform(X)

    # Scale to [0, π] for quantum gates
    X_quantum = X_scaled * np.pi

    return X_quantum, y, feature_names, scaler


# ==========================================
# 5. Main Execution
# ==========================================
def main():
    print("=" * 60)
    print("  Optimized LS-QSVM for Network Anomaly Detection")
    print("=" * 60)

    # --- Configuration ---
    CICIDS_PATH = "data/raw/cicids/*.csv"
    MAX_SAMPLES = 600  # Representative subset for training
    BALANCE_RATIO = 1.25  # Attack:Benign ratio
    USE_GWO = True  # Use Grey Wolf Optimizer
    GWO_WOLVES = 8
    GWO_ITERATIONS = 10
    MIN_FEATURES = 4
    MAX_FEATURES = 8
    USE_GPU = False

    # --- Load Data ---
    try:
        X_q, y, feature_names, scaler = load_and_preprocess_cicids(
            CICIDS_PATH, MAX_SAMPLES, BALANCE_RATIO
        )
    except FileNotFoundError as e:
        print(f"Error: {e}")
        return

    # Train/Test split
    X_train, X_test, y_train, y_test = train_test_split(
        X_q, y, stratify=y, test_size=0.25, random_state=42
    )
    print(f"\nTrain: {X_train.shape}, Test: {X_test.shape}")

    # --- Feature Selection & Hyperparameter Optimization ---
    if USE_GWO:
        gwo = GreyWolfOptimizer(
            n_features=X_train.shape[1],
            n_wolves=GWO_WOLVES,
            max_iter=GWO_ITERATIONS,
            gamma_bounds=(0.5, 20.0),
            depth_bounds=(1, 2),
            min_features=MIN_FEATURES,
            max_features=MAX_FEATURES,
            w_accuracy=0.9,
            w_features=0.1,
        )
        best_config = gwo.optimize(X_train, y_train)

        feature_mask = best_config["mask"]
        best_gamma = best_config["gamma"]
        best_depth = best_config["depth"]

        selected_features = np.array(feature_names)[feature_mask]
        print("\n=== GWO Results ===")
        print(
            f"Selected features ({len(selected_features)}): {list(selected_features)}"
        )
        print(f"Gamma: {best_gamma:.4f}")
        print(f"Circuit depth: {best_depth}")
    else:
        # Manual configuration fallback
        feature_mask = np.zeros(X_train.shape[1], dtype=bool)
        # Select top features by variance
        variances = np.var(X_train, axis=0)
        top_idx = np.argsort(variances)[::-1][:6]
        feature_mask[top_idx] = True
        best_gamma = 5.0
        best_depth = 1

    # Apply feature selection
    X_train_sel = X_train[:, feature_mask]
    X_test_sel = X_test[:, feature_mask]
    n_qubits = feature_mask.sum()
    print(f"\nUsing {n_qubits} qubits (features)")

    # --- Train Final Model ---
    print("\n=== Training Final LS-QSVM ===")
    device_name = "lightning.gpu" if USE_GPU else "default.qubit"
    qkc = QuantumKernelComputer(
        n_qubits=n_qubits, n_layers=best_depth, device_name=device_name
    )

    print("Computing training kernel...")
    K_train = qkc.build_kernel_matrix(X_train_sel)

    # Train with optimal hyperparameters
    lsqsvm = SparseLSQSVM(gamma=best_gamma, prune_eps=5e-3)
    lsqsvm.fit(K_train, y_train)

    # --- Inference ---
    print("\n=== Inference ===")
    # Get support vector data for test kernel computation
    X_sv = X_train_sel[lsqsvm.support_mask]
    print(f"Computing test kernel with {lsqsvm.n_support} support vectors...")
    K_test = qkc.build_test_kernel_matrix(X_sv, X_test_sel)

    # Find optimal threshold on training set
    K_train_sv = K_train[np.ix_(lsqsvm.support_mask, np.arange(len(y_train)))]
    train_scores = lsqsvm.decision_function(K_train_sv.T)

    best_thresh, best_f1 = 0.0, 0.0
    for thresh in np.linspace(-0.5, 0.5, 21):
        train_pred = np.where(train_scores >= thresh, 1, -1)
        f1 = f1_score(y_train, train_pred, average="weighted")
        if f1 > best_f1:
            best_f1 = f1
            best_thresh = thresh

    print(f"Optimal threshold: {best_thresh:.3f} (train F1={best_f1:.4f})")

    # Predict on test set
    y_pred = lsqsvm.predict(K_test, threshold=best_thresh)

    # --- Evaluation ---
    print("\n" + "=" * 60)
    print("  RESULTS")
    print("=" * 60)

    acc = accuracy_score(y_test, y_pred)
    print(f"\nQuantum LS-QSVM Accuracy: {acc:.4f}")
    print(
        f"Support Vectors: {lsqsvm.n_support} / {len(y_train)} ({100 * lsqsvm.n_support / len(y_train):.1f}%)"
    )

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=["Benign", "Attack"]))

    print("\nPrediction Distribution:")
    print(pd.Series(y_pred).value_counts().rename({-1: "Benign", 1: "Attack"}))

    # --- Classical SVM Baseline ---
    print("\n=== Classical SVM Baseline ===")
    from sklearn.svm import SVC

    svm_clf = SVC(kernel="rbf", C=1.0, gamma="scale", class_weight="balanced")
    svm_clf.fit(X_train_sel, y_train)
    y_pred_svm = svm_clf.predict(X_test_sel)
    print(f"Classical SVM Accuracy: {accuracy_score(y_test, y_pred_svm):.4f}")

    # --- Plotting ---
    print("\n=== Generating Plots ===")

    # Confusion Matrix
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    cm_q = confusion_matrix(y_test, y_pred)
    disp_q = ConfusionMatrixDisplay(cm_q, display_labels=["Benign", "Attack"])
    disp_q.plot(ax=axes[0], cmap=plt.cm.Blues)
    axes[0].set_title("Quantum LS-QSVM")

    cm_svm = confusion_matrix(y_test, y_pred_svm)
    disp_svm = ConfusionMatrixDisplay(cm_svm, display_labels=["Benign", "Attack"])
    disp_svm.plot(ax=axes[1], cmap=plt.cm.Greens)
    axes[1].set_title("Classical SVM")

    plt.tight_layout()
    plt.show()

    # ROC Curve
    y_scores_q = lsqsvm.decision_function(K_test)
    fpr_q, tpr_q, _ = roc_curve(y_test, y_scores_q)
    roc_auc_q = auc(fpr_q, tpr_q)

    y_scores_svm = svm_clf.decision_function(X_test_sel)
    fpr_svm, tpr_svm, _ = roc_curve(y_test, y_scores_svm)
    roc_auc_svm = auc(fpr_svm, tpr_svm)

    plt.figure(figsize=(8, 6))
    plt.plot(
        fpr_q, tpr_q, "darkorange", lw=2, label=f"Quantum LS-QSVM (AUC={roc_auc_q:.3f})"
    )
    plt.plot(
        fpr_svm, tpr_svm, "green", lw=2, label=f"Classical SVM (AUC={roc_auc_svm:.3f})"
    )
    plt.plot([0, 1], [0, 1], "navy", lw=2, linestyle="--")
    plt.xlim([0, 1])
    plt.ylim([0, 1.05])
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve Comparison")
    plt.legend(loc="lower right")
    plt.grid(alpha=0.3)
    plt.show()

    print("\n=== Done ===")


if __name__ == "__main__":
    main()
