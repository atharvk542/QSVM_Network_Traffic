"""
Optimized Least-Squares Quantum SVM (LS-QSVM)
Target Application: Network Anomaly Detection (NSL-KDD Dataset)

Based on specification for robust LS-QSVM with:
- Pruning/Sparsification for fast inference
- Fast feature selection (replaces slow GWO)
- ZZFeatureMap-style quantum circuit
- Curriculum learning with balanced sampling
"""

import numpy as np
import pandas as pd
import urllib.request
import os
import time
import matplotlib.pyplot as plt
from scipy.linalg import solve, LinAlgError, cho_factor, cho_solve

# Scikit-learn imports
from sklearn.preprocessing import MinMaxScaler, LabelEncoder
from sklearn.model_selection import train_test_split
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
# 3. Fast Feature Selection (replaces slow GWO)
# ==========================================
def fast_feature_selection(X, y, n_features=5, feature_names=None):
    """
    Fast feature selection using mutual information + F-score.
    Prioritizes features with high discriminative power.
    """
    from sklearn.feature_selection import SelectKBest, f_classif, mutual_info_classif, VarianceThreshold
    
    print(f"\n=== Fast Feature Selection (Hybrid MI+F-score, k={n_features}) ===")
    
    # Step 1: Remove constant/near-constant features
    var_thresh = VarianceThreshold(threshold=1e-10)
    X_var = var_thresh.fit_transform(X)
    var_mask = var_thresh.get_support()
    
    n_removed = X.shape[1] - X_var.shape[1]
    if n_removed > 0:
        print(f"  Removed {n_removed} constant/near-constant features")
    
    # Step 2: Use mutual information (better for non-linear relationships)
    k = min(n_features, X_var.shape[1])
    
    # Compute both MI and F-scores
    mi_scores = mutual_info_classif(X_var, y, random_state=42)
    selector = SelectKBest(score_func=f_classif, k=k)
    selector.fit(X_var, y)
    f_scores = selector.scores_
    
    # Combine scores (normalized)
    mi_norm = (mi_scores - mi_scores.min()) / (mi_scores.max() - mi_scores.min() + 1e-10)
    f_norm = (f_scores - f_scores.min()) / (f_scores.max() - f_scores.min() + 1e-10)
    combined_scores = 0.6 * mi_norm + 0.4 * f_norm  # Weight MI more
    
    # Select top k features
    top_local_indices = np.argsort(combined_scores)[::-1][:k]
    
    # Map back to original feature indices
    original_indices = np.where(var_mask)[0]
    selected_original_indices = original_indices[top_local_indices]
    
    # Create full mask for original features
    full_mask = np.zeros(X.shape[1], dtype=bool)
    full_mask[selected_original_indices] = True
    
    # Show top features
    print(f"Top {k} features by combined score (MI + F-score):")
    for i, local_idx in enumerate(top_local_indices):
        orig_idx = original_indices[local_idx]
        fname = feature_names[orig_idx] if feature_names else f"Feature {orig_idx}"
        print(f"  {i+1}. {fname}: MI={mi_scores[local_idx]:.3f}, F={f_scores[local_idx]:.2f}, Combined={combined_scores[local_idx]:.3f}")
    
    return full_mask


# ==========================================
# 4. Data Pipeline (NSL-KDD)
# ==========================================
def load_and_preprocess_kdd(max_samples=1000, balance_ratio=1.0):
    """
    Load NSL-KDD data with proper preprocessing:
    1. Download and load NSL-KDD dataset
    2. Clean data and encode categorical features
    3. Binary labeling (normal vs attack)
    4. Stratified sampling with class balancing
    5. Min-Max scaling to [0,1] then [0, π]
    """
    print("=== NSL-KDD Data Loading ===")

    # URLs and paths
    url_train = "https://raw.githubusercontent.com/defcom17/NSL_KDD/master/KDDTrain%2B.txt"
    train_path = "data/KDDTrain+.txt"
    url_test = "https://raw.githubusercontent.com/defcom17/NSL_KDD/master/KDDTest%2B.txt"
    test_path = "data/KDDTest+.txt"

    # Download if not exists
    if not os.path.exists(train_path):
        print("Downloading training data...")
        urllib.request.urlretrieve(url_train, train_path)
    if not os.path.exists(test_path):
        print("Downloading test data...")
        urllib.request.urlretrieve(url_test, test_path)

    # Column names for NSL-KDD
    cols = [
        "duration",
        "protocol_type",
        "service",
        "flag",
        "src_bytes",
        "dst_bytes",
        "land",
        "wrong_fragment",
        "urgent",
        "hot",
        "num_failed_logins",
        "logged_in",
        "num_compromised",
        "root_shell",
        "su_attempted",
        "num_root",
        "num_file_creations",
        "num_shells",
        "num_access_files",
        "num_outbound_cmds",
        "is_host_login",
        "is_guest_login",
        "count",
        "srv_count",
        "serror_rate",
        "srv_serror_rate",
        "rerror_rate",
        "srv_rerror_rate",
        "same_srv_rate",
        "diff_srv_rate",
        "srv_diff_host_rate",
        "dst_host_count",
        "dst_host_srv_count",
        "dst_host_same_srv_rate",
        "dst_host_diff_srv_rate",
        "dst_host_same_src_port_rate",
        "dst_host_srv_diff_host_rate",
        "dst_host_serror_rate",
        "dst_host_srv_serror_rate",
        "dst_host_rerror_rate",
        "dst_host_srv_rerror_rate",
        "label",
        "difficulty"
    ]

    # Load training data
    print("Loading training data...")
    df_train = pd.read_csv(train_path, names=cols)

    # Clean training data
    df_train = df_train.drop_duplicates()
    df_train = df_train.dropna()

    # Encode categorical features
    le_protocol = LabelEncoder()
    le_service = LabelEncoder()
    le_flag = LabelEncoder()

    df_train["protocol_type"] = le_protocol.fit_transform(df_train["protocol_type"])
    df_train["service"] = le_service.fit_transform(df_train["service"])
    df_train["flag"] = le_flag.fit_transform(df_train["flag"])

    # Binary labels: normal=-1, attack=+1
    df_train["binary_label"] = df_train["label"].apply(
        lambda x: -1 if x == "normal" else 1
    )

    # Balance classes by undersampling majority class
    normal_samples = df_train[df_train["binary_label"] == -1]
    attack_samples = df_train[df_train["binary_label"] == 1]

    min_class_size = min(len(normal_samples), len(attack_samples))
    balanced_df_train = pd.concat([
        normal_samples.sample(n=min_class_size, random_state=42),
        attack_samples.sample(n=min_class_size, random_state=42)
    ]).sample(frac=1, random_state=42)

    X_train_full = balanced_df_train.drop(["label", "binary_label", "difficulty"], axis=1)
    y_train_full = balanced_df_train["binary_label"]

    # Load and preprocess test data
    print("Loading test data...")
    df_test = pd.read_csv(test_path, names=cols)

    # Clean test data
    df_test = df_test.drop_duplicates()
    df_test = df_test.dropna()

    # Use same encoders
    df_test["protocol_type"] = le_protocol.transform(df_test["protocol_type"])
    df_test["service"] = le_service.transform(df_test["service"])
    df_test["flag"] = le_flag.transform(df_test["flag"])

    df_test["binary_label"] = df_test["label"].apply(
        lambda x: -1 if x == "normal" else 1
    )

    X_test_full = df_test.drop(["label", "binary_label", "difficulty"], axis=1)
    y_test_full = df_test["binary_label"]

    # Min-Max normalization to [0, 1]
    scaler = MinMaxScaler(feature_range=(0, 1))
    X_train_scaled = scaler.fit_transform(X_train_full)
    X_test_scaled = scaler.transform(X_test_full)

    # Reduce to specified sample size for faster execution
    # Sample proportionally from each class
    n_samples = min(len(y_train_full), max_samples)
    benign_target = max(1, int(n_samples / (1 + balance_ratio)))
    attack_target = max(1, int(benign_target * balance_ratio))

    sampled_parts = []
    for lbl, target in [(-1, benign_target), (1, attack_target)]:
        grp = pd.DataFrame({
            'X': list(X_train_scaled[y_train_full == lbl]),
            'y': y_train_full[y_train_full == lbl]
        })
        take = min(len(grp), target)
        sampled = grp.sample(take, random_state=42)
        sampled_parts.append(sampled)

    df_sampled = pd.concat(sampled_parts, ignore_index=True)
    X_train_scaled = np.array(list(df_sampled['X']))
    y_train_full = df_sampled['y'].values

    # Sample test set similarly (use smaller test set for faster inference)
    test_samples = min(len(y_test_full), max_samples // 4)  # Use 1/4 of train samples for test
    test_benign_target = max(1, int(test_samples / (1 + balance_ratio)))
    test_attack_target = max(1, int(test_benign_target * balance_ratio))

    test_sampled_parts = []
    for lbl, target in [(-1, test_benign_target), (1, test_attack_target)]:
        grp = pd.DataFrame({
            'X': list(X_test_scaled[y_test_full == lbl]),
            'y': y_test_full[y_test_full == lbl]
        })
        take = min(len(grp), target)
        sampled = grp.sample(take, random_state=42)
        test_sampled_parts.append(sampled)

    df_test_sampled = pd.concat(test_sampled_parts, ignore_index=True)
    X_test_scaled = np.array(list(df_test_sampled['X']))
    y_test_full = df_test_sampled['y'].values

    feature_names = [
        c for c in df_train.columns if c not in ["label", "binary_label", "difficulty"]
    ]

    print(f"Sampled: {X_train_scaled.shape[0]} train, {X_test_scaled.shape[0]} test samples")
    print(f"Features: {X_train_scaled.shape[1]}")
    print(f"Class balance - Train: Benign={np.sum(y_train_full == -1)}, Attack={np.sum(y_train_full == 1)}")
    print(f"Class balance - Test: Benign={np.sum(y_test_full == -1)}, Attack={np.sum(y_test_full == 1)}")

    # Scale to [0, π] for quantum gates
    X_quantum_train = X_train_scaled * np.pi
    X_quantum_test = X_test_scaled * np.pi

    return X_quantum_train, X_quantum_test, y_train_full, y_test_full, feature_names, scaler


# ==========================================
# 5. Main Execution
# ==========================================
def main():
    print("=" * 60)
    print("  Optimized LS-QSVM for Network Anomaly Detection (NSL-KDD)")
    print("=" * 60)

    # --- Configuration ---
    MAX_SAMPLES = 1000  # Larger dataset for better accuracy
    BALANCE_RATIO = 1.0  # Equal classes
    N_FEATURES = 8  # More features = better discrimination
    GAMMA = 10.0  # Higher regularization for better generalization
    CIRCUIT_DEPTH = 2  # Deeper circuit for more expressive kernel
    PRUNE_THRESHOLD = 0.05  # Aggressive pruning for sparsity

    # --- Load NSL-KDD Data ---
    try:
        X_train, X_test, y_train, y_test, feature_names, scaler = load_and_preprocess_kdd(
            MAX_SAMPLES, BALANCE_RATIO
        )
    except Exception as e:
        print(f"Error loading data: {e}")
        return

    print(f"\nTrain: {X_train.shape}, Test: {X_test.shape}")

    # --- Fast Feature Selection ---
    feature_mask = fast_feature_selection(X_train, y_train, n_features=N_FEATURES, feature_names=feature_names)

    selected_features = np.array(feature_names)[feature_mask]
    print(f"\nSelected features: {list(selected_features)}")

    # Apply feature selection
    X_train_sel = X_train[:, feature_mask]
    X_test_sel = X_test[:, feature_mask]
    n_qubits = feature_mask.sum()
    print(f"Using {n_qubits} qubits (features)")

    # --- Train Final Model ---
    print("\n=== Training LS-QSVM ===")
    qkc = QuantumKernelComputer(
        n_qubits=n_qubits, n_layers=CIRCUIT_DEPTH, device_name="default.qubit"
    )

    print("Computing training kernel...")
    start_time = time.time()
    K_train = qkc.build_kernel_matrix(X_train_sel)
    kernel_time = time.time() - start_time

    # Train with optimal hyperparameters (aggressive pruning for sparsity)
    lsqsvm = SparseLSQSVM(gamma=GAMMA, prune_eps=PRUNE_THRESHOLD)
    lsqsvm.fit(K_train, y_train)

    # --- Inference ---
    print("\n=== Inference ===")
    # Get support vector data for test kernel computation
    X_sv = X_train_sel[lsqsvm.support_mask]
    print(f"Computing test kernel with {lsqsvm.n_support} support vectors...")
    K_test = qkc.build_test_kernel_matrix(X_sv, X_test_sel)

    # Find optimal threshold on training set
    # Extract kernel between support vectors and all training samples
    K_train_sv = K_train[lsqsvm.support_mask, :]  # Shape: (n_support, n_train)
    train_scores = lsqsvm.decision_function(K_train_sv)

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

    acc_quantum = accuracy_score(y_test, y_pred)
    f1_quantum = f1_score(y_test, y_pred, average="weighted")
    print(f"\n*** Quantum LS-QSVM ***")
    print(f"Accuracy: {acc_quantum:.4f}")
    print(f"F1 Score: {f1_quantum:.4f}")
    print(f"Support Vectors: {lsqsvm.n_support} / {len(y_train)} ({100 * lsqsvm.n_support / len(y_train):.1f}%)")
    print(f"Kernel computation time: {kernel_time:.2f}s")

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=["Benign", "Attack"]))

    # --- Classical SVM Baseline ---
    print("\n=== Classical SVM Baseline ===")
    from sklearn.svm import SVC

    svm_clf = SVC(kernel="rbf", C=1.0, gamma="scale", class_weight="balanced")
    svm_clf.fit(X_train_sel, y_train)
    y_pred_svm = svm_clf.predict(X_test_sel)

    acc_svm = accuracy_score(y_test, y_pred_svm)
    f1_svm = f1_score(y_test, y_pred_svm, average="weighted")
    print(f"Classical SVM Accuracy: {acc_svm:.4f}")
    print(f"Classical SVM F1 Score: {f1_svm:.4f}")

    # --- Comparison Summary ---
    print("\n" + "=" * 60)
    print("  COMPARISON SUMMARY")
    print("=" * 60)
    print(f"{'Metric':<20} {'LS-QSVM':<15} {'Classical SVM':<15} {'Winner':<15}")
    print("-" * 65)
    winner_acc = "LS-QSVM" if acc_quantum > acc_svm else ("Tie" if acc_quantum == acc_svm else "Classical")
    winner_f1 = "LS-QSVM" if f1_quantum > f1_svm else ("Tie" if f1_quantum == f1_svm else "Classical")
    print(f"{'Accuracy':<20} {acc_quantum:<15.4f} {acc_svm:<15.4f} {winner_acc:<15}")
    print(f"{'F1 Score':<20} {f1_quantum:<15.4f} {f1_svm:<15.4f} {winner_f1:<15}")

    # --- Plotting ---
    print("\n=== Generating Plots ===")

    # Confusion Matrix
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    cm_q = confusion_matrix(y_test, y_pred)
    disp_q = ConfusionMatrixDisplay(cm_q, display_labels=["Benign", "Attack"])
    disp_q.plot(ax=axes[0], cmap=plt.cm.Blues)
    axes[0].set_title(f"Quantum LS-QSVM (Acc={acc_quantum:.3f})")

    cm_svm = confusion_matrix(y_test, y_pred_svm)
    disp_svm = ConfusionMatrixDisplay(cm_svm, display_labels=["Benign", "Attack"])
    disp_svm.plot(ax=axes[1], cmap=plt.cm.Greens)
    axes[1].set_title(f"Classical SVM (Acc={acc_svm:.3f})")

    plt.tight_layout()
    plt.savefig("kdd_confusion_matrices.png", dpi=150)
    print("Saved kdd_confusion_matrices.png")
    plt.close()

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
    plt.title("ROC Curve Comparison (NSL-KDD)")
    plt.legend(loc="lower right")
    plt.grid(alpha=0.3)
    plt.savefig("kdd_roc_curves.png", dpi=150)
    print("Saved kdd_roc_curves.png")
    plt.close()

    print("\n=== Done ===")


if __name__ == "__main__":
    main()