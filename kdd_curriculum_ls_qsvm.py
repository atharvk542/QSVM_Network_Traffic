"""
Curriculum Learning LS-QSVM for Network Anomaly Detection (NSL-KDD)

Implements progressive training from easy to hard examples with:
- Difficulty scoring using classical KNN
- Temporal drift awareness
- Weighted LS-SVM for graceful forgetting
- Incremental kernel computation
"""

import numpy as np
import pandas as pd
import glob
import os
import time
import matplotlib.pyplot as plt
from scipy.linalg import solve, LinAlgError, cho_factor, cho_solve

# Scikit-learn imports
from sklearn.preprocessing import MinMaxScaler, LabelEncoder
from sklearn.neighbors import KNeighborsClassifier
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
    Computes quantum kernel matrix using PennyLane with caching.
    """

    def __init__(self, n_qubits, n_layers=2, device_name="default.qubit", shots=None):
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        self.shots = shots
        self.device_name = device_name
        self._device = None
        self._qnode = None
        self.kernel_cache = {}  # Cache for computed kernel entries

    @property
    def device(self):
        if self._device is None:
            try:
                self._device = qml.device(self.device_name, wires=self.n_qubits, shots=self.shots)
            except Exception as exc:
                print(f"Falling back to default.qubit: {exc}")
                self.device_name = "default.qubit"
                self._device = qml.device(self.device_name, wires=self.n_qubits, shots=self.shots)
        return self._device

    def _build_zzfeaturemap(self, x):
        for layer in range(self.n_layers):
            for j in range(self.n_qubits):
                qml.Hadamard(wires=j)
            for j in range(self.n_qubits):
                qml.RZ(x[j], wires=j)
            for j in range(self.n_qubits - 1):
                qml.CNOT(wires=[j, j + 1])
                qml.RZ((np.pi - x[j]) * (np.pi - x[j + 1]), wires=j + 1)
                qml.CNOT(wires=[j, j + 1])

    def _fidelity_circuit(self, x1, x2):
        self._build_zzfeaturemap(x2)
        qml.adjoint(self._build_zzfeaturemap)(x1)
        return qml.probs(wires=range(self.n_qubits))

    def kernel_entry(self, x1, x2, cache_key=None):
        """Compute kernel entry with optional caching."""
        if cache_key is not None and cache_key in self.kernel_cache:
            return self.kernel_cache[cache_key]
        
        if self._qnode is None:
            self._qnode = qml.QNode(self._fidelity_circuit, self.device)
        probs = self._qnode(x1, x2)
        result = np.real(np.clip(probs[0], 0.0, 1.0))
        
        if cache_key is not None:
            self.kernel_cache[cache_key] = result
        
        return result

    def build_kernel_matrix(self, X, existing_K=None, existing_size=0, symmetric=True):
        """
        Build kernel matrix incrementally.
        If existing_K provided, only compute new rows/columns.
        """
        m = X.shape[0]
        
        if existing_K is None:
            K = np.zeros((m, m))
            start_idx = 0
        else:
            # Expand existing matrix
            K = np.zeros((m, m))
            K[:existing_size, :existing_size] = existing_K
            start_idx = existing_size
        
        print(f"Computing kernel matrix (new: {start_idx}->{m}, total: {m}x{m})...")
        start_time = time.time()
        
        # Compute new entries
        for i in range(start_idx, m):
            if i % 20 == 0:
                elapsed = time.time() - start_time
                print(f"  Row {i}/{m} ({elapsed:.1f}s elapsed)", end="\r")
            
            for j in range(m if not symmetric else i + 1):
                if i < existing_size and j < existing_size:
                    continue  # Already computed
                
                cache_key = (i, j) if i <= j else (j, i)
                k_ij = self.kernel_entry(X[i], X[j], cache_key=cache_key)
                K[i, j] = k_ij
                if symmetric and i != j:
                    K[j, i] = k_ij
        
        print(f"  Kernel computation done in {time.time() - start_time:.2f}s          ")
        return K

    def build_test_kernel_matrix(self, X_sv, X_test):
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
# 2. Weighted Sparse LS-QSVM
# ==========================================
class WeightedSparseLSQSVM:
    """LS-QSVM with sample weights for curriculum learning."""
    
    def __init__(self, gamma=1.0, jitter=1e-8, prune_eps=1e-3):
        self.gamma = gamma
        self.jitter = jitter
        self.prune_eps = prune_eps
        self.alpha = None
        self.b = None
        self.support_mask = None
        self.y_sv = None
        self.n_support = 0

    def fit(self, K, y, sample_weights=None, verbose=True):
        """
        Solve weighted LS-SVM system.
        sample_weights: importance of each training sample (default: all 1.0)
        """
        m = K.shape[0]
        y = np.asarray(y).reshape(-1, 1)
        y_flat = y.flatten()
        
        if sample_weights is None:
            sample_weights = np.ones(m)
        else:
            sample_weights = np.asarray(sample_weights)
        
        # Construct Omega matrix
        Omega = K * (y @ y.T)
        
        # Weighted regularization: diagonal matrix of (1/gamma + jitter) * (1/weight)
        weight_diag = np.diag(1.0 / (sample_weights + 1e-10))
        regularizer = (1.0 / self.gamma) * weight_diag + self.jitter * np.eye(m)
        bottom_right = Omega + regularizer
        
        # Assemble augmented matrix
        A = np.zeros((m + 1, m + 1))
        A[0, 0] = self.jitter
        A[0, 1:] = y_flat
        A[1:, 0] = y_flat
        A[1:, 1:] = bottom_right
        
        rhs = np.zeros(m + 1)
        rhs[1:] = sample_weights  # Weighted RHS
        
        if verbose:
            print(f"Solving weighted linear system (avg weight: {np.mean(sample_weights):.3f})...")
        
        try:
            try:
                c, low = cho_factor(A)
                solution = cho_solve((c, low), rhs)
            except LinAlgError:
                solution = solve(A, rhs, assume_a="sym")
            
            alpha_full = solution[1:]
            
            # Sparsification
            self.support_mask = np.abs(alpha_full) >= self.prune_eps
            
            if not self.support_mask.any():
                if verbose:
                    print("  Warning: All alphas below threshold; keeping top 10%")
                threshold = np.percentile(np.abs(alpha_full), 90)
                self.support_mask = np.abs(alpha_full) >= threshold
            
            self.alpha = alpha_full[self.support_mask]
            self.y_sv = y_flat[self.support_mask]
            self.n_support = self.support_mask.sum()
            
            # Bias correction
            alpha_weighted = self.alpha * self.y_sv
            K_sv = K[:, self.support_mask]
            f_train = K_sv @ alpha_weighted
            self.b = float(np.mean(y_flat - f_train))
            
            if verbose:
                sparsity = 100 * (1 - self.n_support / m)
                print(f"  Sparsified: {self.n_support}/{m} support vectors ({sparsity:.1f}% pruned)")
                print(f"  Bias b = {self.b:.4f}")
        
        except LinAlgError as e:
            print(f"  Linear algebra error: {e}")
            raise
        
        return self

    def decision_function(self, K_test):
        alpha_weighted = self.alpha * self.y_sv
        return K_test.T @ alpha_weighted + self.b

    def predict(self, K_test, threshold=0.0):
        decision = self.decision_function(K_test)
        return np.where(decision >= threshold, 1, -1)


# ==========================================
# 3. Curriculum Difficulty Scorer
# ==========================================
def compute_difficulty_scores(X, y, temporal_weight=0.3):
    """
    Assign difficulty scores to each sample.
    Lower score = easier (high confidence)
    Higher score = harder (low confidence, near boundary)
    """
    print("\n=== Computing Curriculum Difficulty Scores ===")
    
    # Step 1: Classical KNN scoring
    knn = KNeighborsClassifier(n_neighbors=5)
    knn.fit(X, y)
    
    # Get predicted probabilities
    proba = knn.predict_proba(X)
    
    # Difficulty = 1 - confidence (entropy-based)
    max_proba = np.max(proba, axis=1)
    confidence_score = max_proba
    difficulty_from_confidence = 1.0 - confidence_score
    
    # Step 2: Temporal scoring (if data has implicit time ordering)
    # Assume later samples = newer attacks (concept drift)
    n = len(X)
    temporal_score = np.linspace(0, 1, n)  # 0 (old) to 1 (new)
    
    # Combine scores
    difficulty = (1 - temporal_weight) * difficulty_from_confidence + temporal_weight * temporal_score
    
    print(f"  Difficulty range: [{difficulty.min():.3f}, {difficulty.max():.3f}]")
    print(f"  Mean difficulty: {difficulty.mean():.3f}")
    
    return difficulty


# ==========================================
# 4. Curriculum Training Loop
# ==========================================
def curriculum_training(X_train, y_train, X_val, y_val, feature_mask, 
                       gamma=10.0, circuit_depth=2, prune_threshold=0.05):
    """
    Progressive curriculum training from easy to hard examples.
    """
    print("\n" + "=" * 60)
    print("  CURRICULUM LEARNING TRAINING")
    print("=" * 60)
    
    # Apply feature selection
    X_train_sel = X_train[:, feature_mask]
    X_val_sel = X_val[:, feature_mask]
    n_qubits = feature_mask.sum()
    
    # Compute difficulty scores
    difficulty = compute_difficulty_scores(X_train_sel, y_train)
    
    # Sort by difficulty
    sorted_indices = np.argsort(difficulty)
    X_sorted = X_train_sel[sorted_indices]
    y_sorted = y_train[sorted_indices]
    difficulty_sorted = difficulty[sorted_indices]
    
    # Initialize quantum kernel computer
    qkc = QuantumKernelComputer(n_qubits=n_qubits, n_layers=circuit_depth)
    
    # Curriculum phases
    phases = [
        {"name": "Foundation (Easy)", "pct": 0.3, "weight_decay": 1.0},
        {"name": "Intermediate", "pct": 0.6, "weight_decay": 0.9},
        {"name": "Advanced (Hard)", "pct": 0.85, "weight_decay": 0.7},
        {"name": "Drift Adaptation", "pct": 1.0, "weight_decay": 0.5},
    ]
    
    best_model = None
    best_val_acc = 0.0
    K_cumulative = None
    cumulative_size = 0
    
    for phase_idx, phase in enumerate(phases):
        print(f"\n--- Phase {phase_idx + 1}: {phase['name']} ---")
        
        # Select samples up to this phase percentage
        phase_size = int(phase['pct'] * len(X_sorted))
        X_phase = X_sorted[:phase_size]
        y_phase = y_sorted[:phase_size]
        
        # Compute sample weights (exponential decay for older samples)
        sample_weights = np.ones(phase_size)
        decay_start = max(0, cumulative_size)
        for i in range(decay_start):
            age_factor = (decay_start - i) / max(decay_start, 1)
            sample_weights[i] *= (phase['weight_decay'] ** age_factor)
        
        print(f"  Training on {phase_size} samples (new: {phase_size - cumulative_size})")
        print(f"  Weight range: [{sample_weights.min():.3f}, {sample_weights.max():.3f}]")
        
        # Incremental kernel computation
        start_time = time.time()
        K_cumulative = qkc.build_kernel_matrix(
            X_phase, 
            existing_K=K_cumulative, 
            existing_size=cumulative_size
        )
        kernel_time = time.time() - start_time
        
        # Train weighted LS-QSVM
        model = WeightedSparseLSQSVM(gamma=gamma, prune_eps=prune_threshold)
        model.fit(K_cumulative, y_phase, sample_weights=sample_weights)
        
        # Validate
        X_sv = X_phase[model.support_mask]
        K_val = qkc.build_test_kernel_matrix(X_sv, X_val_sel)
        val_pred = model.predict(K_val)
        val_acc = accuracy_score(y_val, val_pred)
        
        print(f"  Validation Accuracy: {val_acc:.4f}")
        print(f"  Kernel time: {kernel_time:.2f}s")
        
        # Track best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_model = {
                'model': model,
                'X_sv': X_sv,
                'phase': phase['name'],
                'accuracy': val_acc
            }
            print(f"  *** New best model! ***")
        
        cumulative_size = phase_size
        
        # Early stopping if accuracy drops significantly
        if phase_idx > 0 and val_acc < best_val_acc - 0.05:
            print(f"  Accuracy dropped significantly. Stopping curriculum.")
            break
    
    print(f"\n=== Best Model: {best_model['phase']} (Val Acc: {best_model['accuracy']:.4f}) ===")
    return best_model, qkc


# ==========================================
# 5. Feature Selection & Data Loading
# ==========================================
def fast_feature_selection(X, y, n_features=8):
    from sklearn.feature_selection import SelectKBest, mutual_info_classif, VarianceThreshold
    
    print(f"\n=== Feature Selection (MI, k={n_features}) ===")
    
    var_thresh = VarianceThreshold(threshold=1e-10)
    X_var = var_thresh.fit_transform(X)
    var_mask = var_thresh.get_support()
    
    k = min(n_features, X_var.shape[1])
    mi_scores = mutual_info_classif(X_var, y, random_state=42)
    top_indices = np.argsort(mi_scores)[::-1][:k]
    
    original_indices = np.where(var_mask)[0]
    selected_indices = original_indices[top_indices]
    
    full_mask = np.zeros(X.shape[1], dtype=bool)
    full_mask[selected_indices] = True
    
    return full_mask


def load_kdd_data(train_path, test_path, max_samples=1000):
    """Load and preprocess NSL-KDD data."""
    print("=== NSL-KDD Data Loading ===")
    
    # Column names for NSL-KDD
    columns = [
        'duration', 'protocol_type', 'service', 'flag', 'src_bytes', 'dst_bytes',
        'land', 'wrong_fragment', 'urgent', 'hot', 'num_failed_logins', 'logged_in',
        'num_compromised', 'root_shell', 'su_attempted', 'num_root', 'num_file_creations',
        'num_shells', 'num_access_files', 'num_outbound_cmds', 'is_host_login',
        'is_guest_login', 'count', 'srv_count', 'serror_rate', 'srv_serror_rate',
        'rerror_rate', 'srv_rerror_rate', 'same_srv_rate', 'diff_srv_rate',
        'srv_diff_host_rate', 'dst_host_count', 'dst_host_srv_count',
        'dst_host_same_srv_rate', 'dst_host_diff_srv_rate', 'dst_host_same_src_port_rate',
        'dst_host_srv_diff_host_rate', 'dst_host_serror_rate', 'dst_host_srv_serror_rate',
        'dst_host_rerror_rate', 'dst_host_srv_rerror_rate', 'label', 'difficulty'
    ]
    
    print("Loading training data...")
    df_train = pd.read_csv(train_path, names=columns, header=None)
    print("Loading test data...")
    df_test = pd.read_csv(test_path, names=columns, header=None)
    
    # Combine for unified preprocessing
    df = pd.concat([df_train, df_test], ignore_index=True)
    
    # Binary classification: normal vs attack
    df['binary_label'] = df['label'].apply(lambda x: -1 if 'normal' in str(x).lower() else 1)
    
    # Encode categorical features
    categorical_cols = ['protocol_type', 'service', 'flag']
    for col in categorical_cols:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
    
    # Drop original label and difficulty columns
    feature_cols = [c for c in df.columns if c not in ['label', 'difficulty', 'binary_label']]
    X = df[feature_cols].values
    y = df['binary_label'].values
    
    # Balanced sampling
    normal_idx = np.where(y == -1)[0]
    attack_idx = np.where(y == 1)[0]
    
    n_per_class = max_samples // 2
    normal_sample = np.random.choice(normal_idx, min(len(normal_idx), n_per_class), replace=False)
    attack_sample = np.random.choice(attack_idx, min(len(attack_idx), n_per_class), replace=False)
    
    sample_idx = np.concatenate([normal_sample, attack_sample])
    np.random.shuffle(sample_idx)
    
    X_sampled = X[sample_idx]
    y_sampled = y[sample_idx]
    
    print(f"Sampled: {len(X_sampled)} samples")
    print(f"Class balance - Benign={np.sum(y_sampled == -1)}, Attack={np.sum(y_sampled == 1)}")
    
    # Scale features to [0, π] range
    scaler = MinMaxScaler()
    X_scaled = scaler.fit_transform(X_sampled) * np.pi
    
    return X_scaled, y_sampled


# ==========================================
# 6. Main Execution
# ==========================================
def main():
    print("=" * 60)
    print("  Curriculum Learning LS-QSVM (NSL-KDD)")
    print("=" * 60)
    
    # Configuration
    TRAIN_PATH = "/home/athar/QSVM_Network_Traffic/data/KDDTrain+.txt"
    TEST_PATH = "/home/athar/QSVM_Network_Traffic/data/KDDTest+.txt"
    MAX_SAMPLES = 1000
    N_FEATURES = 8
    GAMMA = 10.0
    CIRCUIT_DEPTH = 2
    PRUNE_THRESHOLD = 0.05
    
    # Load data
    X, y = load_kdd_data(TRAIN_PATH, TEST_PATH, MAX_SAMPLES)
    
    # Split: 60% train, 20% validation (for curriculum), 20% test
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val, y_train_val, test_size=0.25, stratify=y_train_val, random_state=42
    )
    
    print(f"\nTrain: {X_train.shape}, Val: {X_val.shape}, Test: {X_test.shape}")
    
    # Feature selection
    feature_mask = fast_feature_selection(X_train, y_train, N_FEATURES)
    
    # Curriculum training
    best_model_info, qkc = curriculum_training(
        X_train, y_train, X_val, y_val, feature_mask,
        gamma=GAMMA, circuit_depth=CIRCUIT_DEPTH, prune_threshold=PRUNE_THRESHOLD
    )
    
    # Final test evaluation
    print("\n" + "=" * 60)
    print("  FINAL TEST EVALUATION")
    print("=" * 60)
    
    X_test_sel = X_test[:, feature_mask]
    K_test = qkc.build_test_kernel_matrix(best_model_info['X_sv'], X_test_sel)
    y_pred = best_model_info['model'].predict(K_test)
    
    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average="weighted")
    
    print(f"\nCurriculum LS-QSVM Test Accuracy: {acc:.4f}")
    print(f"F1 Score: {f1:.4f}")
    print(f"Support Vectors: {best_model_info['model'].n_support}")
    
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=["Benign", "Attack"]))
    
    # Comparison with classical SVM
    from sklearn.svm import SVC
    svm_clf = SVC(kernel="rbf", C=1.0, gamma="scale", class_weight="balanced")
    svm_clf.fit(X_train[:, feature_mask], y_train)
    y_pred_svm = svm_clf.predict(X_test_sel)
    acc_svm = accuracy_score(y_test, y_pred_svm)
    
    print(f"\nClassical SVM Accuracy: {acc_svm:.4f}")
    print(f"\nImprovement: {((acc - acc_svm) / acc_svm * 100):.2f}%")
    
    print("\n=== Done ===")


if __name__ == "__main__":
    main()
