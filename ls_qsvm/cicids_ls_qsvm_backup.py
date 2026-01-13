"""
LS-QSVM Implementation for CIC-IDS-2017
Based on LS-SVM formulation from Nature s41598-025-95621-7
"""

import numpy as np
import pandas as pd
import glob
import os
import time
import matplotlib.pyplot as plt
from scipy.linalg import solve, LinAlgError

# Scikit-learn imports
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay,
    roc_curve,
    auc,
)
from sklearn.ensemble import RandomForestClassifier

# Quantum computing imports
import pennylane as qml

# Set random seed
np.random.seed(42)


# ==========================================
# 1. Quantum Kernel Computer
# ==========================================
class QuantumKernelComputer:
    """Computes quantum kernel matrix using PennyLane."""

    def __init__(
        self,
        n_qubits,
        n_layers=1,
        device_name="default.qubit",
        shots=None,
        encoding="ry",
    ):
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        self.shots = shots
        self.device_name = device_name
        self.encoding = encoding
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

    def _build_feature_circuit(self, x):
        """Build quantum feature circuit with angle encoding + entangling layers."""
        if self.encoding == "xyz":
            for j in range(self.n_qubits):
                qml.RX(x[j], wires=j)
                qml.RY(x[j], wires=j)
                qml.RZ(x[j], wires=j)
        else:
            for j in range(self.n_qubits):
                qml.RY(x[j], wires=j)

        for _ in range(self.n_layers):
            for j in range(self.n_qubits - 1):
                qml.CNOT(wires=[j, j + 1])

    def _fidelity_circuit(self, x1, x2):
        """Fidelity circuit: U†(x1) U(x2) |0⟩ measurement."""
        self._build_feature_circuit(x2)
        qml.adjoint(self._build_feature_circuit)(x1)
        return qml.probs(wires=range(self.n_qubits))

    def kernel_entry(self, x1, x2):
        """Compute single kernel entry K(x1, x2)."""
        if self._qnode is None:
            self._qnode = qml.QNode(self._fidelity_circuit, self.device)
        probs = self._qnode(x1, x2)
        return np.real(np.clip(probs[0], 0.0, 1.0))

    def build_kernel_matrix(self, X, symmetric=True):
        """Build quantum kernel matrix for data X."""
        m = X.shape[0]
        K = np.zeros((m, m))
        print(f"Computing {m}x{m} kernel matrix...")
        start_time = time.time()

        for i in range(m):
            if i % 10 == 0:
                print(f"  Row {i}/{m}", end="\r")
            for j in range(i, m):
                k_ij = self.kernel_entry(X[i], X[j])
                K[i, j] = k_ij
                if symmetric and i != j:
                    K[j, i] = k_ij

        print(f"  Kernel computation done in {time.time() - start_time:.2f}s")
        return K

    def build_test_kernel_matrix(self, X_train, X_test):
        """Build kernel matrix between training and test sets."""
        m_train, m_test = X_train.shape[0], X_test.shape[0]
        K_test = np.zeros((m_train, m_test))
        print(f"Computing {m_train}x{m_test} test kernel matrix...")

        for i in range(m_train):
            if i % 10 == 0:
                print(f"  Row {i}/{m_train}", end="\r")
            for j in range(m_test):
                K_test[i, j] = self.kernel_entry(X_train[i], X_test[j])

        return K_test


# ==========================================
# 2. LS-QSVM Solver (Paper Formulation)
# ==========================================
class LSQSVM:
    """
    Least Squares Quantum SVM based on Nature s41598-025-95621-7.

    Linear System:
    [ 0      y^T       ] [ b ]   [ 0 ]
    [ y   K + γ^(-1)I  ] [ α ] = [ 1 ]

    Prediction:
    f(x) = Σ α_i * K(x_i, x) + b
    """

    def __init__(self, gamma=1.0, jitter=1e-8, prune_eps=1e-4):
        self.gamma = gamma
        self.jitter = jitter
        self.prune_eps = prune_eps
        self.alpha = None
        self.b = None
        self.X_train = None

    def fit(self, K, y):
        """
        Solve the linear system using standard LS-SVM formulation.

        System:
        [ 0      y^T       ] [ b ]   [ 0 ]
        [ y   Ω + γ^(-1)I  ] [ α ] = [ 1 ]

        Where Ω_ij = y_i * y_j * K_ij

        Parameters:
        -----------
        K : array (m, m) - Kernel matrix
        y : array (m,) - Labels {-1, +1}
        """
        m = K.shape[0]
        y = y.reshape(-1, 1)
        y_full = y.flatten()
        self.y_full = y_full

        # Construct Omega matrix
        # Omega_ij = y_i * y_j * K_ij
        Omega = K * (y @ y.T)

        # Regularization term added to diagonal of Omega
        # Omega + (1/gamma)*I
        regularizer = (1.0 / self.gamma) * np.eye(m)
        regularizer += self.jitter * np.eye(m)

        bottom_right = Omega + regularizer

        # Assemble A
        A = np.zeros((m + 1, m + 1))
        A[0, 0] = 0
        A[0, 1:] = y.flatten()
        A[1:, 0] = y.flatten()
        A[1:, 1:] = bottom_right

        # Construct RHS
        # rhs = [0; 1] where 1 is vector of ones
        rhs = np.zeros(m + 1)
        rhs[0] = 0
        rhs[1:] = 1.0

        print("Solving linear system...")
        try:
            solution = solve(A, rhs, assume_a="sym")
            self.b = solution[0]
            alpha_full = solution[1:]
            # Sparsify: zero-out tiny alphas for faster inference
            self.support_mask = np.abs(alpha_full) >= self.prune_eps
            if not self.support_mask.any():
                print(
                    "  Warning: pruning removed all supports; disabling pruning for this fit"
                )
                self.support_mask = np.ones_like(alpha_full, dtype=bool)
            self.alpha = alpha_full[self.support_mask]
            self.y_train = y_full[self.support_mask]
            # Re-estimate bias after pruning to reduce drift
            alpha_weighted = self.alpha * self.y_train
            K_support = K[:, self.support_mask]
            f_train = K_support @ alpha_weighted
            self.b = float(np.mean(self.y_full - f_train))
            print(
                f"  Pruned alphas: kept {self.support_mask.sum()} / {len(self.support_mask)} support vectors"
            )
            print(f"  Solved. b={self.b:.4f}")
        except LinAlgError as e:
            print(f"  Linear algebra error: {e}")
            raise

        return self

    def decision_function(self, K_test):
        """
        Calculate raw decision function values.
        f(x) = Σ α_i * y_i * K(x_i, x) + b
        """
        # Weight alpha by training labels (only retained support vectors)
        alpha_weighted = self.alpha * self.y_train
        # K_test is shape (m_train, m_test); subset rows by support mask
        K_support = K_test[self.support_mask, :]
        return K_support.T @ alpha_weighted + self.b

    def predict(self, K_test, threshold=0.0):
        """
        Predict labels with adjustable decision threshold.
        """
        decision = self.decision_function(K_test)
        return np.where(decision >= threshold, 1, -1)


# ==========================================
# 3. Helper Functions
# ==========================================
def scale_features_to_quantum(X):
    """Scale features to [0, π]."""
    X_min = X.min(axis=0)
    X_max = X.max(axis=0)
    X_range = X_max - X_min
    X_range[X_range == 0] = 1.0
    X_scaled = (X - X_min) / X_range * np.pi
    return X_scaled, {"min": X_min, "max": X_max}


def apply_quantum_scaling(X, scaler_params):
    """Apply scaling to new data."""
    X_min = scaler_params["min"]
    X_max = scaler_params["max"]
    X_range = X_max - X_min
    X_range[X_range == 0] = 1.0
    X_scaled = (X - X_min) / X_range * np.pi
    return np.clip(X_scaled, 0, np.pi)


# ==========================================
# 4. Main Execution
# ==========================================
def main():
    print("=== LS-QSVM Execution Started ===")

    # --- Configuration ---
    CICIDS_PATH = "data/raw/cicids/*.csv"
    MAX_SAMPLES = 600  # more samples for better learning
    FEATURE_GRID = [4, 6]  # explore small qubit counts for speed/accuracy tradeoff
    LAYER_GRID = [1]  # shallow circuit (faster, often enough)
    GAMMA_GRID = [0.5, 1.0, 2.0, 5.0, 10.0]  # wider regularization search
    PRUNE_GRID = [1e-3, 5e-3, 1e-2]  # stronger pruning options
    THRESH_GRID = [0.0, 0.1, 0.2, 0.3]  # higher thresholds to balance recall
    USE_GPU = False  # set to True to try lightning.gpu if available

    # --- Data Loading ---
    csv_files = glob.glob(CICIDS_PATH)
    if not csv_files:
        print(f"Error: No CSV files found at {CICIDS_PATH}")
        return

    print(f"Found {len(csv_files)} CSV files.")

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
        print("No data loaded.")
        return

    df_raw = pd.concat(dfs, ignore_index=True)

    # --- Preprocessing ---
    print("\nPreprocessing...")
    df_raw.replace([np.inf, -np.inf], np.nan, inplace=True)
    df_raw.dropna(inplace=True)

    # Binary Labels: BENIGN=-1, Attack=+1
    df_raw["binary_label"] = df_raw["Label"].apply(
        lambda x: -1 if "BENIGN" in str(x).upper() else 1
    )

    # Stratified Sampling with benign:attack ≈ 1:1.25
    n_samples = min(len(df_raw), MAX_SAMPLES)
    benign_target = max(1, int(n_samples / (1 + 1.25)))
    attack_target = max(1, int(benign_target * 1.25))

    df_sampled_parts = []
    for lbl, target in [(-1, benign_target), (1, attack_target)]:
        grp = df_raw[df_raw["binary_label"] == lbl]
        take = min(len(grp), target)
        df_sampled_parts.append(grp.sample(take, random_state=42))
    df_sampled = pd.concat(df_sampled_parts, ignore_index=True)

    X_raw = df_sampled.drop(["Label", "binary_label"], axis=1).values
    y = df_sampled["binary_label"].values

    print(f"Sampled Data: {X_raw.shape}, Labels: {y.shape}")
    print(
        f"Class Balance: -1 (Benign): {np.sum(y == -1)}, +1 (Attack): {np.sum(y == 1)}"
    )

    # Min-Max Scaling
    print("\nApplying Min-Max scaling to [0, 1]...")
    mm_scaler = MinMaxScaler()
    X_mm = mm_scaler.fit_transform(X_raw)

    # Feature Selection via RandomForest feature importance
    print("Ranking features via RandomForest importance...")
    rf = RandomForestClassifier(
        n_estimators=80,
        max_depth=12,
        random_state=42,
        n_jobs=-1,
        class_weight="balanced",
    )
    rf.fit(X_mm, y)
    importances = rf.feature_importances_
    top_idx_sorted = np.argsort(importances)[::-1]
    print("Top 10 feature indices (importance desc):", top_idx_sorted[:10])

    # Ensure grids are within available feature count
    feature_grid = [k for k in FEATURE_GRID if k <= len(top_idx_sorted)]
    if not feature_grid:
        print("No valid feature counts in FEATURE_GRID.")
        return

    best_overall = {
        "acc": 0.0,
        "top_k": None,
        "layers": None,
        "gamma": None,
        "prune": None,
        "thr": 0.0,
    }

    for top_k in feature_grid:
        print(f"\n=== Trying top_k={top_k} features ===")
        X_sel = X_mm[:, top_idx_sorted[:top_k]]
        X_q, _ = scale_features_to_quantum(X_sel)

        X_train, X_test, y_train, y_test = train_test_split(
            X_q, y, stratify=y, test_size=0.25, random_state=42
        )
        print(f"Train shape: {X_train.shape}, Test shape: {X_test.shape}")

        for n_layers in LAYER_GRID:
            print(f"  -- depth n_layers={n_layers} --")
            device_name = "lightning.gpu" if USE_GPU else "default.qubit"
            qkc = QuantumKernelComputer(
                n_qubits=top_k, n_layers=n_layers, device_name=device_name
            )

            print("  Computing Training Kernel...")
            K_train_full = qkc.build_kernel_matrix(X_train)

            # Validation split for hyperparameter search (uses the same kernel)
            Xtr_idx, Xval_idx, ytr, yval = train_test_split(
                np.arange(len(y_train)),
                y_train,
                test_size=0.25,
                stratify=y_train,
                random_state=42,
            )
            K_tt = K_train_full[np.ix_(Xtr_idx, Xtr_idx)]
            K_tv = K_train_full[np.ix_(Xtr_idx, Xval_idx)]

            def evaluate_combo(gamma_val, prune_val, thresh_val):
                model = LSQSVM(gamma=gamma_val, prune_eps=prune_val)
                model.fit(K_tt, ytr)
                scores = model.decision_function(K_tv)
                preds = np.where(scores >= thresh_val, 1, -1)
                return accuracy_score(yval, preds)

            best_local = (0.0, None, None, None)
            for g in GAMMA_GRID:
                for p in PRUNE_GRID:
                    for th in THRESH_GRID:
                        acc = evaluate_combo(g, p, th)
                        if acc > best_local[0]:
                            best_local = (acc, g, p, th)

            loc_acc, loc_g, loc_p, loc_th = best_local
            print(
                f"    Best val acc={loc_acc:.4f} with gamma={loc_g}, prune={loc_p}, thr={loc_th}"
            )

            if loc_acc > best_overall["acc"]:
                best_overall = {
                    "acc": loc_acc,
                    "top_k": top_k,
                    "layers": n_layers,
                    "gamma": loc_g,
                    "prune": loc_p,
                    "thr": loc_th,
                }
                print(
                    f"    >> New overall best: acc={loc_acc:.4f}, top_k={top_k}, layers={n_layers}, gamma={loc_g}, prune={loc_p}, thr={loc_th}"
                )

    if best_overall["top_k"] is None:
        print("No valid hyperparameter combination found.")
        return

    best_top_k = best_overall["top_k"]
    best_layers = best_overall["layers"]
    best_g = best_overall["gamma"]
    best_p = best_overall["prune"]
    best_th = best_overall["thr"]

    print(
        f"\nTraining LS-QSVM with best params: top_k={best_top_k}, layers={best_layers}, gamma={best_g}, prune={best_p}, thr={best_th}"
    )

    # Recompute data for the best feature count
    top_idx_best = top_idx_sorted[:best_top_k]
    X_sel = X_mm[:, top_idx_best]
    X_q, scaler_params = scale_features_to_quantum(X_sel)

    X_train, X_test, y_train, y_test = train_test_split(
        X_q, y, stratify=y, test_size=0.25, random_state=42
    )

    device_name = "lightning.gpu" if USE_GPU else "default.qubit"
    qkc = QuantumKernelComputer(
        n_qubits=best_top_k, n_layers=best_layers, device_name=device_name
    )

    print("Computing Training Kernel...")
    K_train_full = qkc.build_kernel_matrix(X_train)

    lsqsvm = LSQSVM(gamma=best_g, prune_eps=best_p)
    lsqsvm.fit(K_train_full, y_train)

    # --- Classical SVM Baseline ---
    print("\nTraining classical SVM (RBF) baseline...")
    from sklearn.svm import SVC

    svm_clf = SVC(kernel="rbf", C=1.0, gamma="scale", class_weight="balanced")
    svm_clf.fit(X_train, y_train)

    # --- Prediction ---
    print("\nComputing Test Kernel...")
    K_test = qkc.build_test_kernel_matrix(X_train, X_test)

    print("Predicting...")
    y_pred = lsqsvm.predict(K_test, threshold=best_th)

    # --- Evaluation ---
    print("\n=== Results ===")
    print(f"Quantum LS-QSVM Accuracy: {accuracy_score(y_test, y_pred):.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

    print("\nPrediction Distribution:")
    print(pd.Series(y_pred).value_counts())

    # Check for bias
    if len(np.unique(y_pred)) == 1:
        print("\nWARNING: Model is predicting only one class!")
    else:
        print("\nSUCCESS: Model is predicting both classes.")

    # --- Plotting ---
    print("\nGenerating plots...")

    # 1. Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm, display_labels=["Benign", "Attack"]
    )
    disp.plot(cmap=plt.cm.Blues)
    plt.title("Confusion Matrix")
    plt.show()

    # 2. ROC Curve (Quantum)
    y_scores_q = lsqsvm.decision_function(K_test)
    fpr_q, tpr_q, _ = roc_curve(y_test, y_scores_q)
    roc_auc_q = auc(fpr_q, tpr_q)

    # 3. ROC Curve (Classical SVM)
    y_scores_svm = svm_clf.decision_function(X_test)
    fpr_svm, tpr_svm, _ = roc_curve(y_test, y_scores_svm)
    roc_auc_svm = auc(fpr_svm, tpr_svm)

    plt.figure()
    plt.plot(
        fpr_q,
        tpr_q,
        color="darkorange",
        lw=2,
        label=f"Quantum LS-QSVM ROC (AUC = {roc_auc_q:.2f})",
    )
    plt.plot(
        fpr_svm,
        tpr_svm,
        color="green",
        lw=2,
        label=f"Classical SVM ROC (AUC = {roc_auc_svm:.2f})",
    )
    plt.plot([0, 1], [0, 1], color="navy", lw=2, linestyle="--")
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("Receiver Operating Characteristic (ROC)")
    plt.legend(loc="lower right")
    plt.show()


if __name__ == "__main__":
    main()
