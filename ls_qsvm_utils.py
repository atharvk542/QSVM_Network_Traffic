"""
LS-QSVM utilities for quantum kernel computation and LS-SVM solver.
Minimal implementation following paper s41598-025-95621-7
"""

import numpy as np
import pennylane as qml
from scipy.linalg import solve, LinAlgError
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score


class QuantumKernelComputer:
    """Computes quantum kernel matrix using PennyLane."""

    def __init__(self, n_qubits, n_layers=1, device_name="default.qubit", shots=None):
        """
        Parameters:
        -----------
        n_qubits : int
            Number of qubits = number of selected features
        n_layers : int
            Number of entangling layers (CNOT chain)
        device_name : str
            PennyLane device name
        shots : int or None
            Number of shots (None = statevector/exact)
        """
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        self.shots = shots
        self.device = qml.device(device_name, wires=range(n_qubits), shots=shots)

        # Projector onto |0...0⟩
        self.projector = np.zeros((2**n_qubits, 2**n_qubits))
        self.projector[0, 0] = 1.0

    def _build_feature_circuit(self, x):
        """
        Build quantum feature circuit with angle encoding + entangling layers.
        Circuit: [rotations -> CNOT chain] repeated L times

        Parameters:
        -----------
        x : array, shape (n_qubits,)
            Scaled feature vector in [0, π]
        """
        for layer in range(self.n_layers):
            # Single-qubit rotations RY(x_j) scaled by layer
            for j in range(self.n_qubits):
                qml.RY(x[j] * (layer + 1), wires=j)

            # CNOT entangling chain
            for j in range(self.n_qubits - 1):
                qml.CNOT(wires=[j, j + 1])

    def _overlap_circuit_func(self, x1, x2):
        """Overlap circuit: U†(x1) U(x2) |0⟩ and measure |0...0⟩."""
        self._build_feature_circuit(x2)
        qml.adjoint(self._build_feature_circuit)(x1)
        return qml.expval(qml.Hermitian(self.projector, wires=range(self.n_qubits)))

    def kernel_entry(self, x1, x2):
        """
        Compute single kernel entry K(x1, x2).
        Fidelity kernel: K(x1,x2) = |⟨φ(x1)|φ(x2)⟩|²

        For statevector (exact), this computes inner product.
        For shot-based, estimate as overlap probability.
        """
        # Create qnode with current device
        qnode = qml.QNode(self._overlap_circuit_func, self.device)
        k_val = qnode(x1, x2)

        # Ensure in [0,1] and real, then square for fidelity
        k_val = np.real(np.clip(k_val, 0.0, 1.0))
        return k_val**2

    def build_kernel_matrix(self, X, symmetric=True):
        """
        Build quantum kernel matrix for data X.

        Parameters:
        -----------
        X : array, shape (m, n_qubits)
            Feature matrix (each row is a sample, scaled to [0,π])
        symmetric : bool
            If True, exploit symmetry: only compute upper triangle

        Returns:
        --------
        K : array, shape (m, m)
            Quantum kernel matrix
        """
        m = X.shape[0]
        K = np.zeros((m, m))

        for i in range(m):
            for j in range(i, m):
                k_ij = self.kernel_entry(X[i], X[j])
                K[i, j] = k_ij
                if symmetric and i != j:
                    K[j, i] = k_ij

        return K

    def build_test_kernel_matrix(self, X_train, X_test):
        """
        Build kernel matrix between training and test sets.

        Parameters:
        -----------
        X_train : array, shape (m_train, n_qubits)
        X_test : array, shape (m_test, n_qubits)

        Returns:
        --------
        K_test : array, shape (m_train, m_test)
        """
        m_train, m_test = X_train.shape[0], X_test.shape[0]
        K_test = np.zeros((m_train, m_test))

        for i in range(m_train):
            for j in range(m_test):
                K_test[i, j] = self.kernel_entry(X_train[i], X_test[j])

        return K_test


class LSQSVMSolver:
    """Solve LS-SVM using quantum kernel."""

    def __init__(self, gamma=1.0, jitter=1e-8):
        """
        Parameters:
        -----------
        gamma : float
            Regularization parameter γ (controls margin-error tradeoff)
        jitter : float
            Numerical stability jitter added to diagonal
        """
        self.gamma = gamma
        self.jitter = jitter
        self.b = None
        self.alpha = None
        self.K_train = None

    def fit(self, K_train, y):
        """
        Solve LS-SVM linear system for b and α.

        Matrix equation (from paper):
        [ 0      y^T       ] [ b   ]   [ 0 ]
        [ y   K + (1/γ)I  ] [ α ] = [ 1 ]

        Parameters:
        -----------
        K_train : array, shape (m, m)
            Quantum kernel matrix
        y : array, shape (m,)
            Labels {+1, -1}
        """
        m = K_train.shape[0]
        self.K_train = K_train.copy()

        # Enforce PSD: add jitter to diagonal
        self.K_train += self.jitter * np.eye(m)

        # Add regularization term: K + (1/γ)I
        reg_matrix = self.K_train + (1.0 / self.gamma) * np.eye(m)

        # Assemble augmented matrix A and vector v
        # A = [ 0      y^T  ]
        #     [ y   K + (1/γ)I ]
        A = np.zeros((m + 1, m + 1))
        A[0, 1:] = y
        A[1:, 0] = y
        A[1:, 1:] = reg_matrix

        v = np.zeros(m + 1)
        v[1:] = 1.0

        # Check conditioning
        cond_num = np.linalg.cond(A)
        print(f"Condition number of system: {cond_num:.2e}")
        if cond_num > 1e12:
            print("Warning: system is ill-conditioned (cond > 1e12)")

        # Solve with numpy.linalg.solve (LU decomposition)
        try:
            z = solve(A, v)
        except LinAlgError:
            print("Direct solve failed; using SVD pseudoinverse...")
            z = np.linalg.pinv(A) @ v

        # Extract b and α
        self.b = z[0]
        self.alpha = z[1:]

        return self

    def predict(self, K_test):
        """
        Predict labels for test set using trained LS-SVM.

        Decision function: f(x) = α^T K_test + b
        Prediction: sign(f(x))

        Parameters:
        -----------
        K_test : array, shape (m_train, m_test)
            Kernel matrix between training and test sets

        Returns:
        --------
        predictions : array, shape (m_test,)
            Labels {+1, -1}
        """
        if self.alpha is None:
            raise RuntimeError("Model not fitted. Call fit() first.")

        # Compute decision function
        f_x = self.alpha @ K_test + self.b

        # Sign function (ties broken to +1)
        predictions = np.sign(f_x)
        predictions[predictions == 0] = 1  # Tie-breaking

        return predictions

    def compute_metrics(self, y_true, y_pred):
        """Compute classification metrics."""
        acc = accuracy_score(y_true, y_pred)
        prec = precision_score(y_true, y_pred, pos_label=1, zero_division=0)
        rec = recall_score(y_true, y_pred, pos_label=1, zero_division=0)
        f1 = f1_score(y_true, y_pred, pos_label=1, zero_division=0)

        return {"accuracy": acc, "precision": prec, "recall": rec, "f1": f1}


def scale_features_to_quantum(X, feature_range=(0, np.pi)):
    """
    Scale features for quantum angle encoding.

    Maps [x_min, x_max] → [feature_range[0], feature_range[1]]

    Parameters:
    -----------
    X : array, shape (m, d)
        Feature matrix
    feature_range : tuple
        Target range (default [0, π])

    Returns:
    --------
    X_scaled : array, shape (m, d)
        Scaled features
    scale_params : dict
        Dictionary with 'min', 'max' per feature for later use
    """
    min_val = feature_range[0]
    max_val = feature_range[1]

    scale_params = {}
    X_scaled = X.copy()

    for j in range(X.shape[1]):
        x_min = X[:, j].min()
        x_max = X[:, j].max()

        if x_max == x_min:
            X_scaled[:, j] = (min_val + max_val) / 2.0
        else:
            X_scaled[:, j] = min_val + (X[:, j] - x_min) / (x_max - x_min) * (
                max_val - min_val
            )

        scale_params[f"feature_{j}"] = {"min": x_min, "max": x_max}

    return X_scaled, scale_params


def apply_quantum_scaling(X, scale_params, feature_range=(0, np.pi)):
    """
    Apply saved scaling to new data (e.g., test set).

    Parameters:
    -----------
    X : array, shape (m, d)
    scale_params : dict
        From scale_features_to_quantum()
    feature_range : tuple

    Returns:
    --------
    X_scaled : array, shape (m, d)
    """
    min_val = feature_range[0]
    max_val = feature_range[1]

    X_scaled = X.copy()

    for j in range(X.shape[1]):
        x_min = scale_params[f"feature_{j}"]["min"]
        x_max = scale_params[f"feature_{j}"]["max"]

        if x_max == x_min:
            X_scaled[:, j] = (min_val + max_val) / 2.0
        else:
            X_scaled[:, j] = min_val + (X[:, j] - x_min) / (x_max - x_min) * (
                max_val - min_val
            )

    return X_scaled
