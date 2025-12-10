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

    def __init__(
        self,
        n_qubits,
        n_layers=1,
        device_name="default.qubit",
        shots=None,
        encoding="ry",
    ):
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
        encoding : str
            Encoding type: 'ry' (default) or 'xyz' (RX+RY+RZ)
        """
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        self.shots = shots
        self.device_name = device_name
        self.encoding = encoding
        # Lazy device initialization (only create when needed)
        self._device = None

    @property
    def device(self):
        """Lazy device initialization."""
        if self._device is None:
            self._device = qml.device(
                self.device_name, wires=self.n_qubits, shots=self.shots
            )
        return self._device

    def _build_feature_circuit(self, x):
        """
        Build quantum feature circuit with angle encoding + entangling layers.
        Circuit: [rotations -> CNOT chain] repeated L times

        Parameters:
        -----------
        x : array, shape (n_qubits,)
            Scaled feature vector in [0, π]
        """
        if self.encoding == "xyz":
            # Enhanced encoding: RX + RY + RZ for each qubit
            for j in range(self.n_qubits):
                qml.RX(x[j], wires=j)
                qml.RY(x[j], wires=j)
                qml.RZ(x[j], wires=j)
        else:
            # Standard RY encoding
            for j in range(self.n_qubits):
                qml.RY(x[j], wires=j)

        # Entangling layers
        for _ in range(self.n_layers):
            for j in range(self.n_qubits - 1):
                qml.CNOT(wires=[j, j + 1])

    def _fidelity_circuit(self, x1, x2):
        """Fidelity circuit: U†(x1) U(x2) |0⟩ measurement."""
        self._build_feature_circuit(x2)
        qml.adjoint(self._build_feature_circuit)(x1)
        # Measure probability of |0...0⟩ state
        return qml.probs(wires=range(self.n_qubits))

    def kernel_entry(self, x1, x2):
        """
        Compute single kernel entry K(x1, x2).
        Fidelity kernel: K(x1,x2) = |⟨φ(x1)|φ(x2)⟩|²

        For statevector (exact), this computes inner product squared.
        """
        # Create qnode with lazy device initialization
        qnode = qml.QNode(self._fidelity_circuit, self.device)
        probs = qnode(x1, x2)

        # Probability of |0...0⟩ is the fidelity squared
        k_val = probs[0]  # First element is |0...0⟩ state
        return np.real(np.clip(k_val, 0.0, 1.0))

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

    def __init__(self, gamma=1.0, jitter=1e-8, use_label_weights=True):
        """
        Parameters:
        -----------
        gamma : float
            Regularization parameter γ (controls margin-error tradeoff)
        jitter : float
            Numerical stability jitter added to diagonal
        use_label_weights : bool
            If True, multiply alpha by labels in decision function (standard SVM)
            If False, use alpha directly (original LS-SVM, causes prediction bias)
        """
        self.gamma = gamma
        self.jitter = jitter
        self.use_label_weights = use_label_weights
        self.alpha = None
        self.b = None
        self.X_train = None
        self.y_train = None

    def fit(self, K, y):
        """
        Solve LS-SVM using dual formulation.

        Augmented linear system:
        [0      y^T       ] [b  ]   [0]
        [y   Ω+γ^(-1)I    ] [α  ] = [1]

        Where Ω_ij = y_i * y_j * K_ij

        Parameters:
        -----------
        K : array, shape (m, m)
            Kernel matrix
        y : array, shape (m,)
            Labels {-1, +1}

        Returns:
        --------
        self
        """
        m = K.shape[0]
        y = y.reshape(-1, 1)

        # Store training labels for use in prediction
        self.y_train = y.ravel()

        # Construct Omega matrix: Omega_ij = y_i * y_j * K_ij
        # This is crucial for the classification formulation
        Omega = K * (y @ y.T)

        # Build augmented matrix
        A = np.zeros((m + 1, m + 1))
        A[0, 1:] = y.ravel()
        A[1:, 0] = y.ravel()
        A[1:, 1:] = Omega + np.eye(m) / self.gamma + self.jitter * np.eye(m)

        # Build RHS
        rhs = np.zeros(m + 1)
        rhs[1:] = 1.0

        # Solve
        try:
            solution = solve(A, rhs, assume_a="sym")
            self.b = solution[0]
            self.alpha = solution[1:]
        except LinAlgError as e:
            print(f"Linear algebra error: {e}")
            print(f"Condition number: {np.linalg.cond(A)}")
            raise

        return self

    def predict(self, K_test):
        """
        Predict labels using decision function.

        f(x) = Σ α_i * y_i * K(x_i, x) + b  (if use_label_weights=True)
        f(x) = Σ α_i * K(x_i, x) + b         (if use_label_weights=False)

        Parameters:
        -----------
        K_test : array, shape (m_train, m_test)
            Kernel matrix between train and test

        Returns:
        --------
        y_pred : array, shape (m_test,)
            Predicted labels {-1, +1}
        """
        if self.use_label_weights:
            # Standard SVM formulation: multiply alpha by training labels
            alpha_weighted = self.alpha * self.y_train
            decision = K_test.T @ alpha_weighted + self.b
        else:
            # Original LS-SVM (can cause prediction bias)
            decision = K_test.T @ self.alpha + self.b

        # Sign gives prediction
        return np.sign(decision).astype(int)

    def compute_metrics(self, y_true, y_pred):
        """Compute classification metrics."""
        return {
            "accuracy": accuracy_score(y_true, y_pred),
            "precision": precision_score(y_true, y_pred, pos_label=1, zero_division=0),
            "recall": recall_score(y_true, y_pred, pos_label=1, zero_division=0),
            "f1": f1_score(y_true, y_pred, pos_label=1, zero_division=0),
        }


def scale_features_to_quantum(X):
    """
    Scale features to quantum-compatible range [0, π].

    Parameters:
    -----------
    X : array, shape (m, n)
        Feature matrix

    Returns:
    --------
    X_scaled : array, shape (m, n)
        Features scaled to [0, π]
    scaler_params : dict
        Scaling parameters for test data
    """
    X_min = X.min(axis=0)
    X_max = X.max(axis=0)

    # Avoid division by zero
    X_range = X_max - X_min
    X_range[X_range == 0] = 1.0

    X_scaled = (X - X_min) / X_range * np.pi

    return X_scaled, {"min": X_min, "max": X_max}


def apply_quantum_scaling(X, scaler_params):
    """
    Apply quantum scaling to new data using existing parameters.

    Parameters:
    -----------
    X : array, shape (m, n)
        Feature matrix
    scaler_params : dict
        Scaling parameters from training data

    Returns:
    --------
    X_scaled : array, shape (m, n)
        Features scaled to [0, π]
    """
    X_min = scaler_params["min"]
    X_max = scaler_params["max"]
    X_range = X_max - X_min
    X_range[X_range == 0] = 1.0

    X_scaled = (X - X_min) / X_range * np.pi
    # Clip to [0, π] in case test data is outside training range
    X_scaled = np.clip(X_scaled, 0, np.pi)

    return X_scaled
