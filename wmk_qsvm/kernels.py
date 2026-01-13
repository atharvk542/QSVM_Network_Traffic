"""
Quantum Kernel Implementations using Qulacs (fastest) with PennyLane fallback.

This module provides four quantum kernel types:
1. Shallow ZZ Feature Map - Low-depth pairwise correlations
2. Data Re-uploading Feature Map - Higher expressivity
3. Sparse Entanglement Map - Correlation-based connectivity
4. Randomized Parameterized Map - Kernel diversity

All kernels use statevector simulation for exact kernel computation.
"""

import numpy as np
from typing import List, Tuple, Optional, Callable, Dict, Any
from dataclasses import dataclass
import warnings

# Try to import qulacs (fastest), fall back to pennylane
try:
    from qulacs import QuantumState, QuantumCircuit
    from qulacs.gate import RY, RZ, CZ, CNOT

    BACKEND = "qulacs"
except ImportError:
    BACKEND = "pennylane"
    warnings.warn(
        "Qulacs not found, using PennyLane (slower). Install qulacs for best performance."
    )

if BACKEND == "pennylane":
    import pennylane as qml


@dataclass
class KernelConfig:
    """Configuration for a quantum kernel."""

    name: str
    n_qubits: int
    kernel_type: str
    params: Dict[str, Any]


class QuantumKernel:
    """Base class for quantum kernels."""

    def __init__(self, n_qubits: int, name: str = "base"):
        self.n_qubits = n_qubits
        self.name = name
        self._kernel_cache = {}

    def compute_kernel_entry(self, x1: np.ndarray, x2: np.ndarray) -> float:
        """Compute kernel value between two samples."""
        raise NotImplementedError

    def compute_kernel_matrix(
        self, X1: np.ndarray, X2: np.ndarray = None, verbose: bool = False
    ) -> np.ndarray:
        """
        Compute full kernel matrix.

        Args:
            X1: First set of samples (N1 x D)
            X2: Second set of samples (N2 x D), if None uses X1
            verbose: Print progress

        Returns:
            Kernel matrix (N1 x N2)
        """
        if X2 is None:
            X2 = X1
            symmetric = True
        else:
            symmetric = False

        N1, N2 = len(X1), len(X2)
        K = np.zeros((N1, N2), dtype=np.float64)

        total = N1 * N2 if not symmetric else N1 * (N1 + 1) // 2
        count = 0

        for i in range(N1):
            j_start = i if symmetric else 0
            for j in range(j_start, N2):
                K[i, j] = self.compute_kernel_entry(X1[i], X2[j])
                if symmetric and i != j:
                    K[j, i] = K[i, j]
                count += 1

                if verbose and count % 1000 == 0:
                    print(
                        f"  {self.name}: {count}/{total} ({100 * count / total:.1f}%)"
                    )

        # Ensure diagonal is exactly 1.0 for symmetric case
        if symmetric:
            np.fill_diagonal(K, 1.0)

        return K

    def normalize_kernel_matrix(self, K: np.ndarray) -> np.ndarray:
        """Normalize kernel matrix by mean diagonal."""
        diag_mean = np.mean(np.diag(K))
        if diag_mean > 1e-10:
            return K / diag_mean
        return K


class QulacsKernel(QuantumKernel):
    """Base quantum kernel using Qulacs backend."""

    def __init__(self, n_qubits: int, name: str = "qulacs"):
        super().__init__(n_qubits, name)

    def _create_feature_map_circuit(self, x: np.ndarray) -> QuantumCircuit:
        """Create the quantum circuit for feature map. Override in subclasses."""
        raise NotImplementedError

    def compute_kernel_entry(self, x1: np.ndarray, x2: np.ndarray) -> float:
        """Compute kernel using statevector overlap."""
        # Create states
        state1 = QuantumState(self.n_qubits)
        state2 = QuantumState(self.n_qubits)

        # Apply feature maps
        circuit1 = self._create_feature_map_circuit(x1)
        circuit2 = self._create_feature_map_circuit(x2)

        circuit1.update_quantum_state(state1)
        circuit2.update_quantum_state(state2)

        # Compute overlap
        overlap = state1.get_vector().conj() @ state2.get_vector()
        return np.abs(overlap) ** 2


class PennyLaneKernel(QuantumKernel):
    """Base quantum kernel using PennyLane backend."""

    def __init__(self, n_qubits: int, name: str = "pennylane"):
        super().__init__(n_qubits, name)
        self.dev = qml.device("default.qubit", wires=n_qubits)
        self._kernel_circuit = None

    def _feature_map(self, x: np.ndarray):
        """Apply feature map to circuit. Override in subclasses."""
        raise NotImplementedError

    def compute_kernel_entry(self, x1: np.ndarray, x2: np.ndarray) -> float:
        """Compute kernel using projector-based approach."""

        @qml.qnode(self.dev)
        def kernel_circuit(x1, x2):
            self._feature_map(x1)
            qml.adjoint(lambda: self._feature_map(x2))()
            return qml.probs(wires=range(self.n_qubits))

        probs = kernel_circuit(x1, x2)
        return float(probs[0])  # Probability of |0...0>


# =============================================================================
# KERNEL 1: SHALLOW ZZ FEATURE MAP
# =============================================================================


class ShallowZZKernelQulacs(QulacsKernel):
    """
    Shallow ZZ Feature Map - Low-depth pairwise correlations.

    Circuit:
        Layer 1: RY(π * x_i) on each qubit
        Layer 2: CZ between adjacent qubits
        Layer 3: RY(π * x_i) on each qubit
    """

    def __init__(self, n_qubits: int):
        super().__init__(n_qubits, "shallow_zz")

    def _create_feature_map_circuit(self, x: np.ndarray) -> QuantumCircuit:
        circuit = QuantumCircuit(self.n_qubits)

        # Layer 1: RY rotations
        for i in range(self.n_qubits):
            circuit.add_gate(RY(i, np.pi * x[i]))

        # Layer 2: Adjacent CZ gates
        for i in range(self.n_qubits - 1):
            circuit.add_gate(CZ(i, i + 1))

        # Layer 3: RY rotations
        for i in range(self.n_qubits):
            circuit.add_gate(RY(i, np.pi * x[i]))

        return circuit


class ShallowZZKernelPennyLane(PennyLaneKernel):
    """Shallow ZZ Feature Map using PennyLane."""

    def __init__(self, n_qubits: int):
        super().__init__(n_qubits, "shallow_zz")

    def _feature_map(self, x: np.ndarray):
        # Layer 1: RY rotations
        for i in range(self.n_qubits):
            qml.RY(np.pi * x[i], wires=i)

        # Layer 2: Adjacent CZ gates
        for i in range(self.n_qubits - 1):
            qml.CZ(wires=[i, i + 1])

        # Layer 3: RY rotations
        for i in range(self.n_qubits):
            qml.RY(np.pi * x[i], wires=i)


# =============================================================================
# KERNEL 2: DATA RE-UPLOADING FEATURE MAP
# =============================================================================


class DataReuploadingKernelQulacs(QulacsKernel):
    """
    Data Re-uploading Feature Map - Higher expressivity.

    Circuit (for each layer l in 1..L):
        RY(π * x_i), RZ(π * x_i) on each qubit
        Ring CZ entanglement
    """

    def __init__(self, n_qubits: int, n_layers: int = 2):
        super().__init__(n_qubits, "data_reuploading")
        self.n_layers = n_layers

    def _create_feature_map_circuit(self, x: np.ndarray) -> QuantumCircuit:
        circuit = QuantumCircuit(self.n_qubits)

        for _ in range(self.n_layers):
            # RY, RZ rotations
            for i in range(self.n_qubits):
                circuit.add_gate(RY(i, np.pi * x[i]))
                circuit.add_gate(RZ(i, np.pi * x[i]))

            # Ring entanglement
            for i in range(self.n_qubits):
                j = (i + 1) % self.n_qubits
                circuit.add_gate(CZ(i, j))

        return circuit


class DataReuploadingKernelPennyLane(PennyLaneKernel):
    """Data Re-uploading Feature Map using PennyLane."""

    def __init__(self, n_qubits: int, n_layers: int = 2):
        super().__init__(n_qubits, "data_reuploading")
        self.n_layers = n_layers

    def _feature_map(self, x: np.ndarray):
        for _ in range(self.n_layers):
            # RY, RZ rotations
            for i in range(self.n_qubits):
                qml.RY(np.pi * x[i], wires=i)
                qml.RZ(np.pi * x[i], wires=i)

            # Ring entanglement
            for i in range(self.n_qubits):
                j = (i + 1) % self.n_qubits
                qml.CZ(wires=[i, j])


# =============================================================================
# KERNEL 3: SPARSE ENTANGLEMENT MAP
# =============================================================================


class SparseEntanglementKernelQulacs(QulacsKernel):
    """
    Sparse Entanglement Map - Correlation-based connectivity.

    Only entangles qubit pairs with highest feature correlations.
    """

    def __init__(self, n_qubits: int, entanglement_pairs: List[Tuple[int, int]] = None):
        super().__init__(n_qubits, "sparse_entanglement")
        self.entanglement_pairs = entanglement_pairs or []

    def set_entanglement_pairs(self, pairs: List[Tuple[int, int]]):
        """Set which qubit pairs to entangle."""
        self.entanglement_pairs = pairs

    def _create_feature_map_circuit(self, x: np.ndarray) -> QuantumCircuit:
        circuit = QuantumCircuit(self.n_qubits)

        # RY rotations
        for i in range(self.n_qubits):
            circuit.add_gate(RY(i, np.pi * x[i]))

        # Sparse entanglement based on correlations
        for i, j in self.entanglement_pairs:
            if i < self.n_qubits and j < self.n_qubits:
                circuit.add_gate(CZ(i, j))

        return circuit


class SparseEntanglementKernelPennyLane(PennyLaneKernel):
    """Sparse Entanglement Map using PennyLane."""

    def __init__(self, n_qubits: int, entanglement_pairs: List[Tuple[int, int]] = None):
        super().__init__(n_qubits, "sparse_entanglement")
        self.entanglement_pairs = entanglement_pairs or []

    def set_entanglement_pairs(self, pairs: List[Tuple[int, int]]):
        """Set which qubit pairs to entangle."""
        self.entanglement_pairs = pairs

    def _feature_map(self, x: np.ndarray):
        # RY rotations
        for i in range(self.n_qubits):
            qml.RY(np.pi * x[i], wires=i)

        # Sparse entanglement
        for i, j in self.entanglement_pairs:
            if i < self.n_qubits and j < self.n_qubits:
                qml.CZ(wires=[i, j])


# =============================================================================
# KERNEL 4: RANDOMIZED PARAMETERIZED MAP
# =============================================================================


class RandomizedKernelQulacs(QulacsKernel):
    """
    Randomized Parameterized Map - Kernel diversity.

    Uses fixed random rotation angles to provide diversity.
    """

    def __init__(self, n_qubits: int, seed: int = 42, sparsity: float = 0.5):
        super().__init__(n_qubits, "randomized")
        self.seed = seed
        self.sparsity = sparsity
        self._initialize_random_params()

    def _initialize_random_params(self):
        """Initialize random but fixed parameters."""
        rng = np.random.RandomState(self.seed)
        self.alpha = rng.uniform(0, 2 * np.pi, self.n_qubits)

        # Random sparse entanglement pattern
        all_pairs = [
            (i, j) for i in range(self.n_qubits) for j in range(i + 1, self.n_qubits)
        ]
        n_pairs = max(1, int(len(all_pairs) * self.sparsity))
        pair_indices = rng.choice(len(all_pairs), size=n_pairs, replace=False)
        self.entanglement_pairs = [all_pairs[i] for i in pair_indices]

    def _create_feature_map_circuit(self, x: np.ndarray) -> QuantumCircuit:
        circuit = QuantumCircuit(self.n_qubits)

        # Random scaled RY rotations
        for i in range(self.n_qubits):
            circuit.add_gate(RY(i, self.alpha[i] * x[i]))

        # Random sparse entanglement
        for i, j in self.entanglement_pairs:
            circuit.add_gate(CZ(i, j))

        return circuit


class RandomizedKernelPennyLane(PennyLaneKernel):
    """Randomized Parameterized Map using PennyLane."""

    def __init__(self, n_qubits: int, seed: int = 42, sparsity: float = 0.5):
        super().__init__(n_qubits, "randomized")
        self.seed = seed
        self.sparsity = sparsity
        self._initialize_random_params()

    def _initialize_random_params(self):
        """Initialize random but fixed parameters."""
        rng = np.random.RandomState(self.seed)
        self.alpha = rng.uniform(0, 2 * np.pi, self.n_qubits)

        all_pairs = [
            (i, j) for i in range(self.n_qubits) for j in range(i + 1, self.n_qubits)
        ]
        n_pairs = max(1, int(len(all_pairs) * self.sparsity))
        pair_indices = rng.choice(len(all_pairs), size=n_pairs, replace=False)
        self.entanglement_pairs = [all_pairs[i] for i in pair_indices]

    def _feature_map(self, x: np.ndarray):
        # Random scaled RY rotations
        for i in range(self.n_qubits):
            qml.RY(self.alpha[i] * x[i], wires=i)

        # Random sparse entanglement
        for i, j in self.entanglement_pairs:
            qml.CZ(wires=[i, j])


# =============================================================================
# KERNEL MANAGER
# =============================================================================


def create_kernel(kernel_type: str, n_qubits: int, **kwargs) -> QuantumKernel:
    """
    Factory function to create a quantum kernel.

    Args:
        kernel_type: One of 'zz', 'data_reuploading', 'sparse', 'randomized'
        n_qubits: Number of qubits
        **kwargs: Additional kernel-specific parameters

    Returns:
        QuantumKernel instance
    """
    if BACKEND == "qulacs":
        kernel_map = {
            "zz": ShallowZZKernelQulacs,
            "shallow_zz": ShallowZZKernelQulacs,
            "data_reuploading": DataReuploadingKernelQulacs,
            "reuploading": DataReuploadingKernelQulacs,
            "sparse": SparseEntanglementKernelQulacs,
            "sparse_entanglement": SparseEntanglementKernelQulacs,
            "randomized": RandomizedKernelQulacs,
            "random": RandomizedKernelQulacs,
        }
    else:
        kernel_map = {
            "zz": ShallowZZKernelPennyLane,
            "shallow_zz": ShallowZZKernelPennyLane,
            "data_reuploading": DataReuploadingKernelPennyLane,
            "reuploading": DataReuploadingKernelPennyLane,
            "sparse": SparseEntanglementKernelPennyLane,
            "sparse_entanglement": SparseEntanglementKernelPennyLane,
            "randomized": RandomizedKernelPennyLane,
            "random": RandomizedKernelPennyLane,
        }

    kernel_type_lower = kernel_type.lower()
    if kernel_type_lower not in kernel_map:
        raise ValueError(
            f"Unknown kernel type: {kernel_type}. Available: {list(kernel_map.keys())}"
        )

    return kernel_map[kernel_type_lower](n_qubits, **kwargs)


class QuantumKernelManager:
    """
    Manages multiple quantum kernels and their combination.

    This class handles:
    - Creating and storing multiple kernel instances
    - Computing kernel matrices for each kernel type
    - Combining kernels using learned weights
    - Caching computed kernel matrices
    """

    def __init__(
        self,
        n_qubits: int,
        kernel_types: List[str] = None,
        kernel_configs: Dict[str, dict] = None,
    ):
        """
        Initialize kernel manager.

        Args:
            n_qubits: Number of qubits (= number of features)
            kernel_types: List of kernel type names
            kernel_configs: Optional dict of {kernel_type: kwargs}
        """
        self.n_qubits = n_qubits
        self.kernel_types = kernel_types or ["zz", "data_reuploading", "sparse"]
        self.kernel_configs = kernel_configs or {}

        self.kernels: Dict[str, QuantumKernel] = {}
        self.kernel_matrices: Dict[str, np.ndarray] = {}
        self.kernel_matrices_test: Dict[str, np.ndarray] = {}

        self._create_kernels()

    def _create_kernels(self):
        """Create kernel instances for each type."""
        for ktype in self.kernel_types:
            kwargs = self.kernel_configs.get(ktype, {})
            self.kernels[ktype] = create_kernel(ktype, self.n_qubits, **kwargs)

    def set_sparse_entanglement_pairs(self, X_train: np.ndarray, n_pairs: int = None):
        """
        Compute feature correlations and set entanglement pairs for sparse kernel.

        Args:
            X_train: Training data to compute correlations
            n_pairs: Number of top correlated pairs to use
        """
        if "sparse" not in self.kernels and "sparse_entanglement" not in self.kernels:
            return

        # Compute correlation matrix
        corr_matrix = np.corrcoef(X_train.T)
        np.fill_diagonal(corr_matrix, 0)  # Ignore self-correlation

        # Get top correlated pairs
        n_pairs = n_pairs or max(self.n_qubits, self.n_qubits * 2)

        pairs = []
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                pairs.append((i, j, abs(corr_matrix[i, j])))

        pairs.sort(key=lambda x: x[2], reverse=True)
        top_pairs = [(p[0], p[1]) for p in pairs[:n_pairs]]

        # Set pairs on sparse kernel
        kernel_key = "sparse" if "sparse" in self.kernels else "sparse_entanglement"
        self.kernels[kernel_key].set_entanglement_pairs(top_pairs)

    def compute_all_kernel_matrices(
        self, X_train: np.ndarray, verbose: bool = True
    ) -> Dict[str, np.ndarray]:
        """
        Compute kernel matrices for all kernel types on training data.

        Args:
            X_train: Training data (N x D)
            verbose: Print progress

        Returns:
            Dictionary of kernel matrices
        """
        if verbose:
            print(f"Computing kernel matrices for {len(self.kernels)} kernels...")
            print(f"Backend: {BACKEND}")

        for ktype, kernel in self.kernels.items():
            if verbose:
                print(f"\n  Computing {ktype} kernel ({X_train.shape[0]} samples)...")

            K = kernel.compute_kernel_matrix(X_train, verbose=verbose)
            K = kernel.normalize_kernel_matrix(K)
            self.kernel_matrices[ktype] = K

            if verbose:
                print(
                    f"  {ktype} kernel: shape={K.shape}, "
                    f"diag_mean={np.mean(np.diag(K)):.4f}"
                )

        return self.kernel_matrices

    def compute_test_kernel_matrices(
        self, X_train: np.ndarray, X_test: np.ndarray, verbose: bool = True
    ) -> Dict[str, np.ndarray]:
        """
        Compute kernel matrices between test and training data.

        Args:
            X_train: Training data (N_train x D)
            X_test: Test data (N_test x D)
            verbose: Print progress

        Returns:
            Dictionary of test kernel matrices (N_test x N_train)
        """
        if verbose:
            print(f"\nComputing test kernel matrices...")

        for ktype, kernel in self.kernels.items():
            if verbose:
                print(f"  Computing {ktype} test kernel...")

            K_test = kernel.compute_kernel_matrix(X_test, X_train, verbose=False)

            # Normalize using training kernel diagonal mean
            if ktype in self.kernel_matrices:
                diag_mean = np.mean(np.diag(self.kernel_matrices[ktype]))
                if diag_mean > 1e-10:
                    K_test = K_test / diag_mean

            self.kernel_matrices_test[ktype] = K_test

        return self.kernel_matrices_test

    def combine_kernels(
        self, weights: np.ndarray, use_test: bool = False
    ) -> np.ndarray:
        """
        Combine kernels using weighted sum.

        Args:
            weights: Kernel weights (must sum to 1)
            use_test: If True, combine test kernels

        Returns:
            Combined kernel matrix
        """
        matrices = self.kernel_matrices_test if use_test else self.kernel_matrices

        if len(matrices) == 0:
            raise ValueError("No kernel matrices computed yet")

        # Normalize weights to sum to 1
        weights = np.asarray(weights)
        weights = weights / weights.sum()

        K_combined = None
        for i, ktype in enumerate(self.kernel_types):
            if ktype in matrices:
                K_i = matrices[ktype] * weights[i]
                if K_combined is None:
                    K_combined = K_i
                else:
                    K_combined = K_combined + K_i

        return K_combined

    def get_kernel_names(self) -> List[str]:
        """Get list of kernel type names."""
        return list(self.kernel_types)

    def get_n_kernels(self) -> int:
        """Get number of kernels."""
        return len(self.kernels)


def get_backend_info() -> dict:
    """Return information about the active quantum backend."""
    return {
        "backend": BACKEND,
        "qulacs_available": BACKEND == "qulacs",
        "pennylane_available": True,  # Always available as fallback
    }
