"""
Quantum Kernel Implementations using Qulacs (fastest) with PennyLane fallback.

ENHANCED VERSION with:
1. Parameterized trainable angles per kernel
2. Configurable circuit depth and entanglement patterns
3. Parameter optimization support (CMA-ES compatible)

This module provides six quantum kernel types:
1. Shallow ZZ Feature Map - Low-depth pairwise correlations
2. Data Re-uploading Feature Map - Higher expressivity with configurable depth
3. Sparse Entanglement Map - Correlation-based connectivity
4. Randomized Parameterized Map - Kernel diversity
5. IQP Feature Map - High expressivity with ZZ interactions
6. Hardware-Efficient Ansatz - NISQ-friendly

All kernels use statevector simulation for exact kernel computation.
"""

import numpy as np
from typing import List, Tuple, Optional, Callable, Dict, Any
from dataclasses import dataclass, field
import warnings

# Try to import qulacs (fastest), fall back to pennylane
try:
    from qulacs import QuantumState, QuantumCircuit
    from qulacs.gate import RY, RZ, RX, CZ, CNOT, H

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
    n_layers: int = 2
    entanglement_pattern: str = "ring"  # 'ring', 'full', 'linear', 'sparse'
    use_trainable_params: bool = True
    params: Dict[str, Any] = field(default_factory=dict)


class QuantumKernel:
    """
    Base class for quantum kernels with trainable parameters.
    
    Enhanced Features:
    - Trainable rotation angles (theta parameters)
    - Configurable circuit depth (n_layers)
    - Multiple entanglement patterns
    - Parameter optimization support
    """

    def __init__(
        self,
        n_qubits: int,
        name: str = "base",
        n_layers: int = 2,
        use_trainable_params: bool = True,
        entanglement_pattern: str = "ring",
        random_state: int = 42,
    ):
        self.n_qubits = n_qubits
        self.name = name
        self.n_layers = n_layers
        self.use_trainable_params = use_trainable_params
        self.entanglement_pattern = entanglement_pattern
        self.random_state = random_state
        self._kernel_cache = {}
        self.custom_pairs = None
        
        # Initialize trainable parameters
        self._init_trainable_params()

    def _init_trainable_params(self):
        """Initialize trainable parameters for the kernel."""
        rng = np.random.RandomState(self.random_state)
        
        # Parameters per layer per qubit for RY and RZ gates
        # Shape: (n_layers, n_qubits, 2) for [RY_scale, RZ_scale]
        self.theta = rng.uniform(0.5, 1.5, (self.n_layers, self.n_qubits, 2))
        
        # Entanglement rotation parameters (for CRZ gates if used)
        n_entangle = self._count_entanglement_gates()
        self.phi = rng.uniform(0, np.pi, (self.n_layers, max(1, n_entangle)))
        
        # Store initial params for reset
        self.theta_init = self.theta.copy()
        self.phi_init = self.phi.copy()

    def _count_entanglement_gates(self) -> int:
        """Count number of entanglement gates based on pattern."""
        if self.entanglement_pattern == "full":
            return self.n_qubits * (self.n_qubits - 1) // 2
        elif self.entanglement_pattern == "ring":
            return self.n_qubits
        elif self.entanglement_pattern == "linear":
            return max(1, self.n_qubits - 1)
        else:  # sparse or custom
            if self.custom_pairs:
                return len(self.custom_pairs)
            return max(self.n_qubits, self.n_qubits * 2)

    def get_entanglement_pairs(self) -> List[Tuple[int, int]]:
        """Get qubit pairs to entangle based on pattern."""
        if self.entanglement_pattern == "full":
            return [(i, j) for i in range(self.n_qubits) for j in range(i + 1, self.n_qubits)]
        elif self.entanglement_pattern == "ring":
            return [(i, (i + 1) % self.n_qubits) for i in range(self.n_qubits)]
        elif self.entanglement_pattern == "linear":
            return [(i, i + 1) for i in range(self.n_qubits - 1)]
        else:
            # For sparse, use stored pairs or default to linear
            if self.custom_pairs:
                return self.custom_pairs
            return [(i, i + 1) for i in range(self.n_qubits - 1)]

    def set_entanglement_pairs(self, pairs: List[Tuple[int, int]]):
        """Set custom entanglement pairs."""
        self.custom_pairs = pairs
        self.entanglement_pattern = "sparse"
        # Reinitialize phi for new number of pairs
        rng = np.random.RandomState(self.random_state)
        self.phi = rng.uniform(0, np.pi, (self.n_layers, max(1, len(pairs))))

    def get_params(self) -> np.ndarray:
        """Get all trainable parameters as a flat vector."""
        return np.concatenate([self.theta.flatten(), self.phi.flatten()])

    def set_params(self, params: np.ndarray):
        """Set trainable parameters from a flat vector."""
        theta_size = self.theta.size
        self.theta = params[:theta_size].reshape(self.theta.shape)
        self.phi = params[theta_size:].reshape(self.phi.shape)

    def get_n_params(self) -> int:
        """Get total number of trainable parameters."""
        return self.theta.size + self.phi.size

    def reset_params(self):
        """Reset parameters to initial values."""
        self.theta = self.theta_init.copy()
        self.phi = self.phi_init.copy()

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
    """Base quantum kernel using Qulacs backend with trainable parameters."""

    def __init__(
        self,
        n_qubits: int,
        name: str = "qulacs",
        n_layers: int = 2,
        use_trainable_params: bool = True,
        entanglement_pattern: str = "ring",
        random_state: int = 42,
    ):
        super().__init__(
            n_qubits, name, n_layers, use_trainable_params, entanglement_pattern, random_state
        )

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
    """Base quantum kernel using PennyLane backend with trainable parameters."""

    def __init__(
        self,
        n_qubits: int,
        name: str = "pennylane",
        n_layers: int = 2,
        use_trainable_params: bool = True,
        entanglement_pattern: str = "ring",
        random_state: int = 42,
    ):
        super().__init__(
            n_qubits, name, n_layers, use_trainable_params, entanglement_pattern, random_state
        )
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
# KERNEL 1: SHALLOW ZZ FEATURE MAP (Parameterized)
# =============================================================================


class ShallowZZKernelQulacs(QulacsKernel):
    """
    Shallow ZZ Feature Map with trainable parameters.

    Circuit:
        Layer 1: RY(θ * π * x_i) on each qubit
        Layer 2: CZ between pairs based on entanglement pattern
        Layer 3: RY(θ * π * x_i) on each qubit
        
    Trainable: θ scaling factors for each rotation
    """

    def __init__(
        self,
        n_qubits: int,
        n_layers: int = 1,
        use_trainable_params: bool = True,
        entanglement_pattern: str = "linear",
        random_state: int = 42,
    ):
        super().__init__(
            n_qubits,
            "shallow_zz",
            n_layers,
            use_trainable_params,
            entanglement_pattern,
            random_state,
        )

    def _create_feature_map_circuit(self, x: np.ndarray) -> QuantumCircuit:
        circuit = QuantumCircuit(self.n_qubits)
        pairs = self.get_entanglement_pairs()

        for layer in range(self.n_layers):
            # RY rotations with trainable scaling
            for i in range(self.n_qubits):
                if self.use_trainable_params:
                    angle = self.theta[layer, i, 0] * np.pi * x[i]
                else:
                    angle = np.pi * x[i]
                circuit.add_gate(RY(i, angle))

            # Entanglement layer
            for idx, (i, j) in enumerate(pairs):
                if i < self.n_qubits and j < self.n_qubits:
                    circuit.add_gate(CZ(i, j))

            # Second RY rotation (data re-encoding within layer)
            for i in range(self.n_qubits):
                if self.use_trainable_params:
                    angle = self.theta[layer, i, 1] * np.pi * x[i]
                else:
                    angle = np.pi * x[i]
                circuit.add_gate(RY(i, angle))

        return circuit


class ShallowZZKernelPennyLane(PennyLaneKernel):
    """Shallow ZZ Feature Map using PennyLane with trainable params."""

    def __init__(
        self,
        n_qubits: int,
        n_layers: int = 1,
        use_trainable_params: bool = True,
        entanglement_pattern: str = "linear",
        random_state: int = 42,
    ):
        super().__init__(
            n_qubits,
            "shallow_zz",
            n_layers,
            use_trainable_params,
            entanglement_pattern,
            random_state,
        )

    def _feature_map(self, x: np.ndarray):
        pairs = self.get_entanglement_pairs()
        
        for layer in range(self.n_layers):
            # RY rotations
            for i in range(self.n_qubits):
                if self.use_trainable_params:
                    angle = self.theta[layer, i, 0] * np.pi * x[i]
                else:
                    angle = np.pi * x[i]
                qml.RY(angle, wires=i)

            # Entanglement
            for i, j in pairs:
                if i < self.n_qubits and j < self.n_qubits:
                    qml.CZ(wires=[i, j])

            # Second RY rotations
            for i in range(self.n_qubits):
                if self.use_trainable_params:
                    angle = self.theta[layer, i, 1] * np.pi * x[i]
                else:
                    angle = np.pi * x[i]
                qml.RY(angle, wires=i)

# =============================================================================
# KERNEL 2: DATA RE-UPLOADING FEATURE MAP (Parameterized)
# =============================================================================


class DataReuploadingKernelQulacs(QulacsKernel):
    """
    Data Re-uploading Feature Map with trainable parameters.

    Circuit (for each layer l in 1..L):
        RY(θ_l,i,0 * π * x_i), RZ(θ_l,i,1 * π * x_i) on each qubit
        Entanglement layer
        
    Trainable: θ scaling factors
    """

    def __init__(
        self,
        n_qubits: int,
        n_layers: int = 2,
        use_trainable_params: bool = True,
        entanglement_pattern: str = "ring",
        random_state: int = 42,
    ):
        super().__init__(
            n_qubits,
            "data_reuploading",
            n_layers,
            use_trainable_params,
            entanglement_pattern,
            random_state,
        )

    def _create_feature_map_circuit(self, x: np.ndarray) -> QuantumCircuit:
        circuit = QuantumCircuit(self.n_qubits)
        pairs = self.get_entanglement_pairs()

        for layer in range(self.n_layers):
            # RY, RZ rotations with trainable scaling
            for i in range(self.n_qubits):
                if self.use_trainable_params:
                    ry_angle = self.theta[layer, i, 0] * np.pi * x[i]
                    rz_angle = self.theta[layer, i, 1] * np.pi * x[i]
                else:
                    ry_angle = np.pi * x[i]
                    rz_angle = np.pi * x[i]
                circuit.add_gate(RY(i, ry_angle))
                circuit.add_gate(RZ(i, rz_angle))

            # Entanglement layer
            for idx, (i, j) in enumerate(pairs):
                if i < self.n_qubits and j < self.n_qubits:
                    circuit.add_gate(CZ(i, j))

        return circuit


class DataReuploadingKernelPennyLane(PennyLaneKernel):
    """Data Re-uploading Feature Map using PennyLane with trainable params."""

    def __init__(
        self,
        n_qubits: int,
        n_layers: int = 2,
        use_trainable_params: bool = True,
        entanglement_pattern: str = "ring",
        random_state: int = 42,
    ):
        super().__init__(
            n_qubits,
            "data_reuploading",
            n_layers,
            use_trainable_params,
            entanglement_pattern,
            random_state,
        )

    def _feature_map(self, x: np.ndarray):
        pairs = self.get_entanglement_pairs()
        
        for layer in range(self.n_layers):
            # RY, RZ rotations
            for i in range(self.n_qubits):
                if self.use_trainable_params:
                    ry_angle = self.theta[layer, i, 0] * np.pi * x[i]
                    rz_angle = self.theta[layer, i, 1] * np.pi * x[i]
                else:
                    ry_angle = np.pi * x[i]
                    rz_angle = np.pi * x[i]
                qml.RY(ry_angle, wires=i)
                qml.RZ(rz_angle, wires=i)

            # Entanglement
            for idx, (i, j) in enumerate(pairs):
                if i < self.n_qubits and j < self.n_qubits:
                    qml.CZ(wires=[i, j])


# =============================================================================
# KERNEL 3: SPARSE ENTANGLEMENT MAP (Parameterized)
# =============================================================================


class SparseEntanglementKernelQulacs(QulacsKernel):
    """
    Sparse Entanglement Map with trainable parameters.

    Only entangles qubit pairs with highest feature correlations.
    """

    def __init__(
        self,
        n_qubits: int,
        n_layers: int = 1,
        use_trainable_params: bool = True,
        entanglement_pairs: List[Tuple[int, int]] = None,
        random_state: int = 42,
    ):
        super().__init__(
            n_qubits,
            "sparse_entanglement",
            n_layers,
            use_trainable_params,
            "sparse",
            random_state,
        )
        if entanglement_pairs:
            self.set_entanglement_pairs(entanglement_pairs)

    def _create_feature_map_circuit(self, x: np.ndarray) -> QuantumCircuit:
        circuit = QuantumCircuit(self.n_qubits)
        pairs = self.get_entanglement_pairs()

        for layer in range(self.n_layers):
            # RY rotations with trainable scaling
            for i in range(self.n_qubits):
                if self.use_trainable_params:
                    angle = self.theta[layer, i, 0] * np.pi * x[i]
                else:
                    angle = np.pi * x[i]
                circuit.add_gate(RY(i, angle))

            # Sparse entanglement based on correlations
            for idx, (i, j) in enumerate(pairs):
                if i < self.n_qubits and j < self.n_qubits:
                    circuit.add_gate(CZ(i, j))

            # Second rotation layer
            for i in range(self.n_qubits):
                if self.use_trainable_params:
                    angle = self.theta[layer, i, 1] * np.pi * x[i]
                else:
                    angle = np.pi * x[i]
                circuit.add_gate(RZ(i, angle))

        return circuit


class SparseEntanglementKernelPennyLane(PennyLaneKernel):
    """Sparse Entanglement Map using PennyLane with trainable params."""

    def __init__(
        self,
        n_qubits: int,
        n_layers: int = 1,
        use_trainable_params: bool = True,
        entanglement_pairs: List[Tuple[int, int]] = None,
        random_state: int = 42,
    ):
        super().__init__(
            n_qubits,
            "sparse_entanglement",
            n_layers,
            use_trainable_params,
            "sparse",
            random_state,
        )
        if entanglement_pairs:
            self.set_entanglement_pairs(entanglement_pairs)

    def _feature_map(self, x: np.ndarray):
        pairs = self.get_entanglement_pairs()
        
        for layer in range(self.n_layers):
            # RY rotations
            for i in range(self.n_qubits):
                if self.use_trainable_params:
                    angle = self.theta[layer, i, 0] * np.pi * x[i]
                else:
                    angle = np.pi * x[i]
                qml.RY(angle, wires=i)

            # Sparse entanglement
            for i, j in pairs:
                if i < self.n_qubits and j < self.n_qubits:
                    qml.CZ(wires=[i, j])

            # RZ rotations
            for i in range(self.n_qubits):
                if self.use_trainable_params:
                    angle = self.theta[layer, i, 1] * np.pi * x[i]
                else:
                    angle = np.pi * x[i]
                qml.RZ(angle, wires=i)


# =============================================================================
# KERNEL 4: RANDOMIZED PARAMETERIZED MAP (Enhanced)
# =============================================================================


class RandomizedKernelQulacs(QulacsKernel):
    """
    Randomized Parameterized Map with trainable scaling.

    Uses random but fixed base rotation angles combined with trainable scaling.
    """

    def __init__(
        self,
        n_qubits: int,
        n_layers: int = 1,
        use_trainable_params: bool = True,
        seed: int = 42,
        sparsity: float = 0.5,
        random_state: int = 42,
    ):
        self.seed = seed
        self.sparsity = sparsity
        super().__init__(
            n_qubits,
            "randomized",
            n_layers,
            use_trainable_params,
            "sparse",
            random_state,
        )
        self._initialize_random_params()

    def _initialize_random_params(self):
        """Initialize random but fixed base parameters."""
        rng = np.random.RandomState(self.seed)
        self.alpha = rng.uniform(0.5, 2.0, self.n_qubits)
        self.beta = rng.uniform(0.5, 2.0, self.n_qubits)

        # Random sparse entanglement pattern
        all_pairs = [
            (i, j) for i in range(self.n_qubits) for j in range(i + 1, self.n_qubits)
        ]
        n_pairs = max(1, int(len(all_pairs) * self.sparsity))
        pair_indices = rng.choice(len(all_pairs), size=n_pairs, replace=False)
        self.custom_pairs = [all_pairs[i] for i in pair_indices]

    def _create_feature_map_circuit(self, x: np.ndarray) -> QuantumCircuit:
        circuit = QuantumCircuit(self.n_qubits)

        for layer in range(self.n_layers):
            # Random scaled RY rotations
            for i in range(self.n_qubits):
                if self.use_trainable_params:
                    angle = self.theta[layer, i, 0] * self.alpha[i] * x[i]
                else:
                    angle = self.alpha[i] * x[i]
                circuit.add_gate(RY(i, angle))

            # Random sparse entanglement
            for i, j in self.custom_pairs:
                if i < self.n_qubits and j < self.n_qubits:
                    circuit.add_gate(CZ(i, j))

            # Second rotation layer
            for i in range(self.n_qubits):
                if self.use_trainable_params:
                    angle = self.theta[layer, i, 1] * self.beta[i] * x[i]
                else:
                    angle = self.beta[i] * x[i]
                circuit.add_gate(RZ(i, angle))

        return circuit


class RandomizedKernelPennyLane(PennyLaneKernel):
    """Randomized Parameterized Map using PennyLane with trainable params."""

    def __init__(
        self,
        n_qubits: int,
        n_layers: int = 1,
        use_trainable_params: bool = True,
        seed: int = 42,
        sparsity: float = 0.5,
        random_state: int = 42,
    ):
        self.seed = seed
        self.sparsity = sparsity
        super().__init__(
            n_qubits,
            "randomized",
            n_layers,
            use_trainable_params,
            "sparse",
            random_state,
        )
        self._initialize_random_params()

    def _initialize_random_params(self):
        """Initialize random but fixed parameters."""
        rng = np.random.RandomState(self.seed)
        self.alpha = rng.uniform(0.5, 2.0, self.n_qubits)
        self.beta = rng.uniform(0.5, 2.0, self.n_qubits)

        all_pairs = [
            (i, j) for i in range(self.n_qubits) for j in range(i + 1, self.n_qubits)
        ]
        n_pairs = max(1, int(len(all_pairs) * self.sparsity))
        pair_indices = rng.choice(len(all_pairs), size=n_pairs, replace=False)
        self.custom_pairs = [all_pairs[i] for i in pair_indices]

    def _feature_map(self, x: np.ndarray):
        for layer in range(self.n_layers):
            # Random scaled RY rotations
            for i in range(self.n_qubits):
                if self.use_trainable_params:
                    angle = self.theta[layer, i, 0] * self.alpha[i] * x[i]
                else:
                    angle = self.alpha[i] * x[i]
                qml.RY(angle, wires=i)

            # Random sparse entanglement
            for i, j in self.custom_pairs:
                if i < self.n_qubits and j < self.n_qubits:
                    qml.CZ(wires=[i, j])

            # Second rotation layer
            for i in range(self.n_qubits):
                if self.use_trainable_params:
                    angle = self.theta[layer, i, 1] * self.beta[i] * x[i]
                else:
                    angle = self.beta[i] * x[i]
                qml.RZ(angle, wires=i)


# =============================================================================
# KERNEL 5: IQP (Instantaneous Quantum Polynomial) KERNEL
# =============================================================================


class IQPKernelQulacs(QulacsKernel):
    """
    IQP Feature Map - Diagonal gates with high expressivity.
    
    Good for capturing higher-order feature interactions.
    """

    def __init__(
        self,
        n_qubits: int,
        n_layers: int = 2,
        use_trainable_params: bool = True,
        entanglement_pattern: str = "full",
        random_state: int = 42,
    ):
        super().__init__(
            n_qubits,
            "iqp",
            n_layers,
            use_trainable_params,
            entanglement_pattern,
            random_state,
        )

    def _create_feature_map_circuit(self, x: np.ndarray) -> QuantumCircuit:
        circuit = QuantumCircuit(self.n_qubits)
        pairs = self.get_entanglement_pairs()

        for layer in range(self.n_layers):
            # Hadamard layer
            for i in range(self.n_qubits):
                circuit.add_gate(H(i))

            # Single-qubit Z rotations
            for i in range(self.n_qubits):
                if self.use_trainable_params:
                    angle = self.theta[layer, i, 0] * np.pi * x[i]
                else:
                    angle = np.pi * x[i]
                circuit.add_gate(RZ(i, angle))

            # Two-qubit ZZ rotations (via CNOT and RZ)
            for idx, (i, j) in enumerate(pairs):
                if i < self.n_qubits and j < self.n_qubits:
                    if self.use_trainable_params and idx < self.phi.shape[1]:
                        angle = self.phi[layer, idx] * x[i] * x[j]
                    else:
                        angle = np.pi * x[i] * x[j]
                    circuit.add_gate(CNOT(i, j))
                    circuit.add_gate(RZ(j, angle))
                    circuit.add_gate(CNOT(i, j))

        return circuit


class IQPKernelPennyLane(PennyLaneKernel):
    """IQP Feature Map using PennyLane."""

    def __init__(
        self,
        n_qubits: int,
        n_layers: int = 2,
        use_trainable_params: bool = True,
        entanglement_pattern: str = "full",
        random_state: int = 42,
    ):
        super().__init__(
            n_qubits,
            "iqp",
            n_layers,
            use_trainable_params,
            entanglement_pattern,
            random_state,
        )

    def _feature_map(self, x: np.ndarray):
        pairs = self.get_entanglement_pairs()
        
        for layer in range(self.n_layers):
            # Hadamard layer
            for i in range(self.n_qubits):
                qml.Hadamard(wires=i)

            # Single-qubit Z rotations
            for i in range(self.n_qubits):
                if self.use_trainable_params:
                    angle = self.theta[layer, i, 0] * np.pi * x[i]
                else:
                    angle = np.pi * x[i]
                qml.RZ(angle, wires=i)

            # Two-qubit ZZ interactions
            for idx, (i, j) in enumerate(pairs):
                if i < self.n_qubits and j < self.n_qubits:
                    if self.use_trainable_params and idx < self.phi.shape[1]:
                        angle = self.phi[layer, idx] * x[i] * x[j]
                    else:
                        angle = np.pi * x[i] * x[j]
                    qml.IsingZZ(angle, wires=[i, j])


# =============================================================================
# KERNEL 6: HARDWARE-EFFICIENT ANSATZ KERNEL
# =============================================================================


class HardwareEfficientKernelQulacs(QulacsKernel):
    """
    Hardware-Efficient Feature Map - Suitable for NISQ devices.
    
    Uses alternating rotation and entanglement layers.
    """

    def __init__(
        self,
        n_qubits: int,
        n_layers: int = 3,
        use_trainable_params: bool = True,
        entanglement_pattern: str = "linear",
        random_state: int = 42,
    ):
        super().__init__(
            n_qubits,
            "hardware_efficient",
            n_layers,
            use_trainable_params,
            entanglement_pattern,
            random_state,
        )
        # Additional parameters for RX gates
        rng = np.random.RandomState(random_state + 1)
        self.gamma = rng.uniform(0.5, 1.5, (n_layers, n_qubits))

    def _create_feature_map_circuit(self, x: np.ndarray) -> QuantumCircuit:
        circuit = QuantumCircuit(self.n_qubits)
        pairs = self.get_entanglement_pairs()

        for layer in range(self.n_layers):
            # RX-RY-RZ rotation layer
            for i in range(self.n_qubits):
                if self.use_trainable_params:
                    rx_angle = self.gamma[layer, i] * np.pi * x[i]
                    ry_angle = self.theta[layer, i, 0] * np.pi * x[i]
                    rz_angle = self.theta[layer, i, 1] * np.pi * x[i]
                else:
                    rx_angle = np.pi * x[i]
                    ry_angle = np.pi * x[i]
                    rz_angle = np.pi * x[i]
                circuit.add_gate(RX(i, rx_angle))
                circuit.add_gate(RY(i, ry_angle))
                circuit.add_gate(RZ(i, rz_angle))

            # Entanglement layer
            for i, j in pairs:
                if i < self.n_qubits and j < self.n_qubits:
                    circuit.add_gate(CNOT(i, j))

        return circuit


class HardwareEfficientKernelPennyLane(PennyLaneKernel):
    """Hardware-Efficient Feature Map using PennyLane."""

    def __init__(
        self,
        n_qubits: int,
        n_layers: int = 3,
        use_trainable_params: bool = True,
        entanglement_pattern: str = "linear",
        random_state: int = 42,
    ):
        super().__init__(
            n_qubits,
            "hardware_efficient",
            n_layers,
            use_trainable_params,
            entanglement_pattern,
            random_state,
        )
        rng = np.random.RandomState(random_state + 1)
        self.gamma = rng.uniform(0.5, 1.5, (n_layers, n_qubits))

    def _feature_map(self, x: np.ndarray):
        pairs = self.get_entanglement_pairs()
        
        for layer in range(self.n_layers):
            for i in range(self.n_qubits):
                if self.use_trainable_params:
                    rx_angle = self.gamma[layer, i] * np.pi * x[i]
                    ry_angle = self.theta[layer, i, 0] * np.pi * x[i]
                    rz_angle = self.theta[layer, i, 1] * np.pi * x[i]
                else:
                    rx_angle = np.pi * x[i]
                    ry_angle = np.pi * x[i]
                    rz_angle = np.pi * x[i]
                qml.RX(rx_angle, wires=i)
                qml.RY(ry_angle, wires=i)
                qml.RZ(rz_angle, wires=i)

            for i, j in pairs:
                if i < self.n_qubits and j < self.n_qubits:
                    qml.CNOT(wires=[i, j])


# =============================================================================
# KERNEL FACTORY AND MANAGER
# =============================================================================


def create_kernel(
    kernel_type: str,
    n_qubits: int,
    n_layers: int = None,
    use_trainable_params: bool = True,
    entanglement_pattern: str = None,
    random_state: int = 42,
    **kwargs
) -> QuantumKernel:
    """
    Factory function to create a quantum kernel.

    Args:
        kernel_type: One of 'zz', 'data_reuploading', 'sparse', 'randomized', 'iqp', 'hardware_efficient'
        n_qubits: Number of qubits
        n_layers: Number of circuit layers (default varies by kernel type)
        use_trainable_params: Whether to use trainable parameters
        entanglement_pattern: 'ring', 'full', 'linear', 'sparse'
        random_state: Random seed
        **kwargs: Additional kernel-specific parameters

    Returns:
        QuantumKernel instance
    """
    # Default layers by kernel type
    default_layers = {
        "zz": 1,
        "shallow_zz": 1,
        "data_reuploading": 2,
        "reuploading": 2,
        "sparse": 1,
        "sparse_entanglement": 1,
        "randomized": 1,
        "random": 1,
        "iqp": 2,
        "hardware_efficient": 3,
    }
    
    # Default entanglement patterns
    default_patterns = {
        "zz": "linear",
        "shallow_zz": "linear",
        "data_reuploading": "ring",
        "reuploading": "ring",
        "sparse": "sparse",
        "sparse_entanglement": "sparse",
        "randomized": "sparse",
        "random": "sparse",
        "iqp": "full",
        "hardware_efficient": "linear",
    }

    kernel_type_lower = kernel_type.lower()
    
    if n_layers is None:
        n_layers = default_layers.get(kernel_type_lower, 2)
    if entanglement_pattern is None:
        entanglement_pattern = default_patterns.get(kernel_type_lower, "ring")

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
            "iqp": IQPKernelQulacs,
            "hardware_efficient": HardwareEfficientKernelQulacs,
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
            "iqp": IQPKernelPennyLane,
            "hardware_efficient": HardwareEfficientKernelPennyLane,
        }

    if kernel_type_lower not in kernel_map:
        raise ValueError(
            f"Unknown kernel type: {kernel_type}. Available: {list(kernel_map.keys())}"
        )

    # Build kwargs for kernel constructor
    kernel_kwargs = {
        "n_qubits": n_qubits,
        "n_layers": n_layers,
        "use_trainable_params": use_trainable_params,
        "random_state": random_state,
    }
    
    # Add entanglement pattern for kernels that support it
    # (skip randomized, sparse, and iqp which have their own entanglement logic)
    if kernel_type_lower not in ["randomized", "random", "sparse", "sparse_entanglement", "iqp"]:
        kernel_kwargs["entanglement_pattern"] = entanglement_pattern
    
    # Merge with additional kwargs
    kernel_kwargs.update(kwargs)
    
    return kernel_map[kernel_type_lower](**kernel_kwargs)


class QuantumKernelManager:
    """
    Manages multiple quantum kernels and their combination.

    Enhanced Features:
    - Kernel parameter optimization
    - Dynamic entanglement pattern selection based on feature correlations
    - Caching computed kernel matrices
    - Kernel matrix regularization
    """

    def __init__(
        self,
        n_qubits: int,
        kernel_types: List[str] = None,
        kernel_configs: Dict[str, dict] = None,
        use_trainable_params: bool = True,
        random_state: int = 42,
    ):
        """
        Initialize kernel manager.

        Args:
            n_qubits: Number of qubits (= number of features)
            kernel_types: List of kernel type names
            kernel_configs: Optional dict of {kernel_type: kwargs}
            use_trainable_params: Whether kernels use trainable parameters
            random_state: Random seed
        """
        self.n_qubits = n_qubits
        self.kernel_types = kernel_types or ["zz", "data_reuploading", "sparse", "iqp"]
        self.kernel_configs = kernel_configs or {}
        self.use_trainable_params = use_trainable_params
        self.random_state = random_state

        self.kernels: Dict[str, QuantumKernel] = {}
        self.kernel_matrices: Dict[str, np.ndarray] = {}
        self.kernel_matrices_test: Dict[str, np.ndarray] = {}

        self._create_kernels()

    def _create_kernels(self):
        """Create kernel instances for each type."""
        for i, ktype in enumerate(self.kernel_types):
            kwargs = self.kernel_configs.get(ktype, {}).copy()
            # Use different random states for kernel diversity
            kwargs.setdefault("random_state", self.random_state + i)
            kwargs.setdefault("use_trainable_params", self.use_trainable_params)
            self.kernels[ktype] = create_kernel(ktype, self.n_qubits, **kwargs)

    def set_sparse_entanglement_pairs(
        self,
        X_train: np.ndarray,
        n_pairs: int = None,
        method: str = "correlation"
    ):
        """
        Compute feature correlations and set entanglement pairs for sparse kernels.

        Args:
            X_train: Training data to compute correlations
            n_pairs: Number of top correlated pairs to use
            method: 'correlation' or 'mutual_info'
        """
        sparse_kernels = [k for k in self.kernels 
                         if "sparse" in k.lower() or 
                         (hasattr(self.kernels[k], 'entanglement_pattern') and 
                          self.kernels[k].entanglement_pattern == "sparse")]
        
        if not sparse_kernels:
            return

        # Compute correlation matrix with handling for constant features
        with np.errstate(invalid='ignore', divide='ignore'):
            corr_matrix = np.corrcoef(X_train.T)
        corr_matrix = np.nan_to_num(corr_matrix, nan=0.0)
        np.fill_diagonal(corr_matrix, 0)  # Ignore self-correlation

        # Get top correlated pairs
        n_pairs = n_pairs or max(self.n_qubits, self.n_qubits * 2)

        pairs = []
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                pairs.append((i, j, abs(corr_matrix[i, j])))

        pairs.sort(key=lambda x: x[2], reverse=True)
        top_pairs = [(p[0], p[1]) for p in pairs[:n_pairs]]

        # Set pairs on all sparse kernels
        for ktype in sparse_kernels:
            if hasattr(self.kernels[ktype], 'set_entanglement_pairs'):
                self.kernels[ktype].set_entanglement_pairs(top_pairs)

    def get_all_params(self) -> Dict[str, np.ndarray]:
        """Get all trainable parameters from all kernels."""
        return {ktype: kernel.get_params() for ktype, kernel in self.kernels.items()}

    def set_all_params(self, params: Dict[str, np.ndarray]):
        """Set trainable parameters for all kernels."""
        for ktype, param_vec in params.items():
            if ktype in self.kernels:
                self.kernels[ktype].set_params(param_vec)

    def get_total_params(self) -> int:
        """Get total number of trainable parameters across all kernels."""
        return sum(kernel.get_n_params() for kernel in self.kernels.values())

    def _regularize_kernel_matrix(self, K: np.ndarray, reg: float = 1e-8) -> np.ndarray:
        """Regularize kernel matrix to ensure positive semi-definiteness."""
        # Add small regularization to diagonal
        K = K + reg * np.eye(K.shape[0])
        # Symmetrize
        K = (K + K.T) / 2
        return K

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
            
            # Ensure kernel matrix is valid (no NaN/Inf)
            K = np.nan_to_num(K, nan=0.0, posinf=1.0, neginf=0.0)
            
            # Ensure positive semi-definiteness
            K = self._regularize_kernel_matrix(K)
            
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

            # Handle NaN/Inf
            K_test = np.nan_to_num(K_test, nan=0.0, posinf=1.0, neginf=0.0)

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
        weight_sum = weights.sum()
        if weight_sum > 0:
            weights = weights / weight_sum
        else:
            weights = np.ones(len(weights)) / len(weights)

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
