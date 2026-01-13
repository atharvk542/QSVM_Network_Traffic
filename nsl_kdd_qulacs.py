"""
Qulacs-based quantum kernel implementation (fast state-vector simulator)

Provides a simple ZZ-style feature map compatible with the existing pipeline.
If Qulacs is not installed, importing this module will raise ImportError.

API:
- class QulacsKernel(n_qubits, n_layers=2)
    - kernel_entry(x1, x2)
    - build_kernel_matrix(X, symmetric=True)
    - build_test_kernel_matrix(X_sv, X_test)

Note: x vectors must be length == n_qubits and in radians (0..pi) as in the pipeline.
"""

import os
import numpy as np
from concurrent.futures import ProcessPoolExecutor

try:
    from qulacs import QuantumCircuit, QuantumState
    from qulacs.gate import H, RX, RY, RZ, CNOT
except Exception as e:
    raise ImportError(
        "Qulacs is required for Qulacs-based kernels. Install with 'pip install qulacs'"
    ) from e


# Helper worker at module level so it's picklable by ProcessPoolExecutor
def _state_vector_worker(args):
    n_qubits, n_layers, x = args
    from qulacs import QuantumCircuit, QuantumState
    from qulacs.gate import H, RZ, CNOT
    import numpy as _np

    qc = QuantumCircuit(n_qubits)
    for layer in range(n_layers):
        for j in range(n_qubits):
            qc.add_gate(H(j))
        for j in range(n_qubits):
            qc.add_gate(RZ(j, x[j]))
        for j in range(n_qubits - 1):
            qc.add_gate(CNOT(j, j + 1))
            angle = (_np.pi - x[j]) * (_np.pi - x[j + 1])
            qc.add_gate(RZ(j + 1, angle))
            qc.add_gate(CNOT(j, j + 1))

    state = QuantumState(n_qubits)
    state.set_zero_state()
    qc.update_quantum_state(state)
    return state.get_vector().copy()


class QulacsKernel:
    """Fast Qulacs kernel implementing a ZZ-feature map with parallel statevector computation."""

    def __init__(
        self,
        n_qubits,
        n_layers=2,
        device_name=None,
        max_workers=None,
        max_qubits_safe=13,
    ):
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        self.device_name = device_name
        self.max_workers = max_workers or min(4, (os.cpu_count() or 1))

        # Cache state vectors for already-computed inputs (hash on tuple)
        self._state_cache = {}

        # Safety cap (avoid running extremely expensive simulations)
        self.max_qubits_safe = max_qubits_safe

    def _build_feature_map_circuit(self, x):
        """Constructs a QuantumCircuit for a given input vector x."""
        qc = QuantumCircuit(self.n_qubits)

        for layer in range(self.n_layers):
            # Hadamard layer
            for j in range(self.n_qubits):
                qc.add_gate(H(j))

            # RZ encoding layer
            for j in range(self.n_qubits):
                qc.add_gate(RZ(j, x[j]))

            # Entanglement + correlation layer (ZZ interactions)
            for j in range(self.n_qubits - 1):
                qc.add_gate(CNOT(j, j + 1))
                # ZZ interaction encoded as RZ on target with product of features
                angle = (np.pi - x[j]) * (np.pi - x[j + 1])
                qc.add_gate(RZ(j + 1, angle))
                qc.add_gate(CNOT(j, j + 1))

        return qc

    def _state_vector(self, x):
        """Return state vector (numpy array) for input x, with caching."""
        key = tuple(np.round(np.asarray(x), decimals=8))
        if key in self._state_cache:
            return self._state_cache[key]

        qc = self._build_feature_map_circuit(x)
        state = QuantumState(self.n_qubits)
        state.set_zero_state()
        qc.update_quantum_state(state)
        vec = state.get_vector().copy()
        self._state_cache[key] = vec
        return vec

    def kernel_entry(self, x1, x2):
        """Compute K(x1, x2) = |<phi(x1) | phi(x2)>|^2."""
        v1 = self._state_vector(x1)
        v2 = self._state_vector(x2)
        overlap = np.vdot(v1, v2)
        return float(np.abs(overlap) ** 2)

    def build_kernel_matrix(self, X, symmetric=True, chunk_mem_limit_bytes=(1 << 30)):
        """Build quantum kernel (Gram) matrix for data X.

        Computes statevectors in parallel and then uses a BLAS call to obtain the Gram matrix
        via G = states @ states.conj().T, then K = |G|^2. Falls back to chunked computation
        if memory would be exceeded.
        """
        m = X.shape[0]

        if self.n_qubits > self.max_qubits_safe:
            raise ValueError(
                f"n_qubits={self.n_qubits} is larger than safe limit {self.max_qubits_safe}. Reduce qubits to <= {self.max_qubits_safe}."
            )

        dim = 1 << self.n_qubits
        estimated_bytes = m * dim * np.dtype(np.complex128).itemsize
        chunked = estimated_bytes > chunk_mem_limit_bytes

        # Prepare args for parallel state computation
        args = [(self.n_qubits, self.n_layers, X[i]) for i in range(m)]
        with ProcessPoolExecutor(max_workers=self.max_workers) as ex:
            states_list = list(ex.map(_state_vector_worker, args, chunksize=1))

        if not chunked:
            # stack and compute Gram via BLAS
            states = np.stack(states_list, axis=0)  # shape (m, dim)
            G = states @ states.conj().T
            K = np.abs(G) ** 2
            K = np.real_if_close(K, tol=1e-12)
            if symmetric:
                K = (K + K.T) / 2.0
            return K

        # Chunked fallback to limit memory
        K = np.zeros((m, m), dtype=float)
        block_size = max(
            1, int(chunk_mem_limit_bytes // (dim * np.dtype(np.complex128).itemsize))
        )
        for i0 in range(0, m, block_size):
            i1 = min(m, i0 + block_size)
            block_i = np.stack(states_list[i0:i1], axis=0)
            for j0 in range(0, m, block_size):
                j1 = min(m, j0 + block_size)
                block_j = np.stack(states_list[j0:j1], axis=0)
                G_block = block_i @ block_j.conj().T
                K_block = np.abs(G_block) ** 2
                K[i0:i1, j0:j1] = K_block
        K = (K + K.T) / 2.0
        return K

    def build_test_kernel_matrix(self, X_sv, X_test):
        """Build kernel matrix between support vectors and test samples."""
        n_sv = X_sv.shape[0]
        n_test = X_test.shape[0]

        if self.n_qubits > self.max_qubits_safe:
            raise ValueError(
                f"n_qubits={self.n_qubits} is larger than safe limit {self.max_qubits_safe}. Reduce qubits to <= {self.max_qubits_safe}."
            )

        args_sv = [(self.n_qubits, self.n_layers, X_sv[i]) for i in range(n_sv)]
        args_test = [(self.n_qubits, self.n_layers, X_test[j]) for j in range(n_test)]

        with ProcessPoolExecutor(max_workers=self.max_workers) as ex:
            states_sv = list(ex.map(_state_vector_worker, args_sv, chunksize=1))
            states_test = list(ex.map(_state_vector_worker, args_test, chunksize=1))

        states_sv = np.stack(states_sv, axis=0)
        states_test = np.stack(states_test, axis=0)

        G = states_sv @ states_test.conj().T
        K = np.abs(G) ** 2
        return K
