from __future__ import annotations

import numpy as np


def build_pennylane_qnode(fm, n_qubits, device):
    """
    Recreate fm.encode()'s exact gate sequence as a PennyLane QNode bound to `device`.
    fm: a fitted DataReuploadingMap instance (reuse rotation_params, feature_scaling,
        entanglement_pairs from the existing simulation run — do not retrain).
    Returns a QNode taking x (1D array, len n_qubits) and basis ('Z','X','Y'),
    returning a list of n_qubits expectation values.
    """
    import pennylane as qml

    @qml.qnode(device)
    def circuit(x, basis="Z"):
        for layer in range(fm.n_layers):
            for q in range(n_qubits):
                qml.RX(fm.rotation_params[layer, q, 0], wires=q)
                qml.RY(fm.rotation_params[layer, q, 1], wires=q)
                qml.RZ(fm.rotation_params[layer, q, 2], wires=q)
            for q in range(n_qubits):
                qml.RZ(x[q] * fm.feature_scaling[q], wires=q)
            pairs = fm.entanglement_pairs or [(q, q + 1) for q in range(n_qubits - 1)]
            for (a, b) in pairs:
                qml.CNOT(wires=[a, b])

        if basis == "X":
            for q in range(n_qubits):
                qml.Hadamard(wires=q)
        elif basis == "Y":
            for q in range(n_qubits):
                qml.adjoint(qml.S)(wires=q)
                qml.Hadamard(wires=q)

        return [qml.expval(qml.PauliZ(q)) for q in range(n_qubits)]

    return circuit


def build_zz_qnode(fm, n_qubits, device, pairs):
    """
    QNode for joint ZZ measurements on the given pairs of qubits.
    Returns one expectation value per pair: <Z_i Z_j>.
    """
    import pennylane as qml

    @qml.qnode(device)
    def circuit(x):
        for layer in range(fm.n_layers):
            for q in range(n_qubits):
                qml.RX(fm.rotation_params[layer, q, 0], wires=q)
                qml.RY(fm.rotation_params[layer, q, 1], wires=q)
                qml.RZ(fm.rotation_params[layer, q, 2], wires=q)
            for q in range(n_qubits):
                qml.RZ(x[q] * fm.feature_scaling[q], wires=q)
            ent_pairs = fm.entanglement_pairs or [(q, q + 1) for q in range(n_qubits - 1)]
            for (a, b) in ent_pairs:
                qml.CNOT(wires=[a, b])
        return [qml.expval(qml.PauliZ(i) @ qml.PauliZ(j)) for (i, j) in pairs]

    return circuit


def extract_zzz_adj_hardware(z_qnode, zz_qnode, x, n_qubits):
    """
    Returns the same (2*n_qubits - 1)-dim ZZZ_adj feature vector as
    projected_features_from_statevector(phi, n_qubits, "ZZZ_adj"),
    but from two hardware QNode calls instead of statevector math.
    """
    z_vals = np.array(z_qnode(x, basis="Z"))
    zz_vals = np.array(zz_qnode(x))
    return np.concatenate([z_vals, zz_vals])


def extract_zzz_adj_hardware_batch(z_qnode, zz_qnode, X, n_qubits):
    """
    Batch version of extract_zzz_adj_hardware.
    Returns float64 array of shape (len(X), 2*n_qubits - 1).
    """
    rows = []
    for x in X:
        rows.append(extract_zzz_adj_hardware(z_qnode, zz_qnode, x, n_qubits))
    return np.array(rows)


def get_ibm_device(n_qubits, backend_name, shots=1024):
    """Return a PennyLane device backed by an IBM Quantum backend via qiskit.remote."""
    import pennylane as qml
    from qiskit_ibm_runtime import QiskitRuntimeService

    # Authenticate and look up the service
    service = QiskitRuntimeService(channel="ibm_quantum_platform")
    actual_backend = service.backend(backend_name)

    return qml.device(
        "qiskit.remote",
        wires=n_qubits,
        backend=actual_backend,
        shots=shots,
    )