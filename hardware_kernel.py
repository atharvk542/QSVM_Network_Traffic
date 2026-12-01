"""Hardware-execution utilities: PennyLane QNodes, IBM device setup, feature extraction."""

from __future__ import annotations

import numpy as np


def _linear_chain(n_qubits):
    return [(q, q + 1) for q in range(n_qubits - 1)]


def _hardware_entangling_pairs(fm, n_qubits, force_linear):
    """
    CNOT pairs used for state preparation on hardware.

    force_linear=True ignores fm's stored entanglement and uses a linear
    chain. Circular entanglement's wraparound CNOT is not native to most
    hardware coupling maps (e.g. IBM heavy-hex), so the transpiler would
    insert SWAPs and silently inflate depth and error.
    """
    if force_linear:
        return _linear_chain(n_qubits)
    return fm.entanglement_pairs or _linear_chain(n_qubits)


def _prepare_state(qml, fm, n_qubits, x, ent_pairs):
    """
    Apply the feature-map layers inside a QNode.

    ``x[..., q]`` works both for a single sample (x is 1-D, giving a scalar)
    and for a batch (x is 2-D, giving shape (batch,)), which is what enables
    PennyLane's broadcasted execution.

    Note: this mirrors the hardware circuit used for the noisy-simulation run,
    which differs from DataReuploadingMap.encode() (no initial Hadamard layer
    and only the RZ data-encoding gate).
    """
    for layer in range(fm.n_layers):
        for q in range(n_qubits):
            qml.RX(fm.rotation_params[layer, q, 0], wires=q)
            qml.RY(fm.rotation_params[layer, q, 1], wires=q)
            qml.RZ(fm.rotation_params[layer, q, 2], wires=q)
        for q in range(n_qubits):
            qml.RZ(x[..., q] * fm.feature_scaling[q], wires=q)
        for (a, b) in ent_pairs:
            qml.CNOT(wires=[a, b])


def build_pennylane_qnode(fm, n_qubits, device, force_linear=False):
    """
    QNode measuring single-qubit Pauli expectations in a chosen basis.

    fm: a fitted DataReuploadingMap (its rotation_params, feature_scaling and
        entanglement_pairs are reused from the simulation run — no retraining).
    force_linear: use a linear CNOT chain (recommended for hardware / noisy
        backends; see _hardware_entangling_pairs).

    Returns a QNode taking x (1-D array of length n_qubits, or a 2-D batch)
    and basis ('Z', 'X' or 'Y'), returning n_qubits expectation values.
    """
    import pennylane as qml

    ent_pairs = _hardware_entangling_pairs(fm, n_qubits, force_linear)

    @qml.qnode(device)
    def circuit(x, basis="Z"):
        _prepare_state(qml, fm, n_qubits, x, ent_pairs)

        # Rotate so a Z measurement reads out X (H) or Y (S† then H).
        if basis == "X":
            for q in range(n_qubits):
                qml.Hadamard(wires=q)
        elif basis == "Y":
            for q in range(n_qubits):
                qml.adjoint(qml.S)(wires=q)
                qml.Hadamard(wires=q)

        return [qml.expval(qml.PauliZ(q)) for q in range(n_qubits)]

    return circuit


def build_zz_qnode(fm, n_qubits, device, pairs, force_linear=False):
    """
    QNode for joint ZZ measurements: returns <Z_i Z_j> for each (i, j) in ``pairs``.

    force_linear affects only the entangling gates used in state preparation,
    not which pairs are measured.
    """
    import pennylane as qml

    ent_pairs = _hardware_entangling_pairs(fm, n_qubits, force_linear)

    @qml.qnode(device)
    def circuit(x):
        _prepare_state(qml, fm, n_qubits, x, ent_pairs)
        return [qml.expval(qml.PauliZ(i) @ qml.PauliZ(j)) for (i, j) in pairs]

    return circuit


def extract_zzz_adj_hardware(z_qnode, zz_qnode, x, n_qubits):
    """
    Returns the same (2*n_qubits - 1)-dim ZZZ_adj feature vector as
    projected_features_from_statevector(phi, n_qubits, "ZZZ_adj"),
    but from two hardware/simulated QNode calls instead of statevector math.
    """
    z_vals = np.array(z_qnode(x, basis="Z"))
    zz_vals = np.array(zz_qnode(x))
    return np.concatenate([z_vals, zz_vals])


def extract_zzz_adj_hardware_batch(z_qnode, zz_qnode, X, n_qubits):
    """
    Batch version of extract_zzz_adj_hardware.

    Uses PennyLane parameter broadcasting to submit the whole batch as a
    single device execution per circuit (one job for all of X's Z-basis
    evaluations, one for all of X's ZZ evaluations) instead of one
    execution per sample. This is what previously caused ~1900 separate
    job submissions against IBM Runtime; broadcasting collapses that to 2
    submissions per feature group, whether running against a real backend
    or a local fake-backend simulator.

    Falls back to the per-sample loop if the device/qnode does not support
    broadcasted execution (e.g. some hardware backends reject batched
    parameters), so this is a safe drop-in replacement either way.

    Returns float64 array of shape (len(X), 2*n_qubits - 1).
    """
    X = np.asarray(X)
    try:
        z_vals = np.array(z_qnode(X, basis="Z"))    # shape (n_qubits, len(X))
        zz_vals = np.array(zz_qnode(X))              # shape (n_pairs, len(X))
        return np.concatenate([z_vals, zz_vals], axis=0).T
    except Exception as e:
        print(f"  [hardware_kernel] Broadcasted batch execution failed "
              f"({e!r}); falling back to per-sample loop (slower).")
        return np.array([extract_zzz_adj_hardware(z_qnode, zz_qnode, x, n_qubits) for x in X])


def check_circuit_depth(n_qubits, n_layers, backend, linear=True, verbose=True):
    """
    Diagnostic: build the equivalent Qiskit circuit (dummy parameter values;
    structure only, not the actual data) and transpile it against `backend`'s
    native coupling map, reporting logical vs. routed depth and CNOT count.

    A large gap between logical and transpiled CNOT count means the
    transpiler is inserting SWAPs to satisfy connectivity -- this happens
    routinely with circular entanglement on hardware that isn't fully
    connected, and inflates noise well beyond what the logical circuit
    design implies. Run this before trusting a noisy-backend F1 number.

    Returns a dict with logical_depth, transpiled_depth, logical_cx,
    transpiled_cx, and n_swaps_inserted (estimated from the CX count delta,
    since each routed CNOT typically costs 3 extra CNOTs via SWAP).
    """
    from qiskit import QuantumCircuit, transpile

    qc = QuantumCircuit(n_qubits)
    qc.h(range(n_qubits))
    pairs = _linear_chain(n_qubits) if linear else _linear_chain(n_qubits) + [(n_qubits - 1, 0)]
    for _ in range(n_layers):
        for q in range(n_qubits):
            qc.rx(0.3, q)
            qc.ry(0.3, q)
            qc.rz(0.3, q)
        for q in range(n_qubits):
            qc.rz(0.3, q)
            qc.rx(0.3, q)
        for (a, b) in pairs:
            qc.cx(a, b)

    logical_depth = qc.depth()
    logical_cx = qc.count_ops().get("cx", 0)

    qc_t = transpile(qc, backend=backend, optimization_level=1)
    transpiled_depth = qc_t.depth()
    # Routed 2-qubit gates may show up as 'cx' or 'ecr' depending on the
    # backend's native gate set; check both.
    ops_t = qc_t.count_ops()
    transpiled_cx = ops_t.get("cx", 0) + ops_t.get("ecr", 0)

    n_swaps_est = max(0, (transpiled_cx - logical_cx) // 3)

    if verbose:
        tag = "linear" if linear else "circular"
        print(f"  [depth check, {tag} entanglement, {n_qubits}q x {n_layers} layers]")
        print(f"    logical:    depth={logical_depth:3d}  2q-gates={logical_cx}")
        print(f"    transpiled: depth={transpiled_depth:3d}  2q-gates={transpiled_cx}"
              f"  (~{n_swaps_est} SWAPs inserted for routing)")
        if transpiled_cx > logical_cx:
            print(f"    WARNING: transpiler added {transpiled_cx - logical_cx} extra "
                  f"2-qubit gates for connectivity -- noise will exceed what the "
                  f"logical circuit implies.")

    return {
        "logical_depth": logical_depth,
        "transpiled_depth": transpiled_depth,
        "logical_cx": logical_cx,
        "transpiled_cx": transpiled_cx,
        "n_swaps_estimated": n_swaps_est,
    }


def get_ibm_device(n_qubits, backend_name, shots=1024):
    """Return a PennyLane device backed by an IBM Quantum backend via qiskit.remote."""
    import pennylane as qml
    from qiskit_ibm_runtime import QiskitRuntimeService

    # Authenticate and look up the service
    # Note: Assumes you have saved credentials. If not, add token="YOUR_TOKEN" here.
    service = QiskitRuntimeService(channel="ibm_quantum_platform")
    actual_backend = service.backend(backend_name)

    return qml.device(
        "qiskit.remote",
        wires=n_qubits,
        backend=actual_backend,
        shots=shots,
    )


def get_fake_device(n_qubits, backend_name="FakeKingston", shots=1024):
    """
    Return a PennyLane device backed by a Qiskit fake backend (noise model
    calibrated from a real IBM device snapshot, executed locally via Aer).

    Use this in place of get_ibm_device when live hardware access is
    unavailable. Runs locally: no queue, no cost, no usage cap. This is a
    *noisy simulation*, not a hardware run -- report it as such.

    backend_name must name a class available in
    qiskit_ibm_runtime.fake_provider (e.g. "FakeKingston", "FakeSherbrooke").
    Pick the fake backend that matches (or most closely matches, in qubit
    count and generation) the device you originally targeted, and pass
    n_qubits <= the fake backend's qubit count.
    """
    import pennylane as qml
    from qiskit_ibm_runtime import fake_provider

    try:
        fake_cls = getattr(fake_provider, backend_name)
    except AttributeError as e:
        available = [n for n in dir(fake_provider) if n.startswith("Fake")]
        raise ValueError(
            f"'{backend_name}' not found in qiskit_ibm_runtime.fake_provider. "
            f"Available options include: {available[:15]} ..."
        ) from e

    fake_backend = fake_cls()

    return qml.device(
        "qiskit.remote",
        wires=n_qubits,
        backend=fake_backend,
        shots=shots,
    )