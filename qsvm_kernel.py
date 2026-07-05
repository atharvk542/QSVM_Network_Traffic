"""Quantum primitive layer: circuits, statevectors, kernel math, KTA optimizer."""

from __future__ import annotations

import multiprocessing
from typing import List, Optional, Tuple

import numpy as np
from joblib import Parallel, delayed
from qulacs import QuantumCircuit, QuantumState
from sklearn.preprocessing import MinMaxScaler
from tqdm import tqdm


class DataReuploadingMap:
    def __init__(
        self,
        n_qubits: int,
        n_layers: int = 3,
        entanglement: str = "linear",
        entanglement_pairs: Optional[List[Tuple[int, int]]] = None,
        seed: int = 42,
        feature_scaling_vec: Optional[np.ndarray] = None,
    ):
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        self.entanglement = entanglement
        self.entanglement_pairs = entanglement_pairs
        rng = np.random.default_rng(seed)
        self.rotation_params = rng.uniform(0.0, np.pi, (n_layers, n_qubits, 3))
        if feature_scaling_vec is not None:
            self.feature_scaling = np.asarray(feature_scaling_vec, dtype=float).copy()
        else:
            self.feature_scaling = np.full(n_qubits, np.pi, dtype=float)

    def get_params(self) -> np.ndarray:
        return np.concatenate([self.rotation_params.ravel(), self.feature_scaling])

    def set_params(self, params: np.ndarray) -> None:
        n_rot = self.n_layers * self.n_qubits * 3
        self.rotation_params = params[:n_rot].reshape(self.n_layers, self.n_qubits, 3)
        self.feature_scaling = params[n_rot:].copy()

    @property
    def n_params(self) -> int:
        return self.n_layers * self.n_qubits * 3 + self.n_qubits

    def encode(
        self, x: np.ndarray, params: Optional[np.ndarray] = None
    ) -> QuantumCircuit:
        if params is not None:
            n_rot = self.n_layers * self.n_qubits * 3
            rot = params[:n_rot].reshape(self.n_layers, self.n_qubits, 3)
            scaling = params[n_rot:]
        else:
            rot = self.rotation_params
            scaling = self.feature_scaling

        circuit = QuantumCircuit(self.n_qubits)
        for q in range(self.n_qubits):
            circuit.add_H_gate(q)

        for layer in range(self.n_layers):
            for q in range(self.n_qubits):
                circuit.add_RX_gate(q, float(rot[layer, q, 0]))
                circuit.add_RY_gate(q, float(rot[layer, q, 1]))
                circuit.add_RZ_gate(q, float(rot[layer, q, 2]))

            for q in range(self.n_qubits):
                angle = float(x[q] * scaling[q])
                circuit.add_RZ_gate(q, angle)
                circuit.add_RX_gate(q, angle)

            if self.entanglement_pairs is not None:
                for (ctrl, tgt) in self.entanglement_pairs:
                    circuit.add_CNOT_gate(int(ctrl), int(tgt))
            elif self.entanglement == "linear":
                for q in range(self.n_qubits - 1):
                    circuit.add_CNOT_gate(q, q + 1)
            elif self.entanglement == "circular":
                for q in range(self.n_qubits - 1):
                    circuit.add_CNOT_gate(q, q + 1)
                if self.n_qubits > 1:
                    circuit.add_CNOT_gate(self.n_qubits - 1, 0)
            elif self.entanglement == "full":
                for q1 in range(self.n_qubits):
                    for q2 in range(q1 + 1, self.n_qubits):
                        circuit.add_CNOT_gate(q1, q2)

        return circuit

    def circuit_cost(self) -> dict:
        n_q = self.n_qubits
        nl = self.n_layers

        h_gates = n_q
        single_qubit = h_gates + nl * n_q * 5

        if self.entanglement_pairs is not None:
            cnot_per_layer = len(self.entanglement_pairs)
        elif self.entanglement == "linear":
            cnot_per_layer = n_q - 1
        elif self.entanglement == "circular":
            cnot_per_layer = n_q
        elif self.entanglement == "full":
            cnot_per_layer = n_q * (n_q - 1) // 2
        else:
            cnot_per_layer = 0

        two_qubit = nl * cnot_per_layer

        return {
            "single_qubit_gates": single_qubit,
            "two_qubit_gates": two_qubit,
            "total_gates": single_qubit + two_qubit,
            "circuit_depth": nl * (n_q * 5 + cnot_per_layer) + n_q,
        }


class IQPFeatureMap:
    """
    Instantaneous Quantum Polynomial (IQP) feature map.
    Havlíček et al. 2019 — no trainable parameters.

    Circuit per qubit group:
      1. H on all qubits
      2. RZ(x_i * scale) on each qubit i  (diagonal single-qubit phase)
      3. RZZ(x_i * x_j * scale) on adjacent pairs (i, i+1)
         — implemented as CNOT, RZ, CNOT
      4. H on all qubits (second Hadamard layer)

    Kernel: K(x, y) = |<phi(x)|phi(y)>|^2 using fidelity_kernel_from_statevectors.
    """
    def __init__(self, n_qubits: int, scale: float = np.pi):
        self.n_qubits = n_qubits
        self.scale = scale

    def encode(self, x: np.ndarray) -> QuantumCircuit:
        circuit = QuantumCircuit(self.n_qubits)
        # Layer 1: H
        for q in range(self.n_qubits):
            circuit.add_H_gate(q)
        # Single-qubit diagonal phases
        for q in range(self.n_qubits):
            circuit.add_RZ_gate(q, float(x[q] * self.scale))
        # Adjacent ZZ interactions via CNOT-RZ-CNOT decomposition
        for q in range(self.n_qubits - 1):
            circuit.add_CNOT_gate(q, q + 1)
            circuit.add_RZ_gate(q + 1, float(x[q] * x[q + 1] * self.scale))
            circuit.add_CNOT_gate(q, q + 1)
        # Layer 2: H
        for q in range(self.n_qubits):
            circuit.add_H_gate(q)
        return circuit

    def get_statevector(self, x: np.ndarray) -> np.ndarray:
        circuit = self.encode(x)
        state = QuantumState(self.n_qubits)
        circuit.update_quantum_state(state)
        return state.get_vector().copy()

    def get_statevectors_batch(
        self, X: np.ndarray, n_jobs: int = -1
    ) -> np.ndarray:
        if n_jobs == -1:
            n_jobs = multiprocessing.cpu_count()
        results = Parallel(n_jobs=n_jobs, backend="loky")(
            delayed(self.get_statevector)(X[i]) for i in range(len(X))
        )
        return np.array(results, dtype=np.complex128)


def compute_iqr_scaling(X_group: np.ndarray, scale: float = np.pi) -> np.ndarray:
    q75 = np.percentile(X_group, 75, axis=0)
    q25 = np.percentile(X_group, 25, axis=0)
    iqr = q75 - q25
    iqr = np.where(iqr < 1e-6, 1.0, iqr)
    return np.clip(scale / iqr, 0.1, 10.0 * np.pi)


def build_correlation_entanglement(
    X_group: np.ndarray,
    n_qubits: int,
    threshold: float = 0.3,
) -> List[Tuple[int, int]]:
    # Always include linear backbone for guaranteed connectivity
    edges: set = set((q, q + 1) for q in range(n_qubits - 1))
    if X_group.shape[0] >= 4 and n_qubits >= 2:
        corr = np.corrcoef(X_group.T)
        corr = np.nan_to_num(corr, nan=0.0)
        for i in range(n_qubits):
            for j in range(i + 1, n_qubits):
                if abs(corr[i, j]) > threshold:
                    edges.add((i, j))
    return list(edges)


class GroupPreprocessor:
    def __init__(self, feature_indices: List[int]):
        self.feature_indices = feature_indices
        self._scaler = MinMaxScaler(feature_range=(0.0, 1.0))

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        Xg = np.nan_to_num(X[:, self.feature_indices], nan=0.0, posinf=0.0, neginf=0.0)
        return self._scaler.fit_transform(Xg)

    def transform(self, X: np.ndarray) -> np.ndarray:
        Xg = np.nan_to_num(X[:, self.feature_indices], nan=0.0, posinf=0.0, neginf=0.0)
        return self._scaler.transform(Xg)


def get_statevector(
    fm: DataReuploadingMap,
    x: np.ndarray,
    params: Optional[np.ndarray] = None,
) -> np.ndarray:
    circuit = fm.encode(x, params=params)
    state = QuantumState(fm.n_qubits)
    circuit.update_quantum_state(state)
    return state.get_vector().copy()


def _get_statevector_single(
    fm: DataReuploadingMap,
    x: np.ndarray,
    params: Optional[np.ndarray],
) -> np.ndarray:
    return get_statevector(fm, x, params)


def get_statevectors_batch(
    fm: DataReuploadingMap,
    X: np.ndarray,
    params: Optional[np.ndarray] = None,
    n_jobs: int = -1,
    show_progress: bool = False,
    desc: str = "Statevectors",
) -> np.ndarray:
    """
    Compute statevectors for all samples in X in parallel.
    Returns Phi: shape (len(X), 2**n_qubits), dtype complex128.
    """
    if n_jobs == -1:
        n_jobs = multiprocessing.cpu_count()

    iterable = (
        tqdm(range(len(X)), desc=desc, leave=False) if show_progress else range(len(X))
    )

    results = Parallel(n_jobs=n_jobs, backend="loky")(
        delayed(_get_statevector_single)(fm, X[i], params) for i in iterable
    )
    return np.array(results, dtype=np.complex128)


def fidelity_kernel_from_statevectors(
    Phi_X: np.ndarray,
    Phi_Y: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    K[i,j] = |<psi(x_i)|psi(x_j)>|^2 = |Phi_X @ Phi_Y.conj().T|^2.
    If Phi_Y is None, computes the symmetric training kernel.
    """
    if Phi_Y is None:
        Phi_Y = Phi_X
    inner = Phi_X @ Phi_Y.conj().T
    return np.abs(inner) ** 2


def projected_features_from_statevector(
    phi: np.ndarray,
    n_qubits: int,
    observable_set: str = "ZZZ_adj",
) -> np.ndarray:
    """
    Extract Pauli expectation values from a single precomputed statevector.

    phi: complex128 array of shape (2**n_qubits,) — already computed by
         get_statevector(). This function is pure numpy, no Qulacs call.
    
    Returns a float64 vector with shape depending on observable_set:
      - "ZZZ_adj"  : (2*n_qubits - 1,)
      - "XYZ"      : (3*n_qubits,)
      - "XYZ_ZZadj": (5*n_qubits - 2,)
      - "XYZ_ZZall": (3*n_qubits + n_qubits*(n_qubits-1)//2,)

    Observable sets:
      - "ZZZ_adj"  : [<Z_q>, <Z_q Z_{q+1}>]
      - "XYZ"      : [<Z_q>, <X_q>, <Y_q>]
      - "XYZ_ZZadj": [<Z_q>, <X_q>, <Y_q>, <Z_q Z_{q+1}>]
      - "XYZ_ZZall": [<Z_q>, <X_q>, <Y_q>, <Z_i Z_j>] for all i<j
    """
    probs = np.abs(phi) ** 2
    n_basis = len(probs)
    bit_matrix = np.array(
        [[(i >> q) & 1 for q in range(n_qubits)] for i in range(n_basis)],
        dtype=np.float64,
    )
    z_vals = 1.0 - 2.0 * bit_matrix

    parts = []

    # ⟨Z_q⟩ — always included
    parts.append(probs @ z_vals)

    # ⟨X_q⟩ and ⟨Y_q⟩
    if observable_set in ("XYZ", "XYZ_ZZadj", "XYZ_ZZall"):
        x_exp = np.zeros(n_qubits)
        y_exp = np.zeros(n_qubits)
        for q in range(n_qubits):
            flip = 1 << q
            for i in range(n_basis):
                if not ((i >> q) & 1):
                    j = i ^ flip
                    cross = phi[i].conj() * phi[j]
                    x_exp[q] += 2.0 * cross.real
                    y_exp[q] += 2.0 * cross.imag
        parts.append(x_exp)
        parts.append(y_exp)

    # Adjacent ⟨Z_q Z_{q+1}⟩
    if observable_set in ("ZZZ_adj", "XYZ_ZZadj"):
        parts.append(np.array(
            [probs @ (z_vals[:, q] * z_vals[:, q + 1])
             for q in range(n_qubits - 1)]
        ))

    # All-pairs ⟨Z_i Z_j⟩
    if observable_set == "XYZ_ZZall":
        parts.append(np.array(
            [probs @ (z_vals[:, i] * z_vals[:, j])
             for i in range(n_qubits)
             for j in range(i + 1, n_qubits)]
        ))

    return np.concatenate(parts)


def projected_features_from_statevectors_batch(
    Phi: np.ndarray,
    n_qubits: int,
    observable_set: str = "ZZZ_adj",
) -> np.ndarray:
    """
    Extract projected features from a batch of statevectors.

    Phi: complex128 array of shape (n_samples, 2**n_qubits) — output of
         get_statevectors_batch(). No Qulacs calls; all quantum work is done.

    Returns float64 array of shape (n_samples, n_features) where n_features
    depends on observable_set (see projected_features_from_statevector docs).
    """
    return np.array(
        [projected_features_from_statevector(Phi[i], n_qubits, observable_set)
         for i in range(len(Phi))],
        dtype=np.float64,
    )


def projected_feature_flops(n_qubits: int, n_samples: int) -> dict:
    """
    FLOPs for projected_features_from_statevectors_batch.
    Per sample over a basis of 2^n_qubits elements:
      abs^2 for probs, z_vals construction, n dot products for <Z_q>,
      (n-1) element-wise products + dot products for <Z_q Z_{q+1}>.
    """
    basis = 2 ** n_qubits
    per_sample = (
        basis                        # abs^2 -> probs
        + basis * n_qubits           # z_vals construction
        + basis * n_qubits           # probs @ z_vals (single-qubit Z)
        + basis * (n_qubits - 1) * 2 # probs @ (z_q * z_{q+1}) (ZZ correlators)
    )
    return {
        "flops_per_sample": per_sample,
        "total_flops": per_sample * n_samples,
        "n_observables": 2 * n_qubits - 1,
    }


def projected_kernel_from_features(
    Z_X: np.ndarray,
    Z_Y: Optional[np.ndarray] = None,
    gamma: float = 1.0,
) -> np.ndarray:
    """RBF kernel on projected feature vectors: K[i,j] = exp(-gamma*||Z_X[i]-Z_Y[j]||²).

    This is the projected quantum kernel as defined in Huang et al. 2021.
    gamma: bandwidth
    """
    if Z_Y is None:
        Z_Y = Z_X
    sq_norms_x = np.sum(Z_X ** 2, axis=1)
    sq_norms_y = np.sum(Z_Y ** 2, axis=1)
    sq_dists = sq_norms_x[:, None] + sq_norms_y[None, :] - 2.0 * (Z_X @ Z_Y.T)
    sq_dists = np.maximum(sq_dists, 0.0)
    return np.exp(-gamma * sq_dists)


def projected_kta_from_features(
    Z: np.ndarray,
    y_pm: np.ndarray,
    gamma: float,
) -> float:
    """KTA of the projected RBF kernel built from feature matrix Z."""
    K = projected_kernel_from_features(Z, gamma=gamma)
    return kernel_target_alignment(K, y_pm)


def kernel_target_alignment(K: np.ndarray, y_pm: np.ndarray) -> float:
    """KTA = <K, yy^T>_F / (n * ||K||_F). y_pm must be ±1."""
    Y = np.outer(y_pm, y_pm)
    num = float(np.sum(K * Y))
    denom = float(len(y_pm) * np.linalg.norm(K, "fro"))
    return num / denom if denom > 1e-12 else 0.0


def fidelity_kta(Phi: np.ndarray, y_pm: np.ndarray) -> float:
    """KTA of the fidelity kernel built from statevectors Phi."""
    K = fidelity_kernel_from_statevectors(Phi)
    return kernel_target_alignment(K, y_pm)


def _kta_perturbed_fidelity(
    param_idx: int,
    params: np.ndarray,
    epsilon: float,
    fm: DataReuploadingMap,
    X_lm: np.ndarray,
    y_pm: np.ndarray,
) -> Tuple[float, float]:
    """Returns (kta_plus, kta_minus) for centered difference at params[param_idx]."""
    p_plus = params.copy()
    p_plus[param_idx] += epsilon
    Phi_plus = get_statevectors_batch(fm, X_lm, params=p_plus, n_jobs=1)

    p_minus = params.copy()
    p_minus[param_idx] -= epsilon
    Phi_minus = get_statevectors_batch(fm, X_lm, params=p_minus, n_jobs=1)

    return (
        fidelity_kta(Phi_plus, y_pm),
        fidelity_kta(Phi_minus, y_pm),
    )


def _kta_perturbed_projected(
    param_idx: int,
    params: np.ndarray,
    epsilon: float,
    fm: DataReuploadingMap,
    X_lm: np.ndarray,
    y_pm: np.ndarray,
    gamma: float,
) -> Tuple[float, float]:
    """Centered difference for projected KTA at params[param_idx].

    Cost: 2 * n_landmarks circuit runs (vs. fidelity which costs 2 * n_lm²/2
    per perturbation). This is why projected KTA optimization is cheaper.
    """
    p_plus = params.copy(); p_plus[param_idx] += epsilon
    p_minus = params.copy(); p_minus[param_idx] -= epsilon

    Phi_plus  = get_statevectors_batch(fm, X_lm, params=p_plus,  n_jobs=1)
    Phi_minus = get_statevectors_batch(fm, X_lm, params=p_minus, n_jobs=1)

    Z_plus  = projected_features_from_statevectors_batch(Phi_plus,  fm.n_qubits, "ZZZ_adj")
    Z_minus = projected_features_from_statevectors_batch(Phi_minus, fm.n_qubits, "ZZZ_adj")

    return (
        projected_kta_from_features(Z_plus,  y_pm, gamma),
        projected_kta_from_features(Z_minus, y_pm, gamma),
    )


def optimize_fidelity_kta(
    fm: DataReuploadingMap,
    X: np.ndarray,
    y: np.ndarray,
    n_landmarks: int = 500,
    n_iter: int = 40,
    lr: float = 0.05,
    epsilon: float = 0.01,
    momentum: float = 0.9,
    n_jobs: int = -1,
    random_state: int = 42,
    verbose: bool = True,
) -> Tuple[np.ndarray, List[float], int]:
    """
    Maximize KTA of the fidelity kernel via gradient ascent with momentum
    and cosine annealing.

    Uses centered finite differences and stratified landmark selection.
    Returns (params, kta_history, total_evals).
    """
    if n_jobs == -1:
        n_jobs = multiprocessing.cpu_count()

    rng = np.random.default_rng(random_state)
    classes = np.unique(y)
    n_per = max(1, n_landmarks // len(classes))

    lm_idx = []
    for cls in classes:
        ci = np.where(y == cls)[0]
        lm_idx.extend(rng.choice(ci, min(n_per, len(ci)), replace=False).tolist())
    lm_idx = np.array(lm_idx[:n_landmarks])

    remaining = np.setdiff1d(np.arange(len(X)), lm_idx)
    if len(remaining) > 0:
        diag_idx = rng.choice(remaining, min(100, len(remaining)), replace=False)
    else:
        # All samples used as landmarks (n_train <= n_landmarks) — reuse a subset
        diag_idx = rng.choice(lm_idx, min(100, len(lm_idx)), replace=False)

    X_lm = X[lm_idx]
    y_lm_pm = np.where(y[lm_idx] == 1, 1.0, -1.0)
    X_diag = X[diag_idx]
    y_diag_pm = np.where(y[diag_idx] == 1, 1.0, -1.0)

    params = fm.get_params().copy()
    velocity = np.zeros_like(params)
    n_p = len(params)
    kta_history: List[float] = []

    if verbose:
        Phi0 = get_statevectors_batch(fm, X_lm, params=params, n_jobs=n_jobs)
        kta0 = fidelity_kta(Phi0, y_lm_pm)
        Phi0d = get_statevectors_batch(fm, X_diag, params=params, n_jobs=n_jobs)
        kta0d = fidelity_kta(Phi0d, y_diag_pm)
        print(
            f"  [{fm.n_qubits}q, {n_p} params]  KTA_init={kta0:.5f} (diag={kta0d:.5f})"
        )
        kta_history.append(kta0)

    for it in range(n_iter):
        Phi_base = get_statevectors_batch(fm, X_lm, params=params, n_jobs=n_jobs)
        kta_base = fidelity_kta(Phi_base, y_lm_pm)

        perturbed = Parallel(n_jobs=n_jobs, backend="loky")(
            delayed(_kta_perturbed_fidelity)(i, params, epsilon, fm, X_lm, y_lm_pm)
            for i in range(n_p)
        )

        kta_plus_arr = np.array([p[0] for p in perturbed])
        kta_minus_arr = np.array([p[1] for p in perturbed])
        grad = (kta_plus_arr - kta_minus_arr) / (2.0 * epsilon)

        lr_t = lr * 0.5 * (1 + np.cos(np.pi * it / n_iter))
        velocity = momentum * velocity + lr_t * grad
        params = params + velocity
        kta_history.append(kta_base)

        if verbose and (it % 5 == 0 or it == n_iter - 1):
            Phi_diag = get_statevectors_batch(fm, X_diag, params=params, n_jobs=n_jobs)
            kta_diag = fidelity_kta(Phi_diag, y_diag_pm)
            print(
                f"  iter {it + 1:2d}/{n_iter}  KTA_lm={kta_base:.5f}  "
                f"KTA_diag={kta_diag:.5f}  |g|={np.linalg.norm(grad):.5f}"
            )

    fm.set_params(params)
    total_evals = n_iter * n_landmarks * (1 + 2 * n_p) + 2 * n_landmarks
    return params, kta_history, total_evals


def optimize_projected_kta(
    fm: DataReuploadingMap,
    X: np.ndarray,
    y: np.ndarray,
    gamma: float = 1.0,
    n_landmarks: int = 300,
    n_iter: int = 60,
    lr: float = 0.03,
    epsilon: float = 0.01,
    momentum: float = 0.9,
    n_jobs: int = -1,
    random_state: int = 42,
    verbose: bool = True,
) -> Tuple[np.ndarray, List[float], int]:
    """
    Maximize projected KTA via gradient ascent with cosine annealing.

    gamma is computed outside from 1/(n_proj_features * var(Z_sample))
    and passed in — this ensures the gamma used during optimization matches
    the gamma used during SVM training.

    n_landmarks=300 is sufficient for projected KTA (fewer needed than
    fidelity because the gradient landscape is less noisy — Z is in R^11
    not C^64).
    """
    if n_jobs == -1:
        n_jobs = multiprocessing.cpu_count()

    rng = np.random.default_rng(random_state)
    classes = np.unique(y)
    n_per = max(1, n_landmarks // len(classes))

    lm_idx = []
    for cls in classes:
        ci = np.where(y == cls)[0]
        lm_idx.extend(rng.choice(ci, min(n_per, len(ci)), replace=False).tolist())
    lm_idx = np.array(lm_idx[:n_landmarks])

    remaining = np.setdiff1d(np.arange(len(X)), lm_idx)
    if len(remaining) > 0:
        diag_idx = rng.choice(remaining, min(100, len(remaining)), replace=False)
    else:
        # All samples used as landmarks (n_train <= n_landmarks) — reuse a subset
        diag_idx = rng.choice(lm_idx, min(100, len(lm_idx)), replace=False)

    X_lm    = X[lm_idx]
    y_lm_pm = np.where(y[lm_idx] == 1, 1.0, -1.0)
    X_diag  = X[diag_idx]
    y_diag_pm = np.where(y[diag_idx] == 1, 1.0, -1.0)

    params   = fm.get_params().copy()
    velocity = np.zeros_like(params)
    n_p      = len(params)
    kta_history: List[float] = []

    if verbose:
        Phi0  = get_statevectors_batch(fm, X_lm,   params=params, n_jobs=n_jobs)
        Phi0d = get_statevectors_batch(fm, X_diag, params=params, n_jobs=n_jobs)
        Z0    = projected_features_from_statevectors_batch(Phi0,  fm.n_qubits)
        Z0d   = projected_features_from_statevectors_batch(Phi0d, fm.n_qubits)
        kta0  = projected_kta_from_features(Z0,  y_lm_pm,  gamma)
        kta0d = projected_kta_from_features(Z0d, y_diag_pm, gamma)
        print(f"  [{fm.n_qubits}q, {n_p} params, gamma={gamma:.4f}]"
              f"  KTA_init={kta0:.5f} (diag={kta0d:.5f})")
        kta_history.append(kta0)

    for it in range(n_iter):
        Phi_base = get_statevectors_batch(fm, X_lm, params=params, n_jobs=n_jobs)
        Z_base   = projected_features_from_statevectors_batch(Phi_base, fm.n_qubits)
        kta_base = projected_kta_from_features(Z_base, y_lm_pm, gamma)

        perturbed = Parallel(n_jobs=n_jobs, backend="loky")(
            delayed(_kta_perturbed_projected)(
                i, params, epsilon, fm, X_lm, y_lm_pm, gamma
            )
            for i in range(n_p)
        )

        kta_plus_arr  = np.array([p[0] for p in perturbed])
        kta_minus_arr = np.array([p[1] for p in perturbed])
        grad = (kta_plus_arr - kta_minus_arr) / (2.0 * epsilon)

        lr_t = lr * 0.5 * (1 + np.cos(np.pi * it / n_iter))
        velocity = momentum * velocity + lr_t * grad
        params   = params + velocity
        kta_history.append(kta_base)

        if verbose and (it % 5 == 0 or it == n_iter - 1):
            Phi_d = get_statevectors_batch(fm, X_diag, params=params, n_jobs=n_jobs)
            Z_d   = projected_features_from_statevectors_batch(Phi_d, fm.n_qubits)
            kta_d = projected_kta_from_features(Z_d, y_diag_pm, gamma)
            print(f"  iter {it+1:2d}/{n_iter}  KTA_lm={kta_base:.5f}"
                  f"  KTA_diag={kta_d:.5f}  |g|={np.linalg.norm(grad):.5f}")

    fm.set_params(params)
    total_evals = n_iter * n_landmarks * (1 + 2 * n_p) + 2 * n_landmarks
    return params, kta_history, total_evals
