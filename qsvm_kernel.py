"""Quantum primitive layer: circuits, statevectors, kernel math, KTA optimizer.

Everything in this module is model-agnostic. The SVM classes in
``qsvm_model.py`` combine these pieces into full classifiers.

Contents
--------
* Feature maps: ``DataReuploadingMap`` (trainable, used in the paper) and
  ``IQPFeatureMap`` (parameter-free baseline).
* Per-group preprocessing helpers (scaling, IQR feature scaling,
  correlation-based entanglement).
* Statevector simulation with Qulacs, parallelised over samples.
* Kernels: fidelity kernel and projected (RBF-on-Pauli-expectations) kernel.
* Kernel-target alignment (KTA) and finite-difference KTA optimizers.
"""

from __future__ import annotations

import multiprocessing
from typing import Callable, List, Optional, Tuple

import numpy as np
from joblib import Parallel, delayed
from qulacs import QuantumCircuit, QuantumState
from sklearn.preprocessing import MinMaxScaler
from tqdm import tqdm


# Number of trainable rotation angles per qubit per layer (RX, RY, RZ).
ROTATIONS_PER_QUBIT = 3


def _resolve_n_jobs(n_jobs: int) -> int:
    """Translate joblib's ``-1`` ("all cores") into an explicit CPU count."""
    return multiprocessing.cpu_count() if n_jobs == -1 else n_jobs


def _to_plus_minus(y: np.ndarray) -> np.ndarray:
    """Map binary labels {0, 1} to {-1.0, +1.0} (as required by KTA)."""
    return np.where(y == 1, 1.0, -1.0)


# ─────────────────────────────────────────────────────────────────────────────
# Feature maps
# ─────────────────────────────────────────────────────────────────────────────

class DataReuploadingMap:
    """
    Data-reuploading feature map used for every feature group.

    Circuit (see Fig. 2 of the paper)::

        H on every qubit
        repeat n_layers times:
            RX(θx) RY(θy) RZ(θz)          trainable, per qubit
            RZ(x_q·α_q) RX(x_q·α_q)       data encoding, per qubit
            CNOT entangling layer          linear / circular / full / custom pairs

    Parameters are stored as ``rotation_params`` with shape
    ``(n_layers, n_qubits, 3)`` and ``feature_scaling`` (the α vector) with
    shape ``(n_qubits,)``. ``get_params``/``set_params`` flatten them into a
    single vector for the KTA optimizer.
    """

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
        self.rotation_params = rng.uniform(
            0.0, np.pi, (n_layers, n_qubits, ROTATIONS_PER_QUBIT)
        )

        if feature_scaling_vec is not None:
            self.feature_scaling = np.asarray(feature_scaling_vec, dtype=float).copy()
        else:
            self.feature_scaling = np.full(n_qubits, np.pi, dtype=float)

    # ── Parameter vector packing ─────────────────────────────────────────────

    @property
    def _n_rotation_params(self) -> int:
        return self.n_layers * self.n_qubits * ROTATIONS_PER_QUBIT

    @property
    def n_params(self) -> int:
        return self._n_rotation_params + self.n_qubits

    def _unpack(self, params: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Split a flat parameter vector into (rotation angles, feature scaling)."""
        n_rot = self._n_rotation_params
        rotations = params[:n_rot].reshape(self.n_layers, self.n_qubits, ROTATIONS_PER_QUBIT)
        return rotations, params[n_rot:]

    def get_params(self) -> np.ndarray:
        return np.concatenate([self.rotation_params.ravel(), self.feature_scaling])

    def set_params(self, params: np.ndarray) -> None:
        rotations, scaling = self._unpack(params)
        self.rotation_params = rotations
        self.feature_scaling = scaling.copy()

    # ── Circuit construction ─────────────────────────────────────────────────

    def _entangling_cnots(self) -> List[Tuple[int, int]]:
        """(control, target) pairs for one entangling layer."""
        n = self.n_qubits
        if self.entanglement_pairs is not None:
            return [(int(c), int(t)) for (c, t) in self.entanglement_pairs]
        if self.entanglement == "linear":
            return [(q, q + 1) for q in range(n - 1)]
        if self.entanglement == "circular":
            pairs = [(q, q + 1) for q in range(n - 1)]
            if n > 1:
                pairs.append((n - 1, 0))
            return pairs
        if self.entanglement == "full":
            return [(q1, q2) for q1 in range(n) for q2 in range(q1 + 1, n)]
        return []  # unknown mode → no entangling gates

    def encode(self, x: np.ndarray, params: Optional[np.ndarray] = None) -> QuantumCircuit:
        """Build the circuit for one sample ``x`` (optionally with override ``params``)."""
        if params is not None:
            rot, scaling = self._unpack(params)
        else:
            rot, scaling = self.rotation_params, self.feature_scaling

        circuit = QuantumCircuit(self.n_qubits)
        for q in range(self.n_qubits):
            circuit.add_H_gate(q)

        cnots = self._entangling_cnots()
        for layer in range(self.n_layers):
            # Trainable rotations
            for q in range(self.n_qubits):
                circuit.add_RX_gate(q, float(rot[layer, q, 0]))
                circuit.add_RY_gate(q, float(rot[layer, q, 1]))
                circuit.add_RZ_gate(q, float(rot[layer, q, 2]))

            # Data encoding on two non-commuting axes
            for q in range(self.n_qubits):
                angle = float(x[q] * scaling[q])
                circuit.add_RZ_gate(q, angle)
                circuit.add_RX_gate(q, angle)

            for (ctrl, tgt) in cnots:
                circuit.add_CNOT_gate(ctrl, tgt)

        return circuit

    def circuit_cost(self) -> dict:
        """Gate counts and depth for the full circuit (logical, before transpiling)."""
        n_q = self.n_qubits
        n_l = self.n_layers

        cnot_per_layer = len(self._entangling_cnots())
        single_qubit = n_q + n_l * n_q * 5  # H layer + (3 trainable + 2 encoding) per layer
        two_qubit = n_l * cnot_per_layer

        return {
            "single_qubit_gates": single_qubit,
            "two_qubit_gates": two_qubit,
            "total_gates": single_qubit + two_qubit,
            "circuit_depth": n_l * (n_q * 5 + cnot_per_layer) + n_q,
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
        for q in range(self.n_qubits):
            circuit.add_H_gate(q)
        for q in range(self.n_qubits):
            circuit.add_RZ_gate(q, float(x[q] * self.scale))
        for q in range(self.n_qubits - 1):
            circuit.add_CNOT_gate(q, q + 1)
            circuit.add_RZ_gate(q + 1, float(x[q] * x[q + 1] * self.scale))
            circuit.add_CNOT_gate(q, q + 1)
        for q in range(self.n_qubits):
            circuit.add_H_gate(q)
        return circuit

    def get_statevector(self, x: np.ndarray) -> np.ndarray:
        state = QuantumState(self.n_qubits)
        self.encode(x).update_quantum_state(state)
        return state.get_vector().copy()

    def get_statevectors_batch(self, X: np.ndarray, n_jobs: int = -1) -> np.ndarray:
        results = Parallel(n_jobs=_resolve_n_jobs(n_jobs), backend="loky")(
            delayed(self.get_statevector)(X[i]) for i in range(len(X))
        )
        return np.array(results, dtype=np.complex128)


# ─────────────────────────────────────────────────────────────────────────────
# Per-group preprocessing
# ─────────────────────────────────────────────────────────────────────────────

def compute_iqr_scaling(X_group: np.ndarray, scale: float = np.pi) -> np.ndarray:
    """Per-feature encoding scale α_q = clip(π / IQR_q, 0.1, 10π) (paper Eq. 4)."""
    iqr = np.percentile(X_group, 75, axis=0) - np.percentile(X_group, 25, axis=0)
    iqr = np.where(iqr < 1e-6, 1.0, iqr)
    return np.clip(scale / iqr, 0.1, 10.0 * np.pi)


def build_correlation_entanglement(
    X_group: np.ndarray,
    n_qubits: int,
    threshold: float = 0.3,
) -> List[Tuple[int, int]]:
    """CNOT pairs = linear backbone plus every pair with |Pearson r| > threshold."""
    edges: set = {(q, q + 1) for q in range(n_qubits - 1)}  # guaranteed connectivity
    if X_group.shape[0] >= 4 and n_qubits >= 2:
        corr = np.nan_to_num(np.corrcoef(X_group.T), nan=0.0)
        for i in range(n_qubits):
            for j in range(i + 1, n_qubits):
                if abs(corr[i, j]) > threshold:
                    edges.add((i, j))
    return list(edges)


class GroupPreprocessor:
    """Select one feature group's columns, clean non-finite values, min-max scale to [0, 1]."""

    def __init__(self, feature_indices: List[int]):
        self.feature_indices = feature_indices
        self._scaler = MinMaxScaler(feature_range=(0.0, 1.0))

    def _select(self, X: np.ndarray) -> np.ndarray:
        return np.nan_to_num(X[:, self.feature_indices], nan=0.0, posinf=0.0, neginf=0.0)

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self._scaler.fit_transform(self._select(X))

    def transform(self, X: np.ndarray) -> np.ndarray:
        return self._scaler.transform(self._select(X))


# ─────────────────────────────────────────────────────────────────────────────
# Statevector simulation
# ─────────────────────────────────────────────────────────────────────────────

def get_statevector(
    fm: DataReuploadingMap,
    x: np.ndarray,
    params: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Simulate ``fm`` on one sample and return the 2**n_qubits statevector."""
    state = QuantumState(fm.n_qubits)
    fm.encode(x, params=params).update_quantum_state(state)
    return state.get_vector().copy()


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
    indices = range(len(X))
    if show_progress:
        indices = tqdm(indices, desc=desc, leave=False)

    results = Parallel(n_jobs=_resolve_n_jobs(n_jobs), backend="loky")(
        delayed(get_statevector)(fm, X[i], params) for i in indices
    )
    return np.array(results, dtype=np.complex128)


# ─────────────────────────────────────────────────────────────────────────────
# Kernels
# ─────────────────────────────────────────────────────────────────────────────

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
    return np.abs(Phi_X @ Phi_Y.conj().T) ** 2


# Which Pauli expectations each observable set contains (paper Table I).
OBSERVABLE_SETS_WITH_XY = ("XYZ", "XYZ_ZZadj", "XYZ_ZZall")
OBSERVABLE_SETS_WITH_ADJ_ZZ = ("ZZZ_adj", "XYZ_ZZadj")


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
      - "XYZ_ZZadj": (4*n_qubits - 1,)
      - "XYZ_ZZall": (3*n_qubits + n_qubits*(n_qubits-1)//2,)

    Feature order:
      - "ZZZ_adj"  : [<Z_q>, <Z_q Z_{q+1}>]
      - "XYZ"      : [<Z_q>, <X_q>, <Y_q>]
      - "XYZ_ZZadj": [<Z_q>, <X_q>, <Y_q>, <Z_q Z_{q+1}>]
      - "XYZ_ZZall": [<Z_q>, <X_q>, <Y_q>, <Z_i Z_j>] for all i<j

    Z-type expectations come from basis-state probabilities; X and Y come
    from amplitude cross-terms between basis states differing at qubit q.
    """
    probs = np.abs(phi) ** 2
    n_basis = len(probs)

    # z_vals[i, q] = eigenvalue (+1 / -1) of Z_q on computational basis state i
    bit_matrix = np.array(
        [[(i >> q) & 1 for q in range(n_qubits)] for i in range(n_basis)],
        dtype=np.float64,
    )
    z_vals = 1.0 - 2.0 * bit_matrix

    parts = [probs @ z_vals]  # <Z_q> — present in every set

    if observable_set in OBSERVABLE_SETS_WITH_XY:
        x_exp = np.zeros(n_qubits)
        y_exp = np.zeros(n_qubits)
        for q in range(n_qubits):
            flip = 1 << q
            for i in range(n_basis):
                if not ((i >> q) & 1):
                    cross = phi[i].conj() * phi[i ^ flip]
                    x_exp[q] += 2.0 * cross.real
                    y_exp[q] += 2.0 * cross.imag
        parts.append(x_exp)
        parts.append(y_exp)

    if observable_set in OBSERVABLE_SETS_WITH_ADJ_ZZ:
        parts.append(np.array(
            [probs @ (z_vals[:, q] * z_vals[:, q + 1]) for q in range(n_qubits - 1)]
        ))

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
    Apply ``projected_features_from_statevector`` to every row of ``Phi``.

    Returns float64 array of shape (n_samples, n_features), where n_features
    depends on observable_set. No circuit simulation happens here.
    """
    return np.array(
        [projected_features_from_statevector(phi, n_qubits, observable_set) for phi in Phi],
        dtype=np.float64,
    )


def projected_feature_flops(n_qubits: int, n_samples: int) -> dict:
    """
    FLOPs for projected_features_from_statevectors_batch (Z + adjacent-ZZ case).
    Per sample over a basis of 2^n_qubits elements:
      abs^2 for probs, z_vals construction, n dot products for <Z_q>,
      (n-1) element-wise products + dot products for <Z_q Z_{q+1}>.
    """
    basis = 2 ** n_qubits
    per_sample = (
        basis                          # abs^2 -> probs
        + basis * n_qubits             # z_vals construction
        + basis * n_qubits             # probs @ z_vals (single-qubit Z)
        + basis * (n_qubits - 1) * 2   # probs @ (z_q * z_{q+1}) (ZZ correlators)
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
    """RBF kernel on projected features: K[i,j] = exp(-gamma * ||Z_X[i] - Z_Y[j]||²).

    This is the projected quantum kernel of Huang et al. 2021; gamma is the bandwidth.
    """
    if Z_Y is None:
        Z_Y = Z_X
    sq_norms_x = np.sum(Z_X ** 2, axis=1)
    sq_norms_y = np.sum(Z_Y ** 2, axis=1)
    sq_dists = sq_norms_x[:, None] + sq_norms_y[None, :] - 2.0 * (Z_X @ Z_Y.T)
    sq_dists = np.maximum(sq_dists, 0.0)  # clip tiny negatives from round-off
    return np.exp(-gamma * sq_dists)


# ─────────────────────────────────────────────────────────────────────────────
# Kernel-target alignment
# ─────────────────────────────────────────────────────────────────────────────

def kernel_target_alignment(K: np.ndarray, y_pm: np.ndarray) -> float:
    """KTA = <K, yy^T>_F / (n * ||K||_F). y_pm must be ±1."""
    num = float(np.sum(K * np.outer(y_pm, y_pm)))
    denom = float(len(y_pm) * np.linalg.norm(K, "fro"))
    return num / denom if denom > 1e-12 else 0.0


def projected_kta_from_features(Z: np.ndarray, y_pm: np.ndarray, gamma: float) -> float:
    """KTA of the projected RBF kernel built from feature matrix Z."""
    return kernel_target_alignment(projected_kernel_from_features(Z, gamma=gamma), y_pm)


def fidelity_kta(Phi: np.ndarray, y_pm: np.ndarray) -> float:
    """KTA of the fidelity kernel built from statevectors Phi."""
    return kernel_target_alignment(fidelity_kernel_from_statevectors(Phi), y_pm)


def stratified_landmark_indices(
    y: np.ndarray, n_landmarks: int, rng: np.random.Generator
) -> np.ndarray:
    """Draw ~n_landmarks/n_classes samples from each class (without replacement)."""
    classes = np.unique(y)
    n_per_class = max(1, n_landmarks // len(classes))
    idx: List[int] = []
    for cls in classes:
        cls_idx = np.where(y == cls)[0]
        idx.extend(rng.choice(cls_idx, min(n_per_class, len(cls_idx)), replace=False).tolist())
    return np.array(idx[:n_landmarks])


# ── KTA objectives, evaluated at an explicit parameter vector ───────────────
# These are module-level (not closures) so joblib can ship them to workers.

def _fidelity_kta_at(fm, X, y_pm, params, n_jobs):
    Phi = get_statevectors_batch(fm, X, params=params, n_jobs=n_jobs)
    return fidelity_kta(Phi, y_pm)


def _projected_kta_at(fm, X, y_pm, params, n_jobs, gamma):
    Phi = get_statevectors_batch(fm, X, params=params, n_jobs=n_jobs)
    Z = projected_features_from_statevectors_batch(Phi, fm.n_qubits, "ZZZ_adj")
    return projected_kta_from_features(Z, y_pm, gamma)


def _centered_difference(
    kta_at: Callable, param_idx: int, params: np.ndarray, epsilon: float,
    fm: DataReuploadingMap, X_lm: np.ndarray, y_pm: np.ndarray, *extra,
) -> Tuple[float, float]:
    """Return (KTA(params + ε·e_i), KTA(params − ε·e_i)) for one parameter index i."""
    p_plus = params.copy()
    p_plus[param_idx] += epsilon
    p_minus = params.copy()
    p_minus[param_idx] -= epsilon
    return (
        kta_at(fm, X_lm, y_pm, p_plus, 1, *extra),
        kta_at(fm, X_lm, y_pm, p_minus, 1, *extra),
    )


def _optimize_kta(
    kta_at: Callable,
    extra_args: tuple,
    header_extra: str,
    fm: DataReuploadingMap,
    X: np.ndarray,
    y: np.ndarray,
    n_landmarks: int,
    n_iter: int,
    lr: float,
    epsilon: float,
    momentum: float,
    n_jobs: int,
    random_state: int,
    verbose: bool,
) -> Tuple[np.ndarray, List[float], int]:
    """
    Shared gradient-ascent loop for both KTA optimizers.

    * KTA is evaluated on a stratified landmark subset (for speed).
    * A separate held-out "diagnostic" subset is only used for printing.
    * Gradients use centered finite differences, one parameter per worker.
    * Updates use momentum with a cosine-annealed learning rate.

    The optimized parameters are written back into ``fm`` before returning.
    """
    n_jobs = _resolve_n_jobs(n_jobs)
    rng = np.random.default_rng(random_state)

    lm_idx = stratified_landmark_indices(y, n_landmarks, rng)
    remaining = np.setdiff1d(np.arange(len(X)), lm_idx)
    if len(remaining) > 0:
        diag_idx = rng.choice(remaining, min(100, len(remaining)), replace=False)
    else:
        # All samples used as landmarks (n_train <= n_landmarks) — reuse a subset
        diag_idx = rng.choice(lm_idx, min(100, len(lm_idx)), replace=False)

    X_lm, y_lm_pm = X[lm_idx], _to_plus_minus(y[lm_idx])
    X_diag, y_diag_pm = X[diag_idx], _to_plus_minus(y[diag_idx])

    params = fm.get_params().copy()
    velocity = np.zeros_like(params)
    n_p = len(params)
    kta_history: List[float] = []

    if verbose:
        kta0 = kta_at(fm, X_lm, y_lm_pm, params, n_jobs, *extra_args)
        kta0_diag = kta_at(fm, X_diag, y_diag_pm, params, n_jobs, *extra_args)
        print(f"  [{fm.n_qubits}q, {n_p} params{header_extra}]"
              f"  KTA_init={kta0:.5f} (diag={kta0_diag:.5f})")
        kta_history.append(kta0)

    for it in range(n_iter):
        kta_base = kta_at(fm, X_lm, y_lm_pm, params, n_jobs, *extra_args)

        perturbed = Parallel(n_jobs=n_jobs, backend="loky")(
            delayed(_centered_difference)(
                kta_at, i, params, epsilon, fm, X_lm, y_lm_pm, *extra_args
            )
            for i in range(n_p)
        )
        kta_plus = np.array([p[0] for p in perturbed])
        kta_minus = np.array([p[1] for p in perturbed])
        grad = (kta_plus - kta_minus) / (2.0 * epsilon)

        lr_t = lr * 0.5 * (1 + np.cos(np.pi * it / n_iter))  # cosine annealing
        velocity = momentum * velocity + lr_t * grad
        params = params + velocity
        kta_history.append(kta_base)

        if verbose and (it % 5 == 0 or it == n_iter - 1):
            kta_diag = kta_at(fm, X_diag, y_diag_pm, params, n_jobs, *extra_args)
            print(f"  iter {it + 1:2d}/{n_iter}  KTA_lm={kta_base:.5f}"
                  f"  KTA_diag={kta_diag:.5f}  |g|={np.linalg.norm(grad):.5f}")

    fm.set_params(params)
    total_evals = n_iter * n_landmarks * (1 + 2 * n_p) + 2 * n_landmarks
    return params, kta_history, total_evals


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

    Returns (params, kta_history, total_evals).
    """
    return _optimize_kta(
        _fidelity_kta_at, (), "",
        fm, X, y, n_landmarks, n_iter, lr, epsilon, momentum,
        n_jobs, random_state, verbose,
    )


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
    Maximize KTA of the projected (Z + adjacent ZZ) kernel.

    ``gamma`` is computed by the caller as 1/(n_proj_features * var(Z_sample))
    so the bandwidth used during optimization matches SVM training.

    Projected KTA is cheaper than fidelity KTA: each perturbation costs
    2 * n_landmarks circuit runs, and fewer landmarks are needed because the
    projected features live in R^11 rather than C^64.

    Returns (params, kta_history, total_evals).
    """
    return _optimize_kta(
        _projected_kta_at, (gamma,), f", gamma={gamma:.4f}",
        fm, X, y, n_landmarks, n_iter, lr, epsilon, momentum,
        n_jobs, random_state, verbose,
    )
