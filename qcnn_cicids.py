import numpy as np
import time
from typing import Dict, Any, Optional, List, Tuple

from qulacs import QuantumState, ParametricQuantumCircuit, Observable
from sklearn.metrics import (
    f1_score,
    precision_score,
    recall_score,
    classification_report,
    confusion_matrix,
)
from tqdm import tqdm

from cicids_loader import load_cicids_data


# ═══════════════════════════════════════════════════════════════
#  QCNN Classifier
# ═══════════════════════════════════════════════════════════════


class QCNNClassifier:
    """
    Quantum Convolutional Neural Network for binary classification.

    The circuit is built once as a ``ParametricQuantumCircuit`` (Qulacs)
    and parameters are updated via ``set_parameter()`` – no circuit
    rebuild between evaluations.

    Parameters
    ----------
    n_qubits : int
        Number of qubits (= number of input features).
        Must be a power of 2 and ≥ 4.
    learning_rate : float
        Adam learning rate.
    n_epochs : int
        Maximum training epochs.
    batch_size : int
        Mini-batch size.
    l2_lambda : float
        L2 regularisation coefficient.
    dropout_rate : float
        Probability of zeroing each trainable gate angle per batch.
    threshold : float
        Initial decision threshold on P(attack).
    patience : int
        Early-stopping patience (epochs without val-loss improvement).
    random_state : int
        Random seed.
    verbose : bool
        Print training progress.
    """

    def __init__(
        self,
        n_qubits: int = 16,
        learning_rate: float = 0.01,
        n_epochs: int = 50,
        batch_size: int = 32,
        l2_lambda: float = 0.001,
        dropout_rate: float = 0.1,
        threshold: float = 0.5,
        patience: int = 10,
        random_state: int = 42,
        verbose: bool = True,
    ):
        assert n_qubits >= 4 and (n_qubits & (n_qubits - 1)) == 0, (
            "n_qubits must be a power of 2 and >= 4"
        )

        self.n_qubits = n_qubits
        self.learning_rate = learning_rate
        self.n_epochs = n_epochs
        self.batch_size = batch_size
        self.l2_lambda = l2_lambda
        self.dropout_rate = dropout_rate
        self.threshold = threshold
        self.patience = patience
        self.random_state = random_state
        self.verbose = verbose

        self._rng = np.random.RandomState(random_state)

        # Build the parametric circuit (structure only)
        self._build_circuit()

        # Initialise trainable parameters ∈ [0, 2π)
        self.params = self._rng.uniform(0, 2 * np.pi, size=self.n_trainable)

        # Pre-allocate quantum state (avoid repeated allocation)
        self._state = QuantumState(self.n_qubits)

        # Training history
        self.history: Dict[str, List[float]] = {
            "train_loss": [],
            "val_loss": [],
            "val_f1": [],
        }

    # ── circuit construction ──────────────────────────────────

    def _build_circuit(self):
        """
        Construct the full QCNN as a single ``ParametricQuantumCircuit``.

        Gate ordering (parametric indices):
            0 … n_qubits-1           → encoding RY gates
            n_qubits …               → trainable RY gates (conv + dense)
        """
        pc = ParametricQuantumCircuit(self.n_qubits)
        n_layers = int(np.log2(self.n_qubits)) - 1

        # ── Stage 1: Encoding layer ──
        # One parametric RY per qubit; angles set at forward time.
        for i in range(self.n_qubits):
            pc.add_parametric_RY_gate(i, 0.0)

        active = list(range(self.n_qubits))
        self._layer_meta: List[Dict[str, Any]] = []
        n_params = 0

        for layer_idx in range(n_layers):
            n_active = len(active)
            n_pairs = n_active // 2
            n_filters = n_pairs  # per spec: filters == pairs
            pairs = [(active[2 * p], active[2 * p + 1]) for p in range(n_pairs)]

            layer_n = 0

            # ── Convolutional sub-layer ──
            # n_filters independent sweeps, each touching every pair with a
            # 3-parameter two-qubit unitary:
            #   CNOT(q0,q1) → RY(q0,θ1) → RY(q1,θ2)
            #   → CNOT(q1,q0) → RY(q0,θ3) → CNOT(q0,q1)
            for _f in range(n_filters):
                for q0, q1 in pairs:
                    pc.add_CNOT_gate(q0, q1)
                    pc.add_parametric_RY_gate(q0, 0.0)  # θ1
                    pc.add_parametric_RY_gate(q1, 0.0)  # θ2
                    pc.add_CNOT_gate(q1, q0)
                    pc.add_parametric_RY_gate(q0, 0.0)  # θ3
                    pc.add_CNOT_gate(q0, q1)
                    layer_n += 3

            # ── Pooling sub-layer ──
            # CNOT from keep-qubit → discard-qubit.  Subsequent layers
            # operate only on keep-qubits; discarded qubits remain
            # entangled and contribute via the final measurement.
            for q_keep, q_discard in pairs:
                pc.add_CNOT_gate(q_keep, q_discard)

            active = [p[0] for p in pairs]
            self._layer_meta.append(
                {
                    "name": f"conv_pool_{layer_idx + 1}",
                    "qubits_in": n_active,
                    "qubits_out": len(active),
                    "n_filters": n_filters,
                    "n_pairs": n_pairs,
                    "n_params": layer_n,
                }
            )
            n_params += layer_n

        # ── Stage 8: Dense layer on final two qubits ──
        q0, q1 = active[0], active[1]
        pc.add_CNOT_gate(q0, q1)
        pc.add_parametric_RY_gate(q0, 0.0)  # α
        pc.add_parametric_RY_gate(q1, 0.0)  # β
        pc.add_CNOT_gate(q1, q0)
        pc.add_parametric_RY_gate(q0, 0.0)  # γ
        pc.add_parametric_RY_gate(q1, 0.0)  # δ
        pc.add_CNOT_gate(q0, q1)
        n_params += 4

        # ── Readout observable: ⟨Z⟩ on measurement qubit ──
        self._obs = Observable(self.n_qubits)
        self._obs.add_operator(1.0, f"Z {active[0]}")

        self._circuit = pc
        self._measurement_qubit = active[0]
        self.n_trainable = n_params
        self._n_encoding = self.n_qubits

    # ── forward pass ──────────────────────────────────────────

    def _forward_single(
        self,
        x: np.ndarray,
        params: np.ndarray,
        dropout_mask: Optional[np.ndarray] = None,
    ) -> float:
        """
        Single-sample forward pass.

        Returns
        -------
        float
            P(attack | x) = (1 − ⟨Z⟩) / 2, clipped to [ε, 1−ε].
        """
        # Set encoding angles (features already scaled to [0, 2π])
        for i in range(self._n_encoding):
            self._circuit.set_parameter(i, float(x[i]))

        # Set trainable parameters (with optional dropout)
        offset = self._n_encoding
        if dropout_mask is not None:
            for i in range(self.n_trainable):
                val = 0.0 if dropout_mask[i] else float(params[i])
                self._circuit.set_parameter(offset + i, val)
        else:
            for i in range(self.n_trainable):
                self._circuit.set_parameter(offset + i, float(params[i]))

        # Run circuit
        self._state.set_zero_state()
        self._circuit.update_quantum_state(self._state)

        # P(|1⟩) = (1 − ⟨Z⟩) / 2
        exp_z = self._obs.get_expectation_value(self._state)
        p_attack = (1.0 - exp_z) / 2.0
        return np.clip(p_attack, 1e-7, 1.0 - 1e-7)

    # ── loss functions ────────────────────────────────────────

    def _bce_batch(
        self,
        X: np.ndarray,
        y: np.ndarray,
        params: np.ndarray,
        dropout_mask: Optional[np.ndarray] = None,
    ) -> float:
        """Average binary cross-entropy over a batch (no L2)."""
        total = 0.0
        for i in range(len(X)):
            p = self._forward_single(X[i], params, dropout_mask)
            total += -(y[i] * np.log(p) + (1.0 - y[i]) * np.log(1.0 - p))
        return total / len(X)

    def _full_loss(
        self,
        X: np.ndarray,
        y: np.ndarray,
        params: np.ndarray,
        dropout_mask: Optional[np.ndarray] = None,
    ) -> float:
        """BCE + L2 regularisation."""
        return self._bce_batch(X, y, params, dropout_mask) + self.l2_lambda * float(
            np.sum(params**2)
        )

    # ── gradients (parameter-shift rule) ──────────────────────

    def _compute_gradients(
        self,
        X_batch: np.ndarray,
        y_batch: np.ndarray,
        params: np.ndarray,
        dropout_mask: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """
        Exact gradients via the parameter-shift rule:

            ∂L/∂θ_k = [ L(θ_k + π/2) − L(θ_k − π/2) ] / 2

        The L2 term is differentiated analytically (not through the
        circuit) to avoid bias from the parameter shift on polynomial
        terms.
        """
        grads = np.zeros(self.n_trainable)
        shift = np.pi / 2.0

        for k in range(self.n_trainable):
            # Skip dropped parameters (gradient = 0)
            if dropout_mask is not None and dropout_mask[k]:
                continue

            p_plus = params.copy()
            p_plus[k] += shift
            p_minus = params.copy()
            p_minus[k] -= shift

            loss_plus = self._bce_batch(X_batch, y_batch, p_plus, dropout_mask)
            loss_minus = self._bce_batch(X_batch, y_batch, p_minus, dropout_mask)
            grads[k] = (loss_plus - loss_minus) / 2.0

        # Analytical L2 gradient
        grads += 2.0 * self.l2_lambda * params
        return grads

    # ── training loop ─────────────────────────────────────────

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
    ) -> "QCNNClassifier":
        """
        Train the QCNN with Adam + parameter-shift rule.

        Parameters
        ----------
        X_train, y_train : arrays
            Training data.  Features should already be in [0, 2π].
            Labels should be 0 (normal) / 1 (attack).
        X_val, y_val : arrays, optional
            Validation set for early stopping and threshold tuning.
        """
        # Adam state
        m = np.zeros(self.n_trainable)
        v = np.zeros(self.n_trainable)
        beta1, beta2, eps_adam = 0.9, 0.999, 1e-8
        step = 0

        best_val_loss = np.inf
        best_params = self.params.copy()
        wait = 0

        n = len(X_train)
        n_batches = max(1, int(np.ceil(n / self.batch_size)))

        if self.verbose:
            evals_per_epoch = self.n_trainable * 2 * n + n  # param-shift + 1 fwd pass
            print(f"\nQCNN Training")
            print(f"  Qubits           : {self.n_qubits}")
            print(f"  Trainable params : {self.n_trainable}")
            print(f"  Training samples : {n}")
            print(f"  Batches / epoch  : {n_batches}")
            print(
                f"  Circuit evals / epoch (est.) : ~{evals_per_epoch:,}"
            )
            print(f"  Max epochs       : {self.n_epochs}")
            print(f"  Patience         : {self.patience}")
            print()

        for epoch in range(self.n_epochs):
            epoch_start = time.time()

            # Shuffle
            perm = self._rng.permutation(n)
            X_shuf = X_train[perm]
            y_shuf = y_train[perm]

            epoch_loss = 0.0

            pbar = tqdm(
                range(n_batches),
                desc=f"Epoch {epoch + 1:3d}/{self.n_epochs}",
                disable=not self.verbose,
                leave=False,
            )

            for b in pbar:
                step += 1
                s = b * self.batch_size
                e = min(s + self.batch_size, n)
                Xb, yb = X_shuf[s:e], y_shuf[s:e]

                # Quantum dropout mask
                dmask = (
                    (self._rng.random(self.n_trainable) < self.dropout_rate)
                    if self.dropout_rate > 0
                    else None
                )

                # Parameter-shift gradients
                grads = self._compute_gradients(Xb, yb, self.params, dmask)

                # Adam update
                m = beta1 * m + (1 - beta1) * grads
                v = beta2 * v + (1 - beta2) * grads**2
                m_hat = m / (1 - beta1**step)
                v_hat = v / (1 - beta2**step)
                self.params -= self.learning_rate * m_hat / (np.sqrt(v_hat) + eps_adam)

                batch_loss = self._full_loss(Xb, yb, self.params)
                epoch_loss += batch_loss
                pbar.set_postfix(loss=f"{batch_loss:.4f}")

            epoch_loss /= n_batches
            self.history["train_loss"].append(epoch_loss)

            # ── Validation ──
            line = f"  Epoch {epoch + 1:3d}:  train_loss={epoch_loss:.4f}"
            if X_val is not None and y_val is not None:
                val_loss = self._full_loss(X_val, y_val, self.params)
                y_vp = self.predict(X_val)
                vf1 = f1_score(y_val, y_vp, zero_division=0)
                self.history["val_loss"].append(val_loss)
                self.history["val_f1"].append(vf1)
                line += f"  val_loss={val_loss:.4f}  val_f1={vf1:.4f}"

                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    best_params = self.params.copy()
                    wait = 0
                else:
                    wait += 1

            elapsed = time.time() - epoch_start
            line += f"  [{elapsed:.0f}s]"

            if self.verbose:
                print(line)

            if wait >= self.patience:
                if self.verbose:
                    print(f"  → Early stopping (patience={self.patience})")
                self.params = best_params
                break

        if X_val is not None:
            self.params = best_params

        return self

    # ── inference ─────────────────────────────────────────────

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return P(attack) for each sample."""
        probs = np.empty(len(X))
        for i in tqdm(
            range(len(X)),
            desc="Inference",
            disable=not self.verbose,
            leave=False,
        ):
            probs[i] = self._forward_single(X[i], self.params)
        return probs

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Binary predictions using ``self.threshold``."""
        return (self.predict_proba(X) >= self.threshold).astype(int)

    def score(self, X: np.ndarray, y: np.ndarray) -> Dict[str, Any]:
        """Compute classification metrics on a test set."""
        probs = self.predict_proba(X)
        preds = (probs >= self.threshold).astype(int)
        return {
            "f1": f1_score(y, preds, zero_division=0),
            "precision": precision_score(y, preds, zero_division=0),
            "recall": recall_score(y, preds, zero_division=0),
            "confusion_matrix": confusion_matrix(y, preds),
            "probabilities": probs,
            "predictions": preds,
        }

    # ── threshold tuning ──────────────────────────────────────

    def tune_threshold(
        self,
        X_val: np.ndarray,
        y_val: np.ndarray,
        low: float = 0.30,
        high: float = 0.70,
        step: float = 0.01,
    ) -> Tuple[float, float]:
        """Grid-search the decision threshold on a validation set."""
        probs = self.predict_proba(X_val)
        best_f1, best_t = 0.0, 0.5
        for t in np.arange(low, high + step, step):
            f = f1_score(y_val, (probs >= t).astype(int), zero_division=0)
            if f > best_f1:
                best_f1 = f
                best_t = float(t)
        self.threshold = best_t
        if self.verbose:
            print(f"  Optimal threshold: {best_t:.3f}  (val F1={best_f1:.4f})")
        return best_t, best_f1

    # ── pretty-print ──────────────────────────────────────────

    def summary(self) -> str:
        """Human-readable architecture summary."""
        lines = [
            f"QCNNClassifier  (n_qubits={self.n_qubits})",
            f"  Encoding:            {self.n_qubits} RY gates  ({self.n_qubits} features)",
        ]
        for info in self._layer_meta:
            lines.append(
                f"  {info['name']:20s}: {info['qubits_in']:2d} → {info['qubits_out']:2d} qubits  "
                f"({info['n_filters']} filters × {info['n_pairs']} pairs = {info['n_params']} params)"
            )
        lines.append(f"  {'dense':20s}: 2 qubits  (4 params)")
        lines.append(f"  Readout qubit:       {self._measurement_qubit}")
        lines.append(f"  Total trainable:     {self.n_trainable}")
        return "\n".join(lines)


# ═══════════════════════════════════════════════════════════════
#  End-to-end runner
# ═══════════════════════════════════════════════════════════════


def run_qcnn(
    data_path: str = "data/raw/cicids/*.csv",
    n_qubits: int = 16,
    max_samples: int = 2000,
    n_epochs: int = 50,
    batch_size: int = 32,
    learning_rate: float = 0.01,
    l2_lambda: float = 0.001,
    dropout_rate: float = 0.1,
    patience: int = 10,
    test_ratio: float = 0.2,
    random_state: int = 42,
):
    """Load CIC-IDS-2017 data, train QCNN, evaluate, and print results."""
    print("=" * 60)
    print("QCNN FOR CIC-IDS-2017 BINARY CLASSIFICATION")
    print("=" * 60)

    # ── Load data ──
    data = load_cicids_data(
        data_path=data_path,
        n_features=n_qubits,  # select exactly n_qubits features via MI
        max_samples=max_samples,
        test_ratio=test_ratio,
        stratify_attack_types=True,
        attack_families=["dos", "port_scan", "web_attack", "infiltration"],
        split_by_file=False,
        random_state=random_state,
        verbose=True,
    )

    # Convert labels:  -1 (normal) / +1 (attack) → 0 / 1
    X_train = data["X_train"]
    X_val = data["X_val"]
    X_test = data["X_test"]
    y_train = (data["y_train"] == 1).astype(int)
    y_val = (data["y_val"] == 1).astype(int)
    y_test = (data["y_test"] == 1).astype(int)
    feature_names = data.get("feature_names", [f"F{i}" for i in range(X_train.shape[1])])

    # Scale features [0, 1] → [0, 2π] for angle encoding
    X_train = X_train * 2 * np.pi
    X_val = X_val * 2 * np.pi
    X_test = X_test * 2 * np.pi

    print(f"\nTraining samples : {len(X_train)}")
    print(f"Validation       : {len(X_val)}")
    print(f"Test             : {len(X_test)}")
    print(f"Features (qubits): {n_qubits}")
    print(f"Selected features: {feature_names[:5]}...")
    print(f"Train class dist : Normal={np.sum(y_train == 0)}, Attack={np.sum(y_train == 1)}")
    print(f"Test  class dist : Normal={np.sum(y_test == 0)},  Attack={np.sum(y_test == 1)}")

    # ── Build & train ──
    qcnn = QCNNClassifier(
        n_qubits=n_qubits,
        learning_rate=learning_rate,
        n_epochs=n_epochs,
        batch_size=batch_size,
        l2_lambda=l2_lambda,
        dropout_rate=dropout_rate,
        patience=patience,
        random_state=random_state,
        verbose=True,
    )
    print(f"\n{qcnn.summary()}")

    t0 = time.time()
    qcnn.fit(X_train, y_train, X_val, y_val)
    train_time = time.time() - t0
    print(f"\nTraining time: {train_time:.1f}s")

    # ── Tune threshold on validation set ──
    print("\nThreshold tuning on validation set:")
    qcnn.tune_threshold(X_val, y_val)

    # ── Evaluate on test set ──
    print("\n" + "=" * 60)
    print("TEST SET EVALUATION")
    print("=" * 60)

    results = qcnn.score(X_test, y_test)

    print(f"\nF1 Score  : {results['f1']:.4f}")
    print(f"Precision : {results['precision']:.4f}")
    print(f"Recall    : {results['recall']:.4f}")
    print(f"\nConfusion Matrix:\n{results['confusion_matrix']}")
    print(
        f"\n{classification_report(y_test, results['predictions'], target_names=['Normal', 'Attack'])}"
    )

    print("=" * 60)
    print(f"Training time : {train_time:.1f}s")
    print(f"F1 score      : {results['f1'] * 100:.2f}%")
    print("=" * 60)

    return results, qcnn


# ═══════════════════════════════════════════════════════════════
#  CLI entry-point
# ═══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Train QCNN on CIC-IDS-2017")
    parser.add_argument("--n-qubits", type=int, default=8, help="Number of qubits / features")
    parser.add_argument("--max-samples", type=int, default=2000, help="Maximum dataset samples")
    parser.add_argument("--epochs", type=int, default=50, help="Training epochs")
    parser.add_argument("--batch-size", type=int, default=32, help="Mini-batch size")
    parser.add_argument("--lr", type=float, default=0.01, help="Learning rate")
    parser.add_argument("--l2", type=float, default=0.001, help="L2 regularisation")
    parser.add_argument("--dropout", type=float, default=0.1, help="Quantum dropout rate")
    parser.add_argument("--patience", type=int, default=10, help="Early-stopping patience")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    results, model = run_qcnn(
        data_path="data/raw/cicids/*.csv",
        n_qubits=args.n_qubits,
        max_samples=args.max_samples,
        n_epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        l2_lambda=args.l2,
        dropout_rate=args.dropout,
        patience=args.patience,
        random_state=args.seed,
    )
