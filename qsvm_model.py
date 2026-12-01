"""Grouped quantum-kernel SVM classifiers.

Three models share the same high-level recipe:

1. Split the input features into groups (see ``grouping.py``) and give each
   group its own small circuit (one qubit per feature).
2. Build a kernel from the per-group circuits.
3. Fit a class-balanced SVM and tune its decision threshold on validation F1.

Models
------
* ``ProjectedKernelQSVM`` — the model studied in the paper. Measures a chosen
  set of Pauli observables per group, concatenates them, and uses an RBF
  kernel on the result.
* ``FidelityKernelQSVM`` — sum of per-group state-overlap kernels.
* ``IQPKernelQSVM`` — fidelity kernel with a parameter-free IQP circuit.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
from sklearn.metrics import (
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.utils.class_weight import compute_class_weight

from qsvm_kernel import (
    DataReuploadingMap,
    GroupPreprocessor,
    IQPFeatureMap,
    build_correlation_entanglement,
    compute_iqr_scaling,
    fidelity_kernel_from_statevectors,
    fidelity_kta,
    get_statevectors_batch,
    optimize_fidelity_kta,
    optimize_projected_kta,
    projected_features_from_statevectors_batch,
    projected_kta_from_features,
    stratified_landmark_indices,
)

DEFAULT_OBSERVABLE_SETS = ("ZZZ_adj", "XYZ", "XYZ_ZZadj", "XYZ_ZZall")

# Fraction of the training data held out for threshold tuning when the caller
# does not provide an explicit validation set.
_AUTO_VAL_FRACTION = 0.15

# Number of candidate thresholds scanned between min and max validation score.
_N_THRESHOLDS = 141


# ─────────────────────────────────────────────────────────────────────────────
# Shared helpers
# ─────────────────────────────────────────────────────────────────────────────

def _split_off_validation(X_train, y_train, X_val, y_val, random_state):
    """Return (X_train, X_val, y_train, y_val), carving out a val split if none was given."""
    if X_val is None:
        X_train, X_val, y_train, y_val = train_test_split(
            X_train, y_train,
            test_size=_AUTO_VAL_FRACTION,
            stratify=y_train,
            random_state=random_state,
        )
    return X_train, X_val, y_train, y_val


def _balanced_svc(y_train: np.ndarray, C: float, **svc_kwargs) -> SVC:
    """An SVC with explicit 'balanced' class weights computed from ``y_train``."""
    classes = np.unique(y_train)
    weights = compute_class_weight("balanced", classes=classes, y=y_train)
    return SVC(C=C, class_weight=dict(zip(classes, weights)), **svc_kwargs)


def _tune_threshold(scores_val: np.ndarray, y_val: np.ndarray) -> Tuple[float, float]:
    """Scan decision thresholds and return (best validation F1, best threshold)."""
    best_f1, best_thr = -1.0, 0.0
    for thr in np.linspace(scores_val.min(), scores_val.max(), _N_THRESHOLDS):
        f1 = f1_score(y_val, (scores_val > thr).astype(int))
        if f1 > best_f1:
            best_f1, best_thr = f1, thr
    return best_f1, best_thr


def _metrics(y_true, y_pred, scores, with_confusion: bool = True) -> Dict:
    """Standard classification metrics used by every model's ``score``."""
    result = {
        "f1": f1_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred),
        "recall": recall_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "roc_auc": roc_auc_score(y_true, scores),
    }
    if with_confusion:
        result["confusion_matrix"] = confusion_matrix(y_true, y_pred)
    return result


def _build_feature_map(
    cfg: Dict,
    group_idx: int,
    X_train_group: np.ndarray,
    n_layers: int,
    use_iqr_scaling: bool,
    entanglement_mode: str,
    correlation_threshold: float,
    random_state: int,
) -> DataReuploadingMap:
    """
    Construct the (untrained) data-reuploading circuit for one feature group.

    With ``entanglement_mode == "correlation"`` the CNOT pairs are derived
    from feature correlations in this group; otherwise any explicit
    ``entanglement_pairs`` in ``cfg`` (e.g. from MST grouping) are used.
    """
    n_qubits = len(cfg["features"])
    iqr_alpha = compute_iqr_scaling(X_train_group) if use_iqr_scaling else None

    if entanglement_mode == "correlation":
        ent_pairs = build_correlation_entanglement(
            X_train_group, n_qubits, correlation_threshold
        )
        entanglement = "linear"  # ignored when ent_pairs is set; just a label
    else:
        ent_pairs = cfg.get("entanglement_pairs", None)
        entanglement = entanglement_mode

    return DataReuploadingMap(
        n_qubits=n_qubits,
        n_layers=n_layers,
        entanglement=entanglement,
        entanglement_pairs=ent_pairs,
        seed=random_state + group_idx,
        feature_scaling_vec=iqr_alpha,
    )


def _kta_diagnostics(
    model, kta_type: str, min_history_len: int
) -> List[Dict]:
    """Per-group KTA summary records (shared by fidelity and projected models)."""
    result = []
    for g, cfg in enumerate(model.feature_groups):
        history = model.kta_histories[g] if g < len(model.kta_histories) else [0.0]
        kta_init = model.kta_initial[g] if g < len(model.kta_initial) else 0.0
        kta_fin = model.kta_final[g] if g < len(model.kta_final) else 0.0

        # Area under the KTA trajectory, normalised by the starting value.
        if abs(kta_init) < 1e-10 or len(history) < min_history_len:
            kta_norm_auc = 0.0
        else:
            kta_norm_auc = float(np.trapz(history)) / (kta_init * len(history))

        result.append({
            "group_name": cfg["name"],
            "kta_type": kta_type,
            "kta_initial": kta_init,
            "kta_final": kta_fin,
            "kta_improvement": kta_fin - kta_init,
            "kta_normalized_auc": kta_norm_auc,
            "kta_history": history,
            "group_cmi_score": (
                model.group_cmi_scores[g] if g < len(model.group_cmi_scores) else None
            ),
            "n_features": len(cfg["features"]),
        })
    return result


def _print_banner(text: str) -> None:
    print(f"\n{'=' * 55}")
    print(text)
    print(f"{'=' * 55}")


# ─────────────────────────────────────────────────────────────────────────────
# Fidelity kernel
# ─────────────────────────────────────────────────────────────────────────────

class FidelityKernelQSVM:
    """
    Grouped fidelity quantum kernel SVM for binary anomaly detection.

    Runs one (optionally KTA-optimized) circuit per feature group, builds a
    sum kernel across groups, then fits a precomputed-kernel SVC with
    threshold tuning on validation.
    """

    def __init__(
        self,
        feature_groups: List[Dict],
        C: float = 10.0,
        kta_n_landmarks: int = 500,
        kta_n_iter: int = 60,
        kta_lr: float = 0.03,
        kta_epsilon: float = 0.01,
        kta_momentum: float = 0.9,
        use_kta: bool = True,
        use_iqr_scaling: bool = False,
        entanglement_mode: str = "circular",
        correlation_threshold: float = 0.3,
        observable_set: str = "ZZZ_adj",
        n_jobs: int = -1,
        random_state: int = 42,
        verbose: bool = True,
    ):
        self.feature_groups = feature_groups
        self.C = C
        self.kta_n_landmarks = kta_n_landmarks
        self.kta_n_iter = kta_n_iter
        self.kta_lr = kta_lr
        self.kta_epsilon = kta_epsilon
        self.kta_momentum = kta_momentum
        self.use_kta = use_kta
        self.use_iqr_scaling = use_iqr_scaling
        self.entanglement_mode = entanglement_mode
        self.correlation_threshold = correlation_threshold
        self.observable_set = observable_set  # unused here; kept for a uniform interface
        self.n_jobs = n_jobs
        self.random_state = random_state
        self.verbose = verbose

        self._feature_maps: List[DataReuploadingMap] = []
        self._preprocessors: List[GroupPreprocessor] = []
        self._Phi_train_list: List[np.ndarray] = []
        self._svm: Optional[SVC] = None
        self._threshold: float = 0.5
        self._last_scores: Optional[np.ndarray] = None
        self.kta_total_evals: int = 0
        self.circuit_costs: List[dict] = []

        # KTA diagnostics — filled during fit()
        self.kta_histories: List[List[float]] = []
        self.kta_initial: List[float] = []
        self.kta_final: List[float] = []
        self.group_cmi_scores: List[float] = []  # filled externally by experiment runner

    def _get_group_statevectors(self, X_groups: List[np.ndarray]) -> List[np.ndarray]:
        return [
            get_statevectors_batch(
                fm, X_g,
                n_jobs=self.n_jobs,
                show_progress=self.verbose,
                desc=f"SV[{self.feature_groups[g]['name']}]",
            )
            for g, (fm, X_g) in enumerate(zip(self._feature_maps, X_groups))
        ]

    @staticmethod
    def _combine_kernels(
        Phi_list_X: List[np.ndarray],
        Phi_list_Y: Optional[List[np.ndarray]] = None,
    ) -> np.ndarray:
        """Sum kernel across groups: K = K_1 + K_2 + ... + K_G."""
        if Phi_list_Y is None:
            Phi_list_Y = Phi_list_X
        return sum(
            fidelity_kernel_from_statevectors(Phi_X, Phi_Y)
            for Phi_X, Phi_Y in zip(Phi_list_X, Phi_list_Y)
        )

    def _optimize_group_kta(self, fm, X_tr_g, y_train, g) -> None:
        """Run fidelity-KTA optimization for one group and record diagnostics."""
        if self.verbose:
            print(f"  KTA optimization ({self.kta_n_iter} iters, "
                  f"{self.kta_n_landmarks} landmarks):")

        # Fixed landmark subset used to report KTA before/after optimization
        n_lm = min(self.kta_n_landmarks, len(X_tr_g))
        rng = np.random.default_rng(self.random_state + g)
        lm_idx = stratified_landmark_indices(y_train, n_lm, rng)
        X_lm = X_tr_g[lm_idx]
        y_lm_pm = np.where(y_train[lm_idx] == 1, 1.0, -1.0)

        Phi_init = get_statevectors_batch(
            fm, X_lm, params=fm.get_params().copy(), n_jobs=self.n_jobs
        )
        self.kta_initial.append(float(fidelity_kta(Phi_init, y_lm_pm)))

        params, kta_history, group_evals = optimize_fidelity_kta(
            fm=fm,
            X=X_tr_g,
            y=y_train,
            n_landmarks=self.kta_n_landmarks,
            n_iter=self.kta_n_iter,
            lr=self.kta_lr,
            epsilon=self.kta_epsilon,
            momentum=self.kta_momentum,
            n_jobs=self.n_jobs,
            random_state=self.random_state + g,
            verbose=self.verbose,
        )
        self.kta_histories.append(kta_history)
        self.kta_total_evals += group_evals

        Phi_final = get_statevectors_batch(fm, X_lm, params=params, n_jobs=self.n_jobs)
        self.kta_final.append(float(fidelity_kta(Phi_final, y_lm_pm)))

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
    ) -> "FidelityKernelQSVM":
        X_train, X_val, y_train, y_val = _split_off_validation(
            X_train, y_train, X_val, y_val, self.random_state
        )

        n_groups = len(self.feature_groups)
        X_train_groups, X_val_groups = [], []

        # ── Phase 1: build (and optionally KTA-train) one circuit per group ──
        for g, cfg in enumerate(self.feature_groups):
            name = cfg["name"]
            n_qubits = len(cfg["features"])
            if n_qubits < 4:
                raise ValueError(
                    f"Group '{name}' has only {n_qubits} qubits. "
                    f"Minimum is 4. Check compute_group_params() in experiments.py."
                )
            entanglement = cfg.get("entanglement", "linear")
            n_layers = cfg.get("n_layers", 3)

            if self.verbose:
                _print_banner(f"Group {g + 1}/{n_groups}: {name} ({n_qubits} qubits, "
                              f"{entanglement}, {n_layers} layers)")

            prep = GroupPreprocessor(cfg["features"])
            X_tr_g = prep.fit_transform(X_train)
            X_train_groups.append(X_tr_g)
            X_val_groups.append(prep.transform(X_val))

            # Note: this intentionally overwrites the attribute, so the cap
            # carries over to later groups (preserved from the original code).
            self.kta_n_landmarks = min(self.kta_n_landmarks, max(100, len(X_tr_g) // 6))

            fm = _build_feature_map(
                cfg, g, X_tr_g, n_layers,
                self.use_iqr_scaling, self.entanglement_mode,
                self.correlation_threshold, self.random_state,
            )

            if self.use_kta:
                self._optimize_group_kta(fm, X_tr_g, y_train, g)
            else:
                self.kta_histories.append([0.0])
                self.kta_initial.append(0.0)
                self.kta_final.append(0.0)
                if self.verbose:
                    print("  Skipping KTA optimization (raw circuit).")

            self._feature_maps.append(fm)
            self._preprocessors.append(prep)
            self.circuit_costs.append(fm.circuit_cost())

        # ── Phase 2: statevectors for train and val ──────────────────────────
        if self.verbose:
            _print_banner(f"Computing statevectors for {len(X_train)} train + "
                          f"{len(X_val)} val samples")

        Phi_train_list = self._get_group_statevectors(X_train_groups)
        Phi_val_list = self._get_group_statevectors(X_val_groups)
        self._Phi_train_list = Phi_train_list

        # ── Phase 3: combined kernel matrices ────────────────────────────────
        K_train = self._combine_kernels(Phi_train_list)
        K_val = self._combine_kernels(Phi_val_list, Phi_train_list)
        K_train += 1e-6 * np.eye(len(K_train))  # small ridge for numerical stability

        if self.verbose:
            print(f"  K_train shape: {K_train.shape}  K_val shape: {K_val.shape}")
            print(f"\n  Fitting SVC(kernel='precomputed', C={self.C}) "
                  f"on {len(K_train)} samples...")

        # ── Phase 4: SVM on the precomputed kernel ───────────────────────────
        self._svm = _balanced_svc(y_train, self.C, kernel="precomputed", probability=False)
        self._svm.fit(K_train, y_train)

        # ── Phase 5: decision threshold tuned on validation F1 ───────────────
        scores_val = self._svm.decision_function(K_val)
        _, self._threshold = _tune_threshold(scores_val, y_val)

        if self.verbose:
            val_pred = (scores_val > self._threshold).astype(int)
            print(f"\n  Threshold: {self._threshold:.3f}")
            print(f"  Val F1:    {f1_score(y_val, val_pred):.4f}")
            print(f"  Val P:     {precision_score(y_val, val_pred):.4f}")
            print(f"  Val R:     {recall_score(y_val, val_pred):.4f}")

        return self

    def predict(self, X_test: np.ndarray) -> np.ndarray:
        X_test_groups = [prep.transform(X_test) for prep in self._preprocessors]
        Phi_test_list = self._get_group_statevectors(X_test_groups)
        K_test = self._combine_kernels(Phi_test_list, self._Phi_train_list)
        self._last_scores = self._svm.decision_function(K_test)
        return (self._last_scores > self._threshold).astype(int)

    def score(self, X_test: np.ndarray, y_test: np.ndarray) -> Dict:
        y_pred = self.predict(X_test)
        return _metrics(y_test, y_pred, self._last_scores)

    def get_kta_diagnostics(self) -> List[Dict]:
        """Return per-group KTA trajectory data for analysis."""
        return _kta_diagnostics(self, "fidelity", min_history_len=1)


# ─────────────────────────────────────────────────────────────────────────────
# Projected kernel (the model studied in the paper)
# ─────────────────────────────────────────────────────────────────────────────

class ProjectedKernelQSVM:
    """
    Grouped projected quantum kernel SVM for binary anomaly detection.

    Per group:
      1. Run circuits on X_train → statevectors Phi (one circuit per sample).
      2. Extract projected features Z (the chosen ``observable_set``) from Phi.
      3. Optionally KTA-optimize circuit params so Z is maximally class-aligned.

    Groups are combined by concatenating their Z vectors, Z_all = [Z_1 | ... | Z_G],
    and an RBF SVM is fit on Z_all. That is mathematically the projected kernel
    K(x, y) = exp(-gamma * sum_g ||Z_g(x) - Z_g(y)||²), a valid Mercer kernel.

    Bandwidth: by default gamma = 1 / (d · Var(Z)) (sklearn's "scale" rule).
    Use ``gamma_mode="fixed"`` or ``fit_at_gamma`` to control it explicitly.
    """

    def __init__(
        self,
        feature_groups: List[Dict],
        C: float = 10.0,
        gamma_mode: str = "scale",
        fixed_gamma: Optional[float] = None,
        kta_n_landmarks: int = 300,
        kta_n_iter: int = 60,
        kta_lr: float = 0.03,
        kta_epsilon: float = 0.01,
        kta_momentum: float = 0.9,
        use_kta: bool = True,
        use_iqr_scaling: bool = False,
        entanglement_mode: str = "circular",
        correlation_threshold: float = 0.3,
        observable_set: str = "ZZZ_adj",
        n_jobs: int = -1,
        random_state: int = 42,
        verbose: bool = True,
    ):
        self.feature_groups = feature_groups
        self.C = C
        self.gamma_mode = gamma_mode
        self.fixed_gamma = fixed_gamma
        self.kta_n_landmarks = kta_n_landmarks
        self.kta_n_iter = kta_n_iter
        self.kta_lr = kta_lr
        self.kta_epsilon = kta_epsilon
        self.kta_momentum = kta_momentum
        self.use_iqr_scaling = use_iqr_scaling
        self.entanglement_mode = entanglement_mode
        self.correlation_threshold = correlation_threshold
        self.observable_set = observable_set
        self.use_kta = use_kta
        self.n_jobs = n_jobs
        self.random_state = random_state
        self.verbose = verbose

        self._feature_maps: List[DataReuploadingMap] = []
        self._preprocessors: List[GroupPreprocessor] = []
        self._svm = None
        self._threshold: float = 0.0
        self._effective_gamma: float = 1.0
        self._last_scores: Optional[np.ndarray] = None
        self.val_f1_at_gamma: float = 0.0
        self.kta_total_evals: int = 0
        self.circuit_costs: List[dict] = []
        self.kta_histories: List[List[float]] = []
        self.kta_initial: List[float] = []
        self.kta_final: List[float] = []
        self.group_cmi_scores: List[float] = []

    # ── Bandwidth ────────────────────────────────────────────────────────────

    def _estimate_gamma(self, Z_sample: np.ndarray) -> float:
        """
        gamma = 1 / (n_features * var(Z)) — sklearn 'scale' convention.

        If gamma_mode == 'fixed', returns fixed_gamma instead. This decouples
        bandwidth from the observable set's projected dimension d, so the
        observable-set comparison isn't confounded with a bandwidth comparison.
        """
        if self.gamma_mode == "fixed":
            if self.fixed_gamma is None:
                raise ValueError("gamma_mode='fixed' requires fixed_gamma to be set")
            return float(self.fixed_gamma)
        var = float(Z_sample.var())
        return 1.0 / (Z_sample.shape[1] * var) if var > 1e-12 else 1.0

    # ── Feature extraction ───────────────────────────────────────────────────

    def _features(self, Phi: np.ndarray, n_qubits: int) -> np.ndarray:
        return projected_features_from_statevectors_batch(Phi, n_qubits, self.observable_set)

    def _extract_Z(self, X_groups: List[np.ndarray]) -> np.ndarray:
        """Simulate every group and concatenate their projected features."""
        Z_list = []
        for g, (fm, X_g) in enumerate(zip(self._feature_maps, X_groups)):
            Phi = get_statevectors_batch(
                fm, X_g, n_jobs=self.n_jobs,
                show_progress=self.verbose,
                desc=f"PQK[{self.feature_groups[g]['name']}]",
            )
            Z_list.append(self._features(Phi, fm.n_qubits))
        return np.concatenate(Z_list, axis=1)

    def _new_feature_map(self, cfg: Dict, g: int, X_tr_g: np.ndarray) -> DataReuploadingMap:
        return _build_feature_map(
            cfg, g, X_tr_g, cfg.get("n_layers", 3),
            self.use_iqr_scaling, self.entanglement_mode,
            self.correlation_threshold, self.random_state,
        )

    def _build_group_circuits(self, X_train: np.ndarray, y_train: np.ndarray) -> None:
        """Build one untrained feature map + preprocessor per group (no KTA)."""
        for g, cfg in enumerate(self.feature_groups):
            prep = GroupPreprocessor(cfg["features"])
            X_tr_g = prep.fit_transform(X_train)
            fm = self._new_feature_map(cfg, g, X_tr_g)
            self._feature_maps.append(fm)
            self._preprocessors.append(prep)
            self.circuit_costs.append(fm.circuit_cost())

    # ── SVM fitting ──────────────────────────────────────────────────────────

    def _fit_svm_and_threshold(
        self, Z_train, y_train, Z_val, y_val, gamma: float
    ) -> Tuple[float, np.ndarray]:
        """Fit the RBF SVM at ``gamma`` and tune the threshold.

        Returns (best validation F1, raw validation decision scores).
        """
        self._effective_gamma = gamma
        self._svm = _balanced_svc(
            y_train, self.C, kernel="rbf", gamma=gamma, probability=False
        )
        self._svm.fit(Z_train, y_train)
        scores_val = self._svm.decision_function(Z_val)
        best_f1, self._threshold = _tune_threshold(scores_val, y_val)
        return best_f1, scores_val

    def _record_group_kta(self, fm, X_tr_g, y_train, g, n_lm) -> None:
        """Measure (and optionally optimize) projected KTA for one group."""
        n_qubits = fm.n_qubits

        # The KTA objective uses the bandwidth implied by raw-circuit features.
        Phi_raw = get_statevectors_batch(fm, X_tr_g[:200], n_jobs=self.n_jobs)
        kta_gamma = self._estimate_gamma(self._features(Phi_raw, n_qubits))

        # Fixed landmark subset used to report KTA before/after optimization
        rng = np.random.default_rng(self.random_state + g)
        lm_idx = stratified_landmark_indices(y_train, n_lm, rng)
        X_lm = X_tr_g[lm_idx]
        y_lm_pm = np.where(y_train[lm_idx] == 1, 1.0, -1.0)

        def landmark_kta() -> float:
            Phi = get_statevectors_batch(fm, X_lm, n_jobs=self.n_jobs)
            return float(projected_kta_from_features(
                self._features(Phi, n_qubits), y_lm_pm, kta_gamma
            ))

        kta_init = landmark_kta()
        self.kta_initial.append(kta_init)

        if not self.use_kta:
            self.kta_histories.append([kta_init])
            self.kta_final.append(kta_init)
            if self.verbose:
                print("  Skipping KTA (raw circuit).")
            return

        if self.verbose:
            print(f"  Projected KTA optimization ({self.kta_n_iter} iters,"
                  f" {n_lm} landmarks, gamma={kta_gamma:.4f}):")
        _, kta_history, group_evals = optimize_projected_kta(
            fm=fm, X=X_tr_g, y=y_train,
            gamma=kta_gamma,
            n_landmarks=n_lm,
            n_iter=self.kta_n_iter,
            lr=self.kta_lr,
            epsilon=self.kta_epsilon,
            momentum=self.kta_momentum,
            n_jobs=self.n_jobs,
            random_state=self.random_state + g,
            verbose=self.verbose,
        )
        self.kta_histories.append(kta_history)
        self.kta_total_evals += group_evals
        self.kta_final.append(landmark_kta())  # fm now holds the optimized params

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
    ) -> "ProjectedKernelQSVM":
        X_train, X_val, y_train, y_val = _split_off_validation(
            X_train, y_train, X_val, y_val, self.random_state
        )

        X_train_groups, X_val_groups = [], []

        for g, cfg in enumerate(self.feature_groups):
            if self.verbose:
                _print_banner(f"Group {g + 1}/{len(self.feature_groups)}: {cfg['name']}"
                              f" ({len(cfg['features'])}q, {cfg.get('entanglement', 'linear')},"
                              f" {cfg.get('n_layers', 3)}L)")

            prep = GroupPreprocessor(cfg["features"])
            X_tr_g = prep.fit_transform(X_train)
            X_train_groups.append(X_tr_g)
            X_val_groups.append(prep.transform(X_val))

            n_lm = min(self.kta_n_landmarks, max(100, len(X_tr_g) // 6))
            fm = self._new_feature_map(cfg, g, X_tr_g)
            self._record_group_kta(fm, X_tr_g, y_train, g, n_lm)

            self._feature_maps.append(fm)
            self._preprocessors.append(prep)
            self.circuit_costs.append(fm.circuit_cost())

        if self.verbose:
            print(f"\n{'=' * 55}")
            print(f"Extracting projected features: {len(X_train)} train + {len(X_val)} val")
        Z_train = self._extract_Z(X_train_groups)
        Z_val = self._extract_Z(X_val_groups)
        if self.verbose:
            print(f"  Z_train shape: {Z_train.shape}")

        # Bandwidth for the SVM: scale rule on the full concatenated Z
        gamma = self._estimate_gamma(Z_train)
        if self.verbose:
            print(f"  SVM gamma (scale): {gamma:.5f}")

        # Kept for kernel diagnostics (effective rank, concentration, ...)
        self.K_train_last = rbf_kernel(Z_train, gamma=gamma)
        _, scores_val = self._fit_svm_and_threshold(Z_train, y_train, Z_val, y_val, gamma)

        if self.verbose:
            val_pred = (scores_val > self._threshold).astype(int)
            print(f"\n  Threshold: {self._threshold:.3f}")
            print(f"  Val F1: {f1_score(y_val, val_pred):.4f}")
        return self

    # ── Bandwidth-ablation API (features extracted once, SVM refit per gamma) ──

    def extract_projected_features(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
        X_test: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray]]:
        """
        Build untrained circuits and extract ``self.observable_set`` features
        for train/val/test in a single circuit pass.

        Used by the bandwidth sweep: many gamma values can then be scored via
        ``fit_at_gamma`` without re-simulating circuits.

        Returns (Z_train, y_train, Z_val, y_val, Z_test).
        """
        X_train, X_val, y_train, y_val = _split_off_validation(
            X_train, y_train, X_val, y_val, self.random_state
        )
        self._build_group_circuits(X_train, y_train)

        def extract(X):
            return self._extract_Z([prep.transform(X) for prep in self._preprocessors])

        Z_train = extract(X_train)
        Z_val = extract(X_val)
        Z_test = extract(X_test) if X_test is not None else None
        return Z_train, y_train, Z_val, y_val, Z_test

    def extract_multi_observable_features(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
        X_test: Optional[np.ndarray] = None,
        observable_sets: Tuple[str, ...] = DEFAULT_OBSERVABLE_SETS,
    ) -> Tuple[Dict[str, Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]], np.ndarray, np.ndarray]:
        """
        Simulate each group once and derive features for *every* observable
        set from the same cached statevectors.

        Observable extraction is pure post-processing, so this costs one
        circuit pass regardless of how many observable sets are requested.
        Used by the matched- and optimized-bandwidth experiments, which need
        all observable sets evaluated on identical circuits and samples.

        Returns ({observable_set: (Z_train, Z_val, Z_test)}, y_train, y_val).
        """
        X_train, X_val, y_train, y_val = _split_off_validation(
            X_train, y_train, X_val, y_val, self.random_state
        )
        self._build_group_circuits(X_train, y_train)

        Phi_train, Phi_val, Phi_test = [], [], []
        n_qubits_per_group = []
        for fm, prep in zip(self._feature_maps, self._preprocessors):
            n_qubits_per_group.append(fm.n_qubits)
            Phi_train.append(get_statevectors_batch(
                fm, prep.transform(X_train), n_jobs=self.n_jobs, show_progress=self.verbose,
            ))
            Phi_val.append(get_statevectors_batch(fm, prep.transform(X_val), n_jobs=self.n_jobs))
            if X_test is not None:
                Phi_test.append(
                    get_statevectors_batch(fm, prep.transform(X_test), n_jobs=self.n_jobs)
                )

        def concat_features(Phi_groups, obs):
            return np.concatenate([
                projected_features_from_statevectors_batch(Phi, nq, obs)
                for Phi, nq in zip(Phi_groups, n_qubits_per_group)
            ], axis=1)

        features: Dict[str, Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]] = {}
        for obs in observable_sets:
            features[obs] = (
                concat_features(Phi_train, obs),
                concat_features(Phi_val, obs),
                concat_features(Phi_test, obs) if X_test is not None else None,
            )
        return features, y_train, y_val

    def fit_at_gamma(
        self,
        Z_train: np.ndarray,
        y_train: np.ndarray,
        Z_val: np.ndarray,
        y_val: np.ndarray,
        gamma: float,
    ) -> "ProjectedKernelQSVM":
        """
        Fit the RBF SVM on already-extracted features at an explicit gamma
        (bypassing gamma_mode / _estimate_gamma).

        Sets ``self.val_f1_at_gamma`` so callers can pick the gamma with the
        best validation F1.
        """
        self.val_f1_at_gamma, _ = self._fit_svm_and_threshold(
            Z_train, y_train, Z_val, y_val, float(gamma)
        )
        return self

    # ── Prediction ───────────────────────────────────────────────────────────

    def predict_from_Z(self, Z: np.ndarray) -> np.ndarray:
        """predict(), but starting from already-extracted projected features."""
        self._last_scores = self._svm.decision_function(Z)
        return (self._last_scores > self._threshold).astype(int)

    def score_from_Z(self, Z: np.ndarray, y: np.ndarray) -> Dict:
        """score(), but starting from already-extracted projected features."""
        y_pred = self.predict_from_Z(Z)
        return _metrics(y, y_pred, self._last_scores, with_confusion=False)

    def predict(self, X_test: np.ndarray) -> np.ndarray:
        Z_test = self._extract_Z([prep.transform(X_test) for prep in self._preprocessors])
        return self.predict_from_Z(Z_test)

    def score(self, X_test: np.ndarray, y_test: np.ndarray) -> Dict:
        y_pred = self.predict(X_test)
        return _metrics(y_test, y_pred, self._last_scores)

    def get_kta_diagnostics(self) -> List[Dict]:
        """Same interface as FidelityKernelQSVM.get_kta_diagnostics()."""
        return _kta_diagnostics(self, "projected", min_history_len=2)


# ─────────────────────────────────────────────────────────────────────────────
# IQP kernel (parameter-free baseline)
# ─────────────────────────────────────────────────────────────────────────────

class IQPKernelQSVM:
    """
    IQP kernel QSVM. Parameter-free — no KTA, no rotation params.
    Kernel: sum of per-group fidelity kernels from IQP circuits.
    Exposes the same result-serialization fields as FidelityKernelQSVM.
    """

    def __init__(
        self,
        feature_groups: List[Dict],
        C: float = 10.0,
        scale: float = np.pi,
        n_jobs: int = -1,
        random_state: int = 42,
        verbose: bool = True,
    ):
        self.feature_groups = feature_groups
        self.C = C
        self.scale = scale
        self.n_jobs = n_jobs
        self.random_state = random_state
        self.verbose = verbose
        self._preprocessors: List[GroupPreprocessor] = []
        self._feature_maps: List[IQPFeatureMap] = []
        self._Phi_train_list: List[np.ndarray] = []
        self._svm: Optional[SVC] = None
        self._threshold: float = 0.0
        self._last_scores: Optional[np.ndarray] = None
        # Placeholder KTA fields for result-serialization compatibility
        self.kta_initial: List[float] = []
        self.kta_final: List[float] = []
        self.kta_histories: List[List[float]] = []
        self.kta_total_evals: int = 0
        self.group_cmi_scores: List[float] = []
        self.circuit_costs: List[dict] = []

    def fit(self, X_train, y_train, X_val=None, y_val=None):
        X_train, X_val, y_train, y_val = _split_off_validation(
            X_train, y_train, X_val, y_val, self.random_state
        )

        K_train = None
        for cfg in self.feature_groups:
            prep = GroupPreprocessor(cfg["features"])
            X_tr_g = prep.fit_transform(X_train)
            self._preprocessors.append(prep)

            fm = IQPFeatureMap(n_qubits=len(cfg["features"]), scale=self.scale)
            self._feature_maps.append(fm)

            Phi = fm.get_statevectors_batch(X_tr_g, n_jobs=self.n_jobs)
            self._Phi_train_list.append(Phi)
            K_g = fidelity_kernel_from_statevectors(Phi)
            K_train = K_g if K_train is None else K_train + K_g

            self.kta_initial.append(0.0)
            self.kta_final.append(0.0)
            self.kta_histories.append([0.0])

        self._svm = _balanced_svc(y_train, self.C, kernel="precomputed")
        self._svm.fit(K_train, y_train)

        scores_val = self._svm.decision_function(self._kernel_vs_train(X_val))
        _, self._threshold = _tune_threshold(scores_val, y_val)
        return self

    def _kernel_vs_train(self, X_new: np.ndarray) -> np.ndarray:
        """Sum over groups of the fidelity kernel between X_new and the stored training states."""
        K = None
        for prep, fm, Phi_ref in zip(
            self._preprocessors, self._feature_maps, self._Phi_train_list
        ):
            Phi_new = fm.get_statevectors_batch(prep.transform(X_new), n_jobs=self.n_jobs)
            K_g = fidelity_kernel_from_statevectors(Phi_new, Phi_ref)
            K = K_g if K is None else K + K_g
        return K

    def predict(self, X_test):
        self._last_scores = self._svm.decision_function(self._kernel_vs_train(X_test))
        return (self._last_scores > self._threshold).astype(int)

    def score(self, X_test, y_test):
        y_pred = self.predict(X_test)
        return {
            "f1": f1_score(y_test, y_pred),
            "balanced_accuracy": balanced_accuracy_score(y_test, y_pred),
            "roc_auc": roc_auc_score(y_test, self._last_scores),
        }

    def get_kta_diagnostics(self):
        return [
            {
                "group_name": cfg["name"],
                "kta_type": "iqp",
                "kta_initial": 0.0,
                "kta_final": 0.0,
                "kta_improvement": 0.0,
                "kta_normalized_auc": 0.0,
                "kta_history": [0.0],
                "group_cmi_score": (
                    self.group_cmi_scores[g] if g < len(self.group_cmi_scores) else None
                ),
                "n_features": len(cfg["features"]),
            }
            for g, cfg in enumerate(self.feature_groups)
        ]


# ─────────────────────────────────────────────────────────────────────────────
# Manual smoke test
# ─────────────────────────────────────────────────────────────────────────────

def run_fidelity_qsvm(
    data_path: str = "data/raw/cicids/*.csv",
    grouping_strategy: str = "semantic",
    max_samples: int = 5000,
    test_ratio: float = 0.2,
    C: float = 10.0,
    use_kta: bool = True,
    kta_n_landmarks: int = 500,
    kta_n_iter: int = 60,
    kta_lr: float = 0.03,
    random_state: int = 42,
    n_jobs: int = -1,
) -> Dict:
    """Minimal smoke-test entry point for manual testing (CIC-IDS-2017).

    Note: requires a ``cicids_loader`` module, which is not part of this repo.
    """
    from cicids_loader import load_cicids_data
    from grouping import (
        get_conditional_mi_groups,
        get_correlation_groups,
        get_feature_groups,
        get_mi_feature_groups,
        get_random_groups,
    )

    data = load_cicids_data(
        data_path=data_path,
        n_features=None,
        max_samples=max_samples,
        test_ratio=test_ratio,
        stratify_attack_types=True,
        attack_families=["dos", "port_scan"],
        split_by_file=False,
        random_state=random_state,
        verbose=True,
    )

    X_train = data["X_train"]
    X_val = data.get("X_val", None)
    X_test = data["X_test"]
    y_train = (data["y_train"] == 1).astype(int)
    y_val = (data["y_val"] == 1).astype(int) if "y_val" in data else None
    y_test = (data["y_test"] == 1).astype(int)
    feature_names = data.get("feature_names", [f"F{i}" for i in range(X_train.shape[1])])

    if grouping_strategy == "semantic":
        groups = get_feature_groups(feature_names)
    elif grouping_strategy == "marginal_mi":
        groups = get_mi_feature_groups(X_train, y_train)
    elif grouping_strategy == "conditional_mi":
        groups, _ = get_conditional_mi_groups(X_train, y_train)
    elif grouping_strategy == "correlation":
        groups = get_correlation_groups(X_train)
    elif grouping_strategy == "random":
        groups = get_random_groups(X_train.shape[1])
    else:
        raise ValueError(f"Unknown grouping_strategy: {grouping_strategy!r}")

    model = FidelityKernelQSVM(
        feature_groups=groups,
        C=C,
        kta_n_landmarks=kta_n_landmarks,
        kta_n_iter=kta_n_iter,
        kta_lr=kta_lr,
        kta_epsilon=0.01,
        kta_momentum=0.9,
        use_kta=use_kta,
        n_jobs=n_jobs,
        random_state=random_state,
    )
    model.fit(X_train, y_train, X_val, y_val)
    return model.score(X_test, y_test)
