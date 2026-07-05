"""FidelityKernelQSVM class and smoke-test entry point."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
from sklearn.metrics import (
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from sklearn.svm import SVC

from qsvm_kernel import (
    DataReuploadingMap,
    GroupPreprocessor,
    fidelity_kernel_from_statevectors,
    fidelity_kta,
    get_statevectors_batch,
    optimize_fidelity_kta,
    compute_iqr_scaling,
    build_correlation_entanglement,
    projected_features_from_statevectors_batch,
    projected_kernel_from_features,
    projected_kta_from_features,
    optimize_projected_kta,
)


class FidelityKernelQSVM:
    """
    Grouped fidelity quantum kernel SVM for binary anomaly detection.

    Runs one KTA-optimized circuit per feature group, builds a sum kernel across
    groups, then fits a precomputed-kernel SVC with threshold tuning on validation.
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
        self.observable_set = observable_set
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

        # KTA diagnostic tracking — filled during fit()
        self.kta_histories: List[List[float]] = []
        self.kta_initial: List[float] = []
        self.kta_final: List[float] = []
        self.group_cmi_scores: List[float] = []  # filled externally by experiment runner

    def _get_group_statevectors(self, X_groups: List[np.ndarray]) -> List[np.ndarray]:
        return [
            get_statevectors_batch(
                fm,
                X_g,
                n_jobs=self.n_jobs,
                show_progress=self.verbose,
                desc=f"SV[{self.feature_groups[g]['name']}]",
            )
            for g, (fm, X_g) in enumerate(zip(self._feature_maps, X_groups))
        ]

    def _combine_kernels(
        self,
        Phi_list_X: List[np.ndarray],
        Phi_list_Y: Optional[List[np.ndarray]] = None,
    ) -> np.ndarray:
        """Sum kernel across groups: K = K_1 + K_2 + ... + K_G."""
        if Phi_list_Y is None:
            Phi_list_Y = Phi_list_X

        K_combined = None
        for Phi_X, Phi_Y in zip(Phi_list_X, Phi_list_Y):
            K_g = fidelity_kernel_from_statevectors(Phi_X, Phi_Y)
            K_combined = K_g if K_combined is None else K_combined + K_g

        return K_combined

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
    ) -> "FidelityKernelQSVM":

        if X_val is None:
            X_train, X_val, y_train, y_val = train_test_split(
                X_train,
                y_train,
                test_size=0.15,
                stratify=y_train,
                random_state=self.random_state,
            )

        n_groups = len(self.feature_groups)
        X_train_groups = []
        X_val_groups = []

        # ── Phase 1: Per-group KTA optimization ─────────────────────
        for g, cfg in enumerate(self.feature_groups):
            name = cfg["name"]
            feat_idx = cfg["features"]
            n_qubits = len(feat_idx)
            if n_qubits < 4:
                raise ValueError(
                    f"Group '{name}' has only {n_qubits} qubits. "
                    f"Minimum is 4. Check compute_group_params() in experiments.py."
                )
            entanglement = cfg.get("entanglement", "linear")
            n_layers = cfg.get("n_layers", 3)

            if self.verbose:
                print(f"\n{'=' * 55}")
                print(
                    f"Group {g + 1}/{n_groups}: {name} ({n_qubits} qubits, "
                    f"{entanglement}, {n_layers} layers)"
                )
                print(f"{'=' * 55}")

            prep = GroupPreprocessor(feat_idx)
            X_tr_g = prep.fit_transform(X_train)
            X_val_g = prep.transform(X_val)
            X_train_groups.append(X_tr_g)
            X_val_groups.append(X_val_g)

            self.kta_n_landmarks = min(self.kta_n_landmarks, max(100, len(X_tr_g) // 6))

            iqr_alpha = compute_iqr_scaling(X_tr_g) if self.use_iqr_scaling else None

            if self.entanglement_mode == "correlation":
                ent_pairs = build_correlation_entanglement(
                    X_tr_g, n_qubits, self.correlation_threshold
                )
                entanglement_use = "linear"   # ent_pairs overrides; this is just a label
            else:
                ent_pairs = cfg.get("entanglement_pairs", None)
                entanglement_use = self.entanglement_mode

            fm = DataReuploadingMap(
                n_qubits=n_qubits,
                n_layers=n_layers,
                entanglement=entanglement_use,
                entanglement_pairs=ent_pairs,
                seed=self.random_state + g,
                feature_scaling_vec=iqr_alpha,
            )

            if self.use_kta:
                if self.verbose:
                    print(
                        f"  KTA optimization ({self.kta_n_iter} iters, "
                        f"{self.kta_n_landmarks} landmarks):"
                    )

                # Compute initial KTA on a diagnostic landmark subset
                n_lm = min(self.kta_n_landmarks, len(X_tr_g))
                rng = np.random.default_rng(self.random_state + g)
                classes = np.unique(y_train)
                n_per = max(1, n_lm // len(classes))
                lm_idx: List[int] = []
                for cls in classes:
                    ci = np.where(y_train == cls)[0]
                    lm_idx.extend(
                        rng.choice(ci, min(n_per, len(ci)), replace=False).tolist()
                    )
                lm_idx_arr = np.array(lm_idx[:n_lm])
                X_lm_diag = X_tr_g[lm_idx_arr]
                y_lm_diag_pm = np.where(y_train[lm_idx_arr] == 1, 1.0, -1.0)

                Phi_init = get_statevectors_batch(
                    fm, X_lm_diag, params=fm.get_params().copy(), n_jobs=self.n_jobs
                )
                kta_init = float(fidelity_kta(Phi_init, y_lm_diag_pm))
                self.kta_initial.append(kta_init)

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

                Phi_final = get_statevectors_batch(
                    fm, X_lm_diag, params=params, n_jobs=self.n_jobs
                )
                kta_fin = float(fidelity_kta(Phi_final, y_lm_diag_pm))
                self.kta_final.append(kta_fin)

            else:
                self.kta_histories.append([0.0])
                self.kta_initial.append(0.0)
                self.kta_final.append(0.0)
                if self.verbose:
                    print("  Skipping KTA optimization (raw circuit).")

            self._feature_maps.append(fm)
            self._preprocessors.append(prep)
            self.circuit_costs.append(fm.circuit_cost())

        # ── Phase 2: Compute statevectors for train and val ──────────
        if self.verbose:
            print(f"\n{'=' * 55}")
            print(
                f"Computing statevectors for {len(X_train)} train + {len(X_val)} val samples"
            )
            print(f"{'=' * 55}")

        Phi_train_list = self._get_group_statevectors(X_train_groups)
        Phi_val_list = self._get_group_statevectors(X_val_groups)

        self._Phi_train_list = Phi_train_list

        # ── Phase 3: Build combined kernel matrices ───────────────────
        K_train = self._combine_kernels(Phi_train_list)
        K_val = self._combine_kernels(Phi_val_list, Phi_train_list)

        K_train += 1e-6 * np.eye(len(K_train))

        if self.verbose:
            print(f"  K_train shape: {K_train.shape}  K_val shape: {K_val.shape}")

        # ── Phase 4: Fit SVM on precomputed kernel ────────────────────
        classes = np.unique(y_train)
        cw = compute_class_weight("balanced", classes=classes, y=y_train)

        if self.verbose:
            print(
                f"\n  Fitting SVC(kernel='precomputed', C={self.C}) on {len(K_train)} samples..."
            )

        self._svm = SVC(
            kernel="precomputed",
            C=self.C,
            class_weight=dict(zip(classes, cw)),
            probability=False,
        )
        self._svm.fit(K_train, y_train)

        # ── Phase 5: Threshold tuning on val ─────────────────────────
        scores_val = self._svm.decision_function(K_val)
        best_f1, best_thr = -1.0, 0.0
        for thr in np.linspace(scores_val.min(), scores_val.max(), 141):
            f1 = f1_score(y_val, (scores_val > thr).astype(int))
            if f1 > best_f1:
                best_f1, best_thr = f1, thr
        self._threshold = best_thr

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
        scores = self._svm.decision_function(K_test)
        self._last_scores = scores
        return (scores > self._threshold).astype(int)

    def score(self, X_test: np.ndarray, y_test: np.ndarray) -> Dict:
        y_pred = self.predict(X_test)
        return {
            "f1": f1_score(y_test, y_pred),
            "precision": precision_score(y_test, y_pred),
            "recall": recall_score(y_test, y_pred),
            "balanced_accuracy": balanced_accuracy_score(y_test, y_pred),
            "roc_auc": roc_auc_score(y_test, self._last_scores),
            "confusion_matrix": confusion_matrix(y_test, y_pred),
        }

    def get_kta_diagnostics(self) -> List[Dict]:
        """Return per-group KTA trajectory data for analysis."""
        result = []
        for g, cfg in enumerate(self.feature_groups):
            history = self.kta_histories[g] if g < len(self.kta_histories) else [0.0]
            kta_init = self.kta_initial[g] if g < len(self.kta_initial) else 0.0
            kta_fin = self.kta_final[g] if g < len(self.kta_final) else 0.0

            if abs(kta_init) < 1e-10 or len(history) == 0:
                kta_norm_auc = 0.0
            else:
                kta_norm_auc = float(np.trapz(history)) / (kta_init * len(history))

            cmi_score = (
                self.group_cmi_scores[g]
                if g < len(self.group_cmi_scores)
                else None
            )

            result.append(
                {
                    "group_name": cfg["name"],
                    "kta_type": "fidelity",
                    "kta_initial": kta_init,
                    "kta_final": kta_fin,
                    "kta_improvement": kta_fin - kta_init,
                    "kta_normalized_auc": kta_norm_auc,
                    "kta_history": history,
                    "group_cmi_score": cmi_score,
                    "n_features": len(cfg["features"]),
                }
            )
        return result


class ProjectedKernelQSVM:
    """
    Grouped projected quantum kernel SVM for binary anomaly detection.

    Per group:
      1. Run circuits on X_train → statevectors Phi (one circuit per sample).
      2. Extract projected features Z = [<Z_q>, <Z_q Z_{q+1}>] from Phi.
      3. KTA-optimize circuit params so Z is maximally class-aligned.
      4. Re-extract Z_train with optimized params.

    Combine groups by concatenating Z vectors: Z_all = [Z_1 | ... | Z_G].
    Fit RBF SVM on Z_all directly (kernel='rbf'). The RBF on Z_all is
    mathematically equivalent to K_proj(x,y) = exp(-gamma * sum_g ||Z_g(x)-Z_g(y)||²),
    a valid Mercer kernel. Memory is O(n * n_proj_features) rather than O(n²).
    """

    def __init__(
        self,
        feature_groups: List[Dict],
        C: float = 10.0,
        gamma_mode: str = "scale",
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
        self.feature_groups   = feature_groups
        self.C                = C
        self.gamma_mode       = gamma_mode
        self.kta_n_landmarks  = kta_n_landmarks
        self.kta_n_iter       = kta_n_iter
        self.kta_lr           = kta_lr
        self.kta_epsilon      = kta_epsilon
        self.kta_momentum     = kta_momentum
        self.use_iqr_scaling  = use_iqr_scaling
        self.entanglement_mode = entanglement_mode
        self.correlation_threshold = correlation_threshold
        self.observable_set   = observable_set
        self.use_kta          = use_kta
        self.n_jobs           = n_jobs
        self.random_state     = random_state
        self.verbose          = verbose

        self._feature_maps:    List[DataReuploadingMap] = []
        self._preprocessors:   List[GroupPreprocessor]  = []
        self._svm              = None
        self._threshold:       float = 0.0
        self._effective_gamma: float = 1.0
        self._last_scores:     Optional[np.ndarray] = None
        self.kta_total_evals:  int   = 0
        self.circuit_costs:    List[dict] = []
        self.kta_histories:    List[List[float]] = []
        self.kta_initial:      List[float] = []
        self.kta_final:        List[float] = []
        self.group_cmi_scores: List[float] = []

    def _estimate_gamma(self, Z_sample: np.ndarray) -> float:
        """gamma = 1 / (n_features * var(Z)) — sklearn 'scale' convention."""
        var = float(Z_sample.var())
        return 1.0 / (Z_sample.shape[1] * var) if var > 1e-12 else 1.0

    def _extract_Z(self, X_groups: List[np.ndarray]) -> np.ndarray:
        """Extract and concatenate projected features across groups."""
        Z_list = []
        for g, (fm, X_g) in enumerate(zip(self._feature_maps, X_groups)):
            Phi = get_statevectors_batch(
                fm, X_g, n_jobs=self.n_jobs,
                show_progress=self.verbose,
                desc=f"PQK[{self.feature_groups[g]['name']}]",
            )
            Z_g = projected_features_from_statevectors_batch(Phi, fm.n_qubits, self.observable_set)
            Z_list.append(Z_g)
        return np.concatenate(Z_list, axis=1)

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val:   Optional[np.ndarray] = None,
        y_val:   Optional[np.ndarray] = None,
    ) -> "ProjectedKernelQSVM":

        if X_val is None:
            X_train, X_val, y_train, y_val = train_test_split(
                X_train, y_train, test_size=0.15,
                stratify=y_train, random_state=self.random_state,
            )

        X_train_groups, X_val_groups = [], []

        for g, cfg in enumerate(self.feature_groups):
            name         = cfg["name"]
            feat_idx     = cfg["features"]
            n_qubits     = len(feat_idx)
            entanglement = cfg.get("entanglement", "linear")
            n_layers     = cfg.get("n_layers", 3)

            if self.verbose:
                print(f"\n{'='*55}")
                print(f"Group {g+1}/{len(self.feature_groups)}: {name}"
                      f" ({n_qubits}q, {entanglement}, {n_layers}L)")
                print(f"{'='*55}")

            prep    = GroupPreprocessor(feat_idx)
            X_tr_g  = prep.fit_transform(X_train)
            X_val_g = prep.transform(X_val)
            X_train_groups.append(X_tr_g)
            X_val_groups.append(X_val_g)

            n_lm = min(self.kta_n_landmarks, max(100, len(X_tr_g) // 6))

            iqr_alpha = compute_iqr_scaling(X_tr_g) if self.use_iqr_scaling else None

            if self.entanglement_mode == "correlation":
                ent_pairs = build_correlation_entanglement(
                    X_tr_g, n_qubits, self.correlation_threshold
                )
                entanglement = "linear"   # ent_pairs overrides; this is just a label
            else:
                ent_pairs    = cfg.get("entanglement_pairs", None)
                entanglement = self.entanglement_mode

            fm = DataReuploadingMap(
                n_qubits=n_qubits, n_layers=n_layers,
                entanglement=entanglement,
                entanglement_pairs=ent_pairs,
                seed=self.random_state + g,
                feature_scaling_vec=iqr_alpha,
            )

            # Estimate gamma from raw (unoptimized) projected features
            Phi_raw  = get_statevectors_batch(fm, X_tr_g[:200], n_jobs=self.n_jobs)
            Z_raw    = projected_features_from_statevectors_batch(Phi_raw, n_qubits, self.observable_set)
            kta_gamma = self._estimate_gamma(Z_raw)

            # Measure initial KTA
            rng = np.random.default_rng(self.random_state + g)
            classes = np.unique(y_train)
            n_per = max(1, n_lm // len(classes))
            lm_idx: List[int] = []
            for cls in classes:
                ci = np.where(y_train == cls)[0]
                lm_idx.extend(rng.choice(ci, min(n_per, len(ci)), replace=False).tolist())
            lm_idx_arr = np.array(lm_idx[:n_lm])
            X_lm_diag  = X_tr_g[lm_idx_arr]
            y_lm_pm    = np.where(y_train[lm_idx_arr] == 1, 1.0, -1.0)

            Phi_init = get_statevectors_batch(fm, X_lm_diag, n_jobs=self.n_jobs)
            Z_init   = projected_features_from_statevectors_batch(Phi_init, n_qubits, self.observable_set)
            kta_init = float(projected_kta_from_features(Z_init, y_lm_pm, kta_gamma))
            self.kta_initial.append(kta_init)

            if self.use_kta:
                if self.verbose:
                    print(f"  Projected KTA optimization ({self.kta_n_iter} iters,"
                          f" {n_lm} landmarks, gamma={kta_gamma:.4f}):")
                params, kta_history, group_evals = optimize_projected_kta(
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

                Phi_fin = get_statevectors_batch(fm, X_lm_diag, n_jobs=self.n_jobs)
                Z_fin   = projected_features_from_statevectors_batch(Phi_fin, n_qubits, self.observable_set)
                kta_fin = float(projected_kta_from_features(Z_fin, y_lm_pm, kta_gamma))
                self.kta_final.append(kta_fin)
            else:
                self.kta_histories.append([kta_init])
                self.kta_final.append(kta_init)
                if self.verbose:
                    print("  Skipping KTA (raw circuit).")

            self._feature_maps.append(fm)
            self._preprocessors.append(prep)
            self.circuit_costs.append(fm.circuit_cost())

        # Extract full projected features for train and val
        if self.verbose:
            print(f"\n{'='*55}")
            print(f"Extracting projected features: {len(X_train)} train + {len(X_val)} val")
        Z_train = self._extract_Z(X_train_groups)
        Z_val   = self._extract_Z(X_val_groups)
        if self.verbose:
            print(f"  Z_train shape: {Z_train.shape}")

        # Effective gamma for the RBF SVM (scale rule on full concatenated Z)
        self._effective_gamma = self._estimate_gamma(Z_train)
        if self.verbose:
            print(f"  SVM gamma (scale): {self._effective_gamma:.5f}")

        classes = np.unique(y_train)
        cw = compute_class_weight("balanced", classes=classes, y=y_train)
        self._svm = SVC(
            kernel="rbf",
            C=self.C,
            gamma=self._effective_gamma,
            class_weight=dict(zip(classes, cw)),
            probability=False,
        )
        from sklearn.metrics.pairwise import rbf_kernel as _rbf
        self.K_train_last = _rbf(Z_train, gamma=self._effective_gamma)
        self._svm.fit(Z_train, y_train)

        # Threshold tuning on val
        scores_val = self._svm.decision_function(Z_val)
        best_f1, best_thr = -1.0, 0.0
        for thr in np.linspace(scores_val.min(), scores_val.max(), 141):
            f1 = f1_score(y_val, (scores_val > thr).astype(int))
            if f1 > best_f1:
                best_f1, best_thr = f1, thr
        self._threshold = best_thr

        if self.verbose:
            val_pred = (scores_val > self._threshold).astype(int)
            print(f"\n  Threshold: {self._threshold:.3f}")
            print(f"  Val F1: {f1_score(y_val, val_pred):.4f}")
        return self

    def predict(self, X_test: np.ndarray) -> np.ndarray:
        X_test_groups = [prep.transform(X_test) for prep in self._preprocessors]
        Z_test = self._extract_Z(X_test_groups)
        scores = self._svm.decision_function(Z_test)
        self._last_scores = scores
        return (scores > self._threshold).astype(int)

    def score(self, X_test: np.ndarray, y_test: np.ndarray) -> Dict:
        y_pred = self.predict(X_test)
        return {
            "f1":                f1_score(y_test, y_pred),
            "precision":         precision_score(y_test, y_pred),
            "recall":            recall_score(y_test, y_pred),
            "balanced_accuracy": balanced_accuracy_score(y_test, y_pred),
            "roc_auc":           roc_auc_score(y_test, self._last_scores),
            "confusion_matrix":  confusion_matrix(y_test, y_pred),
        }

    def get_kta_diagnostics(self) -> List[Dict]:
        """Same interface as FidelityKernelQSVM.get_kta_diagnostics()."""
        result = []
        for g, cfg in enumerate(self.feature_groups):
            history  = self.kta_histories[g] if g < len(self.kta_histories) else [0.0]
            kta_init = self.kta_initial[g]   if g < len(self.kta_initial)   else 0.0
            kta_fin  = self.kta_final[g]     if g < len(self.kta_final)     else 0.0
            if abs(kta_init) < 1e-10 or len(history) <= 1:
                kta_norm_auc = 0.0
            else:
                kta_norm_auc = float(np.trapz(history)) / (kta_init * len(history))
            cmi_score = self.group_cmi_scores[g] if g < len(self.group_cmi_scores) else None
            result.append({
                "group_name":         cfg["name"],
                "kta_type":           "projected",
                "kta_initial":        kta_init,
                "kta_final":          kta_fin,
                "kta_improvement":    kta_fin - kta_init,
                "kta_normalized_auc": kta_norm_auc,
                "kta_history":        history,
                "group_cmi_score":    cmi_score,
                "n_features":         len(cfg["features"]),
            })
        return result


class IQPKernelQSVM:
    """
    IQP kernel QSVM. Parameter-free — no KTA, no rotation params.
    Kernel: sum of per-group fidelity kernels from IQP circuits.
    Same interface as FidelityKernelQSVM for result serialization.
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
        self._feature_maps: List["IQPFeatureMap"] = []
        self._Phi_train_list: List[np.ndarray] = []
        self._svm: Optional[SVC] = None
        self._threshold: float = 0.0
        self._last_scores: Optional[np.ndarray] = None
        # Dummy KTA fields for result-serialization compatibility
        self.kta_initial: List[float] = []
        self.kta_final: List[float] = []
        self.kta_histories: List[List[float]] = []
        self.kta_total_evals: int = 0
        self.group_cmi_scores: List[float] = []
        self.circuit_costs: List[dict] = []

    def fit(self, X_train, y_train, X_val=None, y_val=None):
        from sklearn.model_selection import train_test_split
        from qsvm_kernel import IQPFeatureMap, fidelity_kernel_from_statevectors

        if X_val is None:
            X_train, X_val, y_train, y_val = train_test_split(
                X_train, y_train, test_size=0.15,
                stratify=y_train, random_state=self.random_state,
            )

        K_train = None
        for g, cfg in enumerate(self.feature_groups):
            prep = GroupPreprocessor(cfg["features"])
            X_tr_g = prep.fit_transform(X_train)
            self._preprocessors.append(prep)

            fm = IQPFeatureMap(n_qubits=len(cfg["features"]), scale=self.scale)
            self._feature_maps.append(fm)

            Phi = fm.get_statevectors_batch(X_tr_g, n_jobs=self.n_jobs)
            self._Phi_train_list.append(Phi)
            K_g = fidelity_kernel_from_statevectors(Phi)
            K_train = K_g if K_train is None else K_train + K_g

            # Dummy KTA values for serialization
            self.kta_initial.append(0.0)
            self.kta_final.append(0.0)
            self.kta_histories.append([0.0])

        classes = np.unique(y_train)
        cw = compute_class_weight("balanced", classes=classes, y=y_train)
        self._svm = SVC(
            kernel="precomputed", C=self.C,
            class_weight=dict(zip(classes, cw)),
        )
        self._svm.fit(K_train, y_train)

        # Threshold tuning on val
        K_val = self._compute_kernel(X_val, X_train)
        scores_val = self._svm.decision_function(K_val)
        best_f1, best_thr = -1.0, 0.0
        for thr in np.linspace(scores_val.min(), scores_val.max(), 141):
            f1 = f1_score(y_val, (scores_val > thr).astype(int))
            if f1 > best_f1:
                best_f1, best_thr = f1, thr
        self._threshold = best_thr
        return self

    def _compute_kernel(self, X_new, X_ref):
        from qsvm_kernel import IQPFeatureMap, fidelity_kernel_from_statevectors
        K = None
        for prep, fm, Phi_ref in zip(
            self._preprocessors, self._feature_maps, self._Phi_train_list
        ):
            X_g = prep.transform(X_new)
            Phi_new = fm.get_statevectors_batch(X_g, n_jobs=self.n_jobs)
            K_g = fidelity_kernel_from_statevectors(Phi_new, Phi_ref)
            K = K_g if K is None else K + K_g
        return K

    def predict(self, X_test):
        K = self._compute_kernel(X_test, None)  # handled via _Phi_train_list
        # Recompute against stored train Phi
        K = self._compute_kernel(X_test, None)
        scores = self._svm.decision_function(
            self._compute_kernel(X_test, None)
        )
        # Fix: actually compute via stored Phi
        K_test = None
        from qsvm_kernel import fidelity_kernel_from_statevectors
        for prep, fm, Phi_ref in zip(
            self._preprocessors, self._feature_maps, self._Phi_train_list
        ):
            X_g = prep.transform(X_test)
            Phi_new = fm.get_statevectors_batch(X_g, n_jobs=self.n_jobs)
            K_g = fidelity_kernel_from_statevectors(Phi_new, Phi_ref)
            K_test = K_g if K_test is None else K_test + K_g
        scores = self._svm.decision_function(K_test)
        self._last_scores = scores
        return (scores > self._threshold).astype(int)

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
                    self.group_cmi_scores[g]
                    if g < len(self.group_cmi_scores) else None
                ),
                "n_features": len(cfg["features"]),
            }
            for g, cfg in enumerate(self.feature_groups)
        ]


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
    """Minimal smoke-test entry point for manual testing."""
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
