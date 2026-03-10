import numpy as np
import pandas as pd
from typing import List, Dict, Tuple
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.svm import SVC
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score, classification_report, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight
from qulacs import QuantumCircuit, QuantumState
from joblib import Parallel, delayed
import multiprocessing
from tqdm import tqdm
from cicids_loader import load_cicids_data


class ZZFeatureMapQulacs:
    def __init__(self, n_qubits: int, reps: int = 2, entanglement: str = 'linear'):
        self.n_qubits = n_qubits
        self.reps = reps
        self.entanglement = entanglement
    
    def encode(self, x: np.ndarray) -> QuantumCircuit:
        circuit = QuantumCircuit(self.n_qubits)
        
        for _ in range(self.reps):
            for i in range(self.n_qubits):
                circuit.add_H_gate(i)
            
            # Single-qubit encoding: RZ(x_i) — no factor-of-2 to avoid
            # oscillatory kernel from angles exceeding 2π.
            for i in range(self.n_qubits):
                circuit.add_RZ_gate(i, x[i])
            
            # Two-qubit ZZ interaction: (π - x_i)(π - x_{i+1})
            # Factor-of-2 removed to keep angles in [-π², π²] instead of
            # [-2π², 2π²], avoiding the oscillatory regime.
            if self.entanglement == 'linear':
                for i in range(self.n_qubits - 1):
                    angle = (np.pi - x[i]) * (np.pi - x[i + 1])
                    circuit.add_CNOT_gate(i, i + 1)
                    circuit.add_RZ_gate(i + 1, angle)
                    circuit.add_CNOT_gate(i, i + 1)
            elif self.entanglement == 'circular':
                for i in range(self.n_qubits - 1):
                    angle = (np.pi - x[i]) * (np.pi - x[i + 1])
                    circuit.add_CNOT_gate(i, i + 1)
                    circuit.add_RZ_gate(i + 1, angle)
                    circuit.add_CNOT_gate(i, i + 1)
                angle = (np.pi - x[self.n_qubits - 1]) * (np.pi - x[0])
                circuit.add_CNOT_gate(self.n_qubits - 1, 0)
                circuit.add_RZ_gate(0, angle)
                circuit.add_CNOT_gate(self.n_qubits - 1, 0)
        
        return circuit


class PauliFeatureMapQulacs:
    """Pauli feature map with entanglement.

    Unlike the original product-state version, this adds CNOT + RZ
    entangling gates between adjacent qubits so the kernel can
    capture inter-feature correlations (linear topology).
    """

    def __init__(self, n_qubits: int, reps: int = 2, entanglement: str = 'linear'):
        self.n_qubits = n_qubits
        self.reps = reps
        self.entanglement = entanglement
    
    def encode(self, x: np.ndarray) -> QuantumCircuit:
        circuit = QuantumCircuit(self.n_qubits)
        
        for _ in range(self.reps):
            # Single-qubit Pauli encoding
            for i in range(self.n_qubits):
                circuit.add_H_gate(i)
            for i in range(self.n_qubits):
                circuit.add_RZ_gate(i, x[i])
                circuit.add_RX_gate(i, x[i])
            
            # Entangling layer (was missing entirely before)
            if self.entanglement == 'linear':
                for i in range(self.n_qubits - 1):
                    angle = (np.pi - x[i]) * (np.pi - x[i + 1])
                    circuit.add_CNOT_gate(i, i + 1)
                    circuit.add_RZ_gate(i + 1, angle)
                    circuit.add_CNOT_gate(i, i + 1)
            elif self.entanglement == 'circular':
                for i in range(self.n_qubits - 1):
                    angle = (np.pi - x[i]) * (np.pi - x[i + 1])
                    circuit.add_CNOT_gate(i, i + 1)
                    circuit.add_RZ_gate(i + 1, angle)
                    circuit.add_CNOT_gate(i, i + 1)
                angle = (np.pi - x[self.n_qubits - 1]) * (np.pi - x[0])
                circuit.add_CNOT_gate(self.n_qubits - 1, 0)
                circuit.add_RZ_gate(0, angle)
                circuit.add_CNOT_gate(self.n_qubits - 1, 0)
        
        return circuit


def compute_kernel_element(feature_map, x1: np.ndarray, x2: np.ndarray) -> float:
    circuit1 = feature_map.encode(x1)
    circuit2 = feature_map.encode(x2)
    
    state1 = QuantumState(feature_map.n_qubits)
    state2 = QuantumState(feature_map.n_qubits)
    
    circuit1.update_quantum_state(state1)
    circuit2.update_quantum_state(state2)
    
    inner_product = state1.get_vector().conj() @ state2.get_vector()
    
    return np.abs(inner_product) ** 2


def compute_kernel_row(i, X, Y, feature_map, symmetric):
    row = np.zeros(len(Y) if not symmetric else i + 1)
    for j in range(len(Y) if not symmetric else i + 1):
        row[j] = compute_kernel_element(feature_map, X[i], Y[j])
    return i, row


def _compute_kernel_chunk(pairs, X, Y, feature_map):
    """Compute a chunk of (i, j) kernel elements for balanced parallelism."""
    results = []
    for i, j in pairs:
        results.append((i, j, compute_kernel_element(feature_map, X[i], Y[j])))
    return results


def compute_kernel_matrix(feature_map, X: np.ndarray, Y: np.ndarray = None, n_jobs: int = -1) -> np.ndarray:
    if Y is None:
        Y = X
        symmetric = True
    else:
        symmetric = False
    
    n_x = len(X)
    n_y = len(Y)
    K = np.zeros((n_x, n_y))
    
    if n_jobs == -1:
        n_jobs = multiprocessing.cpu_count()
    
    # Build element-level work list for balanced parallelism.
    # For symmetric kernels this is ~n(n+1)/2 pairs; for asymmetric n*m.
    if symmetric:
        all_pairs = [(i, j) for i in range(n_x) for j in range(i + 1)]
    else:
        all_pairs = [(i, j) for i in range(n_x) for j in range(n_y)]
    
    # Split into roughly equal chunks across workers
    n_chunks = min(n_jobs * 4, max(1, len(all_pairs)))
    chunks = [all_pairs[k::n_chunks] for k in range(n_chunks)]
    
    chunk_results = Parallel(n_jobs=n_jobs, backend='loky')(
        delayed(_compute_kernel_chunk)(chunk, X, Y, feature_map)
        for chunk in tqdm(chunks, desc="Computing kernel", leave=False)
    )
    
    for chunk in chunk_results:
        for i, j, val in chunk:
            K[i, j] = val
            if symmetric:
                K[j, i] = val
    
    return K


class GroupQSVM:
    """A single group-level QSVM with kernel caching.

    Key improvement: kernel matrices are cached after computation so
    that downstream code (weight estimation, decision functions,
    threshold tuning) never recomputes them.
    """

    def __init__(self, feature_indices: List[int], feature_map, C: float = 1.0):
        self.feature_indices = feature_indices
        self.feature_map = feature_map
        self.C = C
        self.minmax_scaler = MinMaxScaler(feature_range=(0, np.pi))
        self.svm = None
        self.X_train = None
        # Kernel caches — populated during fit / compute calls
        self._K_train: np.ndarray | None = None
        self._K_val: np.ndarray | None = None
        self._val_hash: int | None = None
        
    def preprocess(self, X: np.ndarray, fit: bool = False) -> np.ndarray:
        """Select group features, clean, and scale to [0, π].

        Simplified pipeline: the loader already maps features to [0, 1],
        so we only need nan cleaning + MinMax to [0, π]. The redundant
        StandardScaler step was removed.
        """
        X_group = X[:, self.feature_indices]
        X_clean = np.nan_to_num(X_group, nan=0.0, posinf=0.0, neginf=0.0)
        
        if fit:
            X_normalized = self.minmax_scaler.fit_transform(X_clean)
        else:
            X_normalized = self.minmax_scaler.transform(X_clean)
        
        return X_normalized
    
    def fit(self, X: np.ndarray, y: np.ndarray, n_jobs: int = -1):
        X_proc = self.preprocess(X, fit=True)
        self.X_train = X_proc
        
        # Compute and CACHE the training kernel
        self._K_train = compute_kernel_matrix(self.feature_map, X_proc, n_jobs=n_jobs)
        
        classes = np.unique(y)
        class_weights = compute_class_weight('balanced', classes=classes, y=y)
        class_weight_dict = dict(zip(classes, class_weights))
        
        self.svm = SVC(kernel='precomputed', C=self.C, class_weight=class_weight_dict)
        self.svm.fit(self._K_train, y)
        
        return self

    def _get_kernel(self, X: np.ndarray, n_jobs: int = -1) -> np.ndarray:
        """Return kernel of X against training data, using cache when possible."""
        X_proc = self.preprocess(X, fit=False)
        h = id(X)
        if h == self._val_hash and self._K_val is not None:
            return self._K_val
        K = compute_kernel_matrix(self.feature_map, X_proc, self.X_train, n_jobs=n_jobs)
        # Cache it (typically the val set, which is queried multiple times)
        self._K_val = K
        self._val_hash = h
        return K

    def compute_and_cache_val_kernel(self, X_val: np.ndarray, n_jobs: int = -1) -> np.ndarray:
        """Eagerly compute and cache the validation kernel matrix."""
        X_proc = self.preprocess(X_val, fit=False)
        self._K_val = compute_kernel_matrix(self.feature_map, X_proc, self.X_train, n_jobs=n_jobs)
        self._val_hash = id(X_val)
        return self._K_val
    
    def decision_function(self, X: np.ndarray, n_jobs: int = -1) -> np.ndarray:
        K_test = self._get_kernel(X, n_jobs=n_jobs)
        return self.svm.decision_function(K_test)
    
    def predict(self, X: np.ndarray, n_jobs: int = -1) -> np.ndarray:
        K_test = self._get_kernel(X, n_jobs=n_jobs)
        return self.svm.predict(K_test)

    def decision_function_precomputed(self, K: np.ndarray) -> np.ndarray:
        """Decision function on a precomputed kernel matrix (no recomputation)."""
        return self.svm.decision_function(K)

    def predict_precomputed(self, K: np.ndarray) -> np.ndarray:
        """Predict on a precomputed kernel matrix (no recomputation)."""
        return self.svm.predict(K)

    def get_train_kernel(self) -> np.ndarray:
        """Return the cached training kernel matrix."""
        return self._K_train


class EnsembleQSVM:
    def __init__(self, feature_groups: List[Dict], C: float = 1.0,
                 beta: float = 0.88,
                 fp_weight: float = 1.2,
                 threshold_range: Tuple[float, float] = (0.30, 0.70),
                 use_group_weights: bool = True,
                 meta_classifier_type: str = "gboost",
                 weight_temperature: float = 4.0):
        self.feature_groups = feature_groups
        self.C = C
        self.qsvms = []
        self.meta_classifier = None
        self.optimal_threshold = 0.0
        self.beta = beta
        self.fp_weight = fp_weight
        self.threshold_range = threshold_range
        self.decision_mean = None
        self.decision_std = None
        self.group_weights = None
        self.use_group_weights = use_group_weights
        self.meta_classifier_type = meta_classifier_type
        self.weight_temperature = weight_temperature
        
    def _normalize_decisions(self, decisions: np.ndarray) -> np.ndarray:
        return (decisions - self.decision_mean) / self.decision_std

    def _f_beta_score(self, y_true: np.ndarray, y_pred: np.ndarray, beta: float) -> float:
        tp = np.sum((y_true == 1) & (y_pred == 1))
        fp = np.sum((y_true == 0) & (y_pred == 1))
        fn = np.sum((y_true == 1) & (y_pred == 0))
        if tp == 0:
            return 0.0
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        beta2 = beta ** 2
        denom = (beta2 * precision + recall)
        return (1 + beta2) * precision * recall / denom if denom > 0 else 0.0

    def _threshold_loss(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        fp = np.sum((y_true == 0) & (y_pred == 1))
        fn = np.sum((y_true == 1) & (y_pred == 0))
        return fp * self.fp_weight + fn * 1.0

    def _find_threshold(self, meta_probs: np.ndarray, y_val: np.ndarray) -> Tuple[float, float, float]:
        best_fbeta = -1.0
        best_threshold = 0.5
        best_loss = np.inf
        low, high = self.threshold_range
        for threshold in np.linspace(low, high, 101):
            y_pred = (meta_probs > threshold).astype(int)
            fbeta = self._f_beta_score(y_val, y_pred, self.beta)
            loss = self._threshold_loss(y_val, y_pred)
            if (fbeta > best_fbeta) or (fbeta == best_fbeta and loss < best_loss):
                best_fbeta = fbeta
                best_threshold = threshold
                best_loss = loss
        return best_threshold, best_fbeta, best_loss

    def fit(self, X_train: np.ndarray, y_train: np.ndarray, X_val: np.ndarray = None, 
            y_val: np.ndarray = None, n_jobs: int = -1):
        
        if X_val is None:
            X_train_split, X_val, y_train_split, y_val = train_test_split(
                X_train, y_train, test_size=0.2, stratify=y_train, random_state=42
            )
        else:
            X_train_split = X_train
            y_train_split = y_train
        
        for group_config in tqdm(self.feature_groups, desc="Training QSVM groups"):
            print(f"\nTraining QSVM for {group_config['name']}")
            
            if group_config['feature_map'] == 'zz':
                feature_map = ZZFeatureMapQulacs(
                    n_qubits=len(group_config['features']),
                    reps=group_config.get('reps', 2),
                    entanglement=group_config.get('entanglement', 'linear')
                )
            else:
                feature_map = PauliFeatureMapQulacs(
                    n_qubits=len(group_config['features']),
                    reps=group_config.get('reps', 2),
                    entanglement=group_config.get('entanglement', 'linear')
                )
            
            qsvm = GroupQSVM(group_config['features'], feature_map, C=self.C)
            qsvm.fit(X_train_split, y_train_split, n_jobs=n_jobs)
            
            # Eagerly compute and cache the val kernel (reused 3-4 times below)
            K_val = qsvm.compute_and_cache_val_kernel(X_val, n_jobs=n_jobs)
            
            f1 = f1_score(y_val, qsvm.predict_precomputed(K_val))
            print(f"{group_config['name']} F1: {f1:.4f}")
            
            self.qsvms.append(qsvm)

        # Calculate performance-based weights (Fix 6: softer temperature)
        if self.use_group_weights:
            val_f1s = []
            for qsvm in self.qsvms:
                K_val_cached = qsvm._K_val  # already cached above
                val_pred = qsvm.predict_precomputed(K_val_cached)
                val_f1s.append(f1_score(y_val, val_pred))

            val_f1s = np.array(val_f1s)
            exp_f1s = np.exp(val_f1s * self.weight_temperature)
            self.group_weights = exp_f1s / exp_f1s.sum()
            print(f"\nGroup weights (T={self.weight_temperature}): {self.group_weights}")
        else:
            self.group_weights = np.ones(len(self.qsvms)) / max(len(self.qsvms), 1)
            print(f"\nGroup weights disabled. Using uniform weights: {self.group_weights}")
        
        # Use cached training kernels (no recomputation)
        train_decisions_raw = np.column_stack([
            qsvm.decision_function_precomputed(qsvm.get_train_kernel())
            for qsvm in self.qsvms
        ])
        train_decisions_raw = train_decisions_raw * self.group_weights
        
        # Use cached val kernels (no recomputation)
        val_decisions_raw = np.column_stack([
            qsvm.decision_function_precomputed(qsvm._K_val)
            for qsvm in self.qsvms
        ])
        val_decisions_raw = val_decisions_raw * self.group_weights

        # Fix 5: z-score using TRAINING statistics (not val) to avoid data leak
        self.decision_mean = np.mean(train_decisions_raw, axis=0)
        self.decision_std = np.std(train_decisions_raw, axis=0)
        self.decision_std[self.decision_std == 0] = 1.0
        train_decisions = self._normalize_decisions(train_decisions_raw)
        val_decisions = self._normalize_decisions(val_decisions_raw)
        
        # Compute sample weights for gradient boosting (it doesn't support class_weight)
        classes = np.unique(y_train_split)
        class_weights = compute_class_weight('balanced', classes=classes, y=y_train_split)
        class_weight_dict = dict(zip(classes, class_weights))
        sample_weights = np.array([class_weight_dict[label] for label in y_train_split])
        
        if self.meta_classifier_type == "logreg":
            self.meta_classifier = LogisticRegression(
                max_iter=1000,
                class_weight="balanced",
                solver="lbfgs"
            )
        else:
            # Meta-classifier: 100/3/0.05 balances capacity vs overfitting.
            # Diagnostic showed 50/2 was too weak (95.17%) while 100/3 hit 97.50%.
            self.meta_classifier = GradientBoostingClassifier(
                n_estimators=100,
                max_depth=3,
                learning_rate=0.05,
                min_samples_leaf=5,
                subsample=0.8,
                random_state=42
            )
        self.meta_classifier.fit(train_decisions, y_train_split, sample_weight=sample_weights)
        
        # Fix 9: Always use val-split threshold (CV threshold was in-sample for SVMs)
        meta_probs = self.meta_classifier.predict_proba(val_decisions)[:, 1]
        self.optimal_threshold, _, _ = self._find_threshold(meta_probs, y_val)
        best_fbeta = self._f_beta_score(
            y_val, (meta_probs > self.optimal_threshold).astype(int), self.beta
        )
        
        y_pred_standard = (meta_probs > self.optimal_threshold).astype(int)
        standard_f1 = f1_score(y_val, y_pred_standard)
        
        print("\nThreshold tuning (single validation split):")
        print(f"Chosen threshold: {self.optimal_threshold:.3f}")
        print(f"F_beta (beta={self.beta:.2f}): {best_fbeta:.4f}")
        print(f"Val F1 at chosen threshold: {standard_f1:.4f}")
        best_loss = self._threshold_loss(y_val, y_pred_standard)
        print(f"Validation loss (FP*{self.fp_weight:.2f} + FN*1.0): {best_loss:.1f}")
        
        return self
    
    def predict(self, X: np.ndarray, n_jobs: int = -1) -> np.ndarray:
        """Predict with meta-classifier + threshold. Boundary pruning removed (Fix 10)."""
        decisions_raw = np.column_stack([
            qsvm.decision_function(X, n_jobs=n_jobs) for qsvm in self.qsvms
        ])
        decisions_raw = decisions_raw * self.group_weights
        decisions = self._normalize_decisions(decisions_raw)
        meta_probs = self.meta_classifier.predict_proba(decisions)[:, 1]
        return (meta_probs > self.optimal_threshold).astype(int)
    
    def score(self, X: np.ndarray, y: np.ndarray, n_jobs: int = -1) -> Dict:
        y_pred = self.predict(X, n_jobs=n_jobs)
        
        return {
            'f1': f1_score(y, y_pred),
            'precision': precision_score(y, y_pred),
            'recall': recall_score(y, y_pred),
            'confusion_matrix': confusion_matrix(y, y_pred)
        }


def get_cicids_feature_groups(feature_names: List[str]) -> List[Dict]:
    """
    Create optimized groups with 5–6 features each for richer QSVM feature maps.
    
    Reduced ensemble from 6 to 4 groups by:
    - Removing Flow Timing (weakest performer, F1 ~0.59)
    - Keeping Packet Volume A/B (best performers, F1 ~0.83)
    - Keeping only one Directionality group (Directionality A)
    - Keeping TCP Flags A
    
    This reduces noise in decision space and allows boosting to work better
    with fewer, stronger learners.
    """
    feature_map = {name: i for i, name in enumerate(feature_names)}
    
    def get_feature_idx(keyword):
        """Get feature index by keyword match."""
        for name, idx in feature_map.items():
            if keyword.lower() in name.lower():
                return idx
        return None
    
    def get_features_by_keywords(keywords):
        """Get list of feature indices matching keywords."""
        indices = []
        for kw in keywords:
            idx = get_feature_idx(kw)
            if idx is not None and idx not in indices:
                indices.append(idx)
        return indices
    
    groups = []
    
    # REMOVED: Flow Timing group (F1 ~0.59 - weakest performer)
    # This was dragging down the ensemble
    
    # Packet Volume A (5-6 features): richer packet size/length statistics
    volume_a_features = get_features_by_keywords([
        'Average Packet Size',
        'Packet Length Mean',
        'Packet Length Std',
        'Packet Length Variance',
        'Total Length of Fwd Packets',
        'Total Length of Bwd Packets'
    ])
    if len(volume_a_features) >= 5:
        groups.append({
            'name': 'Packet Volume A',
            'features': volume_a_features[:6],
            'feature_map': 'zz',
            'reps': 2,
            'entanglement': 'circular'
        })
    
    # Packet Volume B (5-6 features): forward/backward length distribution
    volume_b_features = get_features_by_keywords([
        'Fwd Packet Length Mean',
        'Bwd Packet Length Mean',
        'Fwd Packet Length Std',
        'Bwd Packet Length Std',
        'Fwd Packet Length Max',
        'Bwd Packet Length Max'
    ])
    if len(volume_b_features) >= 5:
        groups.append({
            'name': 'Packet Volume B',
            'features': volume_b_features[:6],
            'feature_map': 'zz',
            'reps': 2,
            'entanglement': 'circular'
        })
    
    # Directionality A (5-6 features): flow direction metrics
    # Note: Only keeping one directionality group to reduce ensemble noise
    dir_a_features = get_features_by_keywords([
        'Total Length of Fwd Packets',
        'Total Length of Bwd Packets',
        'Flow Bytes/s',
        'Flow Packets/s',
        'Fwd Packet Length Mean',
        'Bwd Packet Length Mean'
    ])
    if not dir_a_features or len(dir_a_features) < 5:
        dir_a_features = get_features_by_keywords([
            'Fwd Header Length',
            'Bwd Header Length',
            'Flow Packets/s',
            'Flow Bytes/s',
            'Total Length of Fwd Packets',
            'Total Length of Bwd Packets'
        ])
    if len(dir_a_features) >= 5:
        groups.append({
            'name': 'Directionality A',
            'features': dir_a_features[:6],
            'feature_map': 'pauli',
            'reps': 3
        })
    
    # REMOVED: Directionality B group
    # Keeping only one directionality group to reduce contradictory margins
    
    # TCP Flags A (5-6 features) - KEPT
    flags_a_features = get_features_by_keywords([
        'SYN Flag Count',
        'ACK Flag Count',
        'FIN Flag Count',
        'RST Flag Count',
        'PSH Flag Count',
        'URG Flag Count'
    ])
    if len(flags_a_features) >= 5:
        groups.append({
            'name': 'TCP Flags A',
            'features': flags_a_features[:6],
            'feature_map': 'zz',
            'reps': 2,
            'entanglement': 'linear'
        })

    # IAT Statistics (5-6 features) - Strong DoS/DDoS indicator
    iat_features = get_features_by_keywords([
        'Flow IAT Mean',
        'Flow IAT Std',
        'Flow IAT Max',
        'Flow IAT Min',
        'Fwd IAT Total',
        'Bwd IAT Total'
    ])
    if len(iat_features) >= 5:
        groups.append({
            'name': 'IAT Statistics',
            'features': iat_features[:6],
            'feature_map': 'zz',
            'reps': 2,
            'entanglement': 'linear'
        })
    
    # REMOVED: TCP Flags B group
    # Only keeping one TCP Flags group to streamline ensemble
    
    # Fallback: if we got very few groups, create generic micro-groups
    if len(groups) < 3:
        n_features = min(len(feature_names), 24)
        chunk_size = 6
        for i in range(0, n_features, chunk_size):
            groups.append({
                'name': f'Micro-Group {i//chunk_size + 1}',
                'features': list(range(i, min(i + chunk_size, n_features))),
                'feature_map': 'zz',
                'reps': 2,
                'entanglement': 'linear'
            })
    
    return groups


def run_ensemble_qsvm(
    data_path: str = "data/raw/cicids/*.csv",
    max_samples: int = 2000,
    test_ratio: float = 0.2,
    C: float = 1.0,
    random_state: int = 42,
    n_jobs: int = -1
):
    print("="*60)
    print("IMPROVED ENSEMBLE QSVM FOR CIC-IDS-2017")
    print("="*60)
    
    # data = load_cicids_data(
    #     data_path=data_path,
    #     n_features=None,
    #     max_samples=max_samples,
    #     test_ratio=test_ratio,
    #     stratify_attack_types=True,
    #     attack_families=["dos", "port_scan", "web_attack", "infiltration"],
    #     random_state=random_state,
    #     verbose=True
    # )

    data = load_cicids_data(
        data_path=data_path,
        n_features=None,
        max_samples=max_samples,
        test_ratio=test_ratio,
        stratify_attack_types=True,
        attack_families=["dos", "port_scan", "web_attack", "infiltration"],
        split_by_file=False,
        random_state=random_state,
        verbose=True
    )
    
    X_train = data['X_train']
    X_test = data['X_test']
    y_train = (data['y_train'] == 1).astype(int)
    y_test = (data['y_test'] == 1).astype(int)
    feature_names = data.get('feature_names', [f'F{i}' for i in range(X_train.shape[1])])
    
    print(f"\nTraining samples: {len(X_train)}")
    print(f"Test samples: {len(X_test)}")
    print(f"Features: {len(feature_names)}")
    train_counts = dict(zip(*np.unique(y_train, return_counts=True)))
    test_counts = dict(zip(*np.unique(y_test, return_counts=True)))
    print(f"Class distribution (train): {train_counts}")
    print(f"Class distribution (test): {test_counts}")
    
    feature_groups = get_cicids_feature_groups(feature_names)
    print(f"\nCreated {len(feature_groups)} feature groups (reduced from 6):")
    for group in feature_groups:
        print(f"  {group['name']}: {len(group['features'])} features")
    
    ensemble = EnsembleQSVM(
        feature_groups,
        C=C,
        beta=0.90,
        fp_weight=1.0,
        threshold_range=(0.30, 0.70),
        weight_temperature=4.0
    )
    ensemble.fit(X_train, y_train, n_jobs=n_jobs)
    
    print("\n" + "="*60)
    print("TEST SET EVALUATION")
    print("="*60)
    
    results = ensemble.score(X_test, y_test, n_jobs=n_jobs)
    
    print(f"\nF1 Score: {results['f1']:.4f}")
    print(f"Precision: {results['precision']:.4f}")
    print(f"Recall: {results['recall']:.4f}")
    
    print("\nConfusion Matrix:")
    print(results['confusion_matrix'])
    
    y_pred = ensemble.predict(X_test, n_jobs=n_jobs)
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=['Normal', 'Attack']))
    
    print("\n" + "="*60)
    print(f"Baseline: 94.40%")
    print(f"Your result: {results['f1']*100:.2f}%")
    print(f"Gap: {results['f1']*100 - 94.40:.2f}%")
    print("="*60)
    
    return results


if __name__ == "__main__":
    results = run_ensemble_qsvm(
        data_path="data/raw/cicids/*.csv",
        max_samples=2000,
        test_ratio=0.2,
        C=1.0,
        random_state=42,
        n_jobs=-1
    )
