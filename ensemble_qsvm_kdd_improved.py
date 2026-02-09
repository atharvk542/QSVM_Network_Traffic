import numpy as np
import pandas as pd
from typing import List, Dict, Tuple
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.svm import SVC
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import f1_score, precision_score, recall_score, classification_report, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight
from qulacs import QuantumCircuit, QuantumState
from joblib import Parallel, delayed
import multiprocessing
from tqdm import tqdm

from ls_qsvm_kdd import load_and_preprocess_kdd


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
            
            for i in range(self.n_qubits):
                circuit.add_RZ_gate(i, 2.0 * x[i])
            
            if self.entanglement == 'linear':
                for i in range(self.n_qubits - 1):
                    angle = 2.0 * (np.pi - x[i]) * (np.pi - x[i + 1])
                    circuit.add_CNOT_gate(i, i + 1)
                    circuit.add_RZ_gate(i + 1, angle)
                    circuit.add_CNOT_gate(i, i + 1)
            elif self.entanglement == 'circular':
                for i in range(self.n_qubits - 1):
                    angle = 2.0 * (np.pi - x[i]) * (np.pi - x[i + 1])
                    circuit.add_CNOT_gate(i, i + 1)
                    circuit.add_RZ_gate(i + 1, angle)
                    circuit.add_CNOT_gate(i, i + 1)
                angle = 2.0 * (np.pi - x[self.n_qubits - 1]) * (np.pi - x[0])
                circuit.add_CNOT_gate(self.n_qubits - 1, 0)
                circuit.add_RZ_gate(0, angle)
                circuit.add_CNOT_gate(self.n_qubits - 1, 0)
        
        return circuit


class PauliFeatureMapQulacs:
    def __init__(self, n_qubits: int, reps: int = 2):
        self.n_qubits = n_qubits
        self.reps = reps
    
    def encode(self, x: np.ndarray) -> QuantumCircuit:
        circuit = QuantumCircuit(self.n_qubits)
        
        for _ in range(self.reps):
            for i in range(self.n_qubits):
                circuit.add_H_gate(i)
            
            for i in range(self.n_qubits):
                circuit.add_RZ_gate(i, 2.0 * x[i])
                circuit.add_RX_gate(i, 2.0 * x[i])
        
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
    
    results = Parallel(n_jobs=n_jobs)(
        delayed(compute_kernel_row)(i, X, Y, feature_map, symmetric)
        for i in tqdm(range(n_x), desc="Computing kernel")
    )
    
    for i, row in results:
        if symmetric:
            K[i, :i+1] = row
            K[:i+1, i] = row
        else:
            K[i, :] = row
    
    return K


class GroupQSVM:
    def __init__(self, feature_indices: List[int], feature_map, C: float = 1.0):
        self.feature_indices = feature_indices
        self.feature_map = feature_map
        self.C = C
        self.scaler = StandardScaler()
        self.minmax_scaler = MinMaxScaler(feature_range=(0, 2 * np.pi))
        self.svm = None
        self.X_train = None
        
    def preprocess(self, X: np.ndarray, fit: bool = False) -> np.ndarray:
        X_group = X[:, self.feature_indices]
        X_clean = np.nan_to_num(X_group, nan=0.0, posinf=0.0, neginf=0.0)
        
        if fit:
            X_scaled = self.scaler.fit_transform(X_clean)
        else:
            X_scaled = self.scaler.transform(X_clean)
        
        X_clipped = np.clip(X_scaled, -5, 5)
        
        if fit:
            X_normalized = self.minmax_scaler.fit_transform(X_clipped)
        else:
            X_normalized = self.minmax_scaler.transform(X_clipped)
        
        return X_normalized
    
    def fit(self, X: np.ndarray, y: np.ndarray, n_jobs: int = -1):
        X_proc = self.preprocess(X, fit=True)
        self.X_train = X_proc
        
        K_train = compute_kernel_matrix(self.feature_map, X_proc, n_jobs=n_jobs)
        
        classes = np.unique(y)
        class_weights = compute_class_weight('balanced', classes=classes, y=y)
        class_weight_dict = dict(zip(classes, class_weights))
        
        self.svm = SVC(kernel='precomputed', C=self.C, class_weight=class_weight_dict)
        self.svm.fit(K_train, y)
        
        return self
    
    def decision_function(self, X: np.ndarray, n_jobs: int = -1) -> np.ndarray:
        X_proc = self.preprocess(X, fit=False)
        K_test = compute_kernel_matrix(self.feature_map, X_proc, self.X_train, n_jobs=n_jobs)
        return self.svm.decision_function(K_test)
    
    def predict(self, X: np.ndarray, n_jobs: int = -1) -> np.ndarray:
        X_proc = self.preprocess(X, fit=False)
        K_test = compute_kernel_matrix(self.feature_map, X_proc, self.X_train, n_jobs=n_jobs)
        return self.svm.predict(K_test)


class EnsembleQSVM:
    def __init__(self, feature_groups: List[Dict], C: float = 1.0,
                 beta: float = 0.88,
                 fp_weight: float = 1.2,
                 threshold_range: Tuple[float, float] = (0.45, 0.70),
                 prune_band: Tuple[float, float] = (0.48, 0.62)):
        self.feature_groups = feature_groups
        self.C = C
        self.qsvms = []
        self.meta_classifier = None
        self.optimal_threshold = 0.0
        self.beta = beta
        self.fp_weight = fp_weight
        self.threshold_range = threshold_range
        self.prune_band = prune_band
        self.decision_mean = None
        self.decision_std = None
        self.packet_volume_indices = []
        
    def _normalize_decisions(self, decisions: np.ndarray) -> np.ndarray:
        return (decisions - self.decision_mean) / self.decision_std

    def _f_beta_score(self, y_true: np.ndarray, y_pred: np.ndarray, beta: float) -> float:
        tp = np.sum((y_true == 1) & (y_pred == 1))
        fp = np.sum((y_true == -1) & (y_pred == 1))
        fn = np.sum((y_true == 1) & (y_pred == -1))
        if tp == 0:
            return 0.0
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        beta2 = beta ** 2
        denom = (beta2 * precision + recall)
        return (1 + beta2) * precision * recall / denom if denom > 0 else 0.0

    def _threshold_loss(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        fp = np.sum((y_true == -1) & (y_pred == 1))
        fn = np.sum((y_true == 1) & (y_pred == -1))
        return fp * self.fp_weight + fn * 1.0

    def _find_threshold(self, meta_probs: np.ndarray, y_val: np.ndarray) -> Tuple[float, float, float]:
        best_fbeta = -1.0
        best_threshold = 0.5
        best_loss = np.inf
        low, high = self.threshold_range
        for threshold in np.linspace(low, high, 101):
            y_pred = np.where(meta_probs > threshold, 1, -1)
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
                    reps=group_config.get('reps', 2)
                )
            
            qsvm = GroupQSVM(group_config['features'], feature_map, C=self.C)
            qsvm.fit(X_train_split, y_train_split, n_jobs=n_jobs)
            
            f1 = f1_score(y_val, qsvm.predict(X_val, n_jobs=n_jobs), pos_label=1)
            print(f"{group_config['name']} F1: {f1:.4f}")
            
            self.qsvms.append(qsvm)
            if 'Packet Volume' in group_config['name']:
                self.packet_volume_indices.append(len(self.qsvms) - 1)
        
        train_decisions_raw = np.column_stack([
            qsvm.decision_function(X_train_split, n_jobs=n_jobs)
            for qsvm in tqdm(self.qsvms, desc="Computing train decisions", leave=False)
        ])
        
        val_decisions_raw = np.column_stack([
            qsvm.decision_function(X_val, n_jobs=n_jobs)
            for qsvm in tqdm(self.qsvms, desc="Computing val decisions", leave=False)
        ])

        # Z-score QSVM outputs using validation statistics
        self.decision_mean = np.mean(val_decisions_raw, axis=0)
        self.decision_std = np.std(val_decisions_raw, axis=0)
        self.decision_std[self.decision_std == 0] = 1.0
        train_decisions = self._normalize_decisions(train_decisions_raw)
        val_decisions = self._normalize_decisions(val_decisions_raw)
        
        # Compute sample weights for gradient boosting (it doesn't support class_weight)
        classes = np.unique(y_train_split)
        class_weights = compute_class_weight('balanced', classes=classes, y=y_train_split)
        class_weight_dict = dict(zip(classes, class_weights))
        sample_weights = np.array([class_weight_dict[label] for label in y_train_split])
        
        self.meta_classifier = GradientBoostingClassifier(
            n_estimators=200,
            max_depth=3,
            learning_rate=0.05,
            random_state=42
        )
        self.meta_classifier.fit(train_decisions, y_train_split, sample_weight=sample_weights)
        
        # Threshold selection: maximize F_beta on validation (precision-biased)
        meta_probs = self.meta_classifier.predict_proba(val_decisions)[:, 1]
        self.optimal_threshold, best_fbeta, best_loss = self._find_threshold(meta_probs, y_val)
        
        y_pred_standard = np.where(meta_probs > self.optimal_threshold, 1, -1)
        standard_f1 = f1_score(y_val, y_pred_standard, pos_label=1)
        
        print("\nThreshold tuning (single validation split):")
        print(f"Chosen threshold: {self.optimal_threshold:.3f}")
        print(f"F_beta (beta={self.beta:.2f}): {best_fbeta:.4f}")
        print(f"Val F1 at chosen threshold: {standard_f1:.4f}")
        print(f"Validation loss (FP*{self.fp_weight:.2f} + FN*1.0): {best_loss:.1f}")
        
        return self
    
    def predict(self, X: np.ndarray, n_jobs: int = -1) -> np.ndarray:
        decisions_raw = np.column_stack([
            qsvm.decision_function(X, n_jobs=n_jobs) for qsvm in self.qsvms
        ])
        
        decisions = self._normalize_decisions(decisions_raw)
        meta_probs = self.meta_classifier.predict_proba(decisions)[:, 1]

        # Conditional ensemble pruning near the boundary
        t_low, t_high = self.prune_band
        band_mask = (meta_probs >= t_low) & (meta_probs <= t_high)
        if np.any(band_mask) and self.packet_volume_indices:
            packet_scores = np.mean(decisions[:, self.packet_volume_indices], axis=1)
            packet_probs = 1.0 / (1.0 + np.exp(-packet_scores))
            meta_probs = meta_probs.copy()
            meta_probs[band_mask] = packet_probs[band_mask]

        return np.where(meta_probs > self.optimal_threshold, 1, -1)
    
    def score(self, X: np.ndarray, y: np.ndarray, n_jobs: int = -1) -> Dict:
        y_pred = self.predict(X, n_jobs=n_jobs)
        
        return {
            'f1': f1_score(y, y_pred, pos_label=1),
            'precision': precision_score(y, y_pred, pos_label=1),
            'recall': recall_score(y, y_pred, pos_label=1),
            'confusion_matrix': confusion_matrix(y, y_pred)
        }


def get_kdd_feature_groups(feature_names: List[str]) -> List[Dict]:
    """
    Create optimized groups with 5–6 features each for richer QSVM feature maps.
    Uses NSL-KDD feature names from ls_qsvm_kdd.py preprocessing.
    """
    feature_map = {name: i for i, name in enumerate(feature_names)}
    
    def idx(name):
        return feature_map.get(name)

    def collect(names: List[str]) -> List[int]:
        indices = []
        for n in names:
            i = idx(n)
            if i is not None and i not in indices:
                indices.append(i)
        return indices

    groups = []

    # Packet Volume A
    volume_a = collect([
        'src_bytes', 'dst_bytes', 'count', 'srv_count',
        'dst_host_count', 'dst_host_srv_count'
    ])
    if len(volume_a) >= 5:
        groups.append({
            'name': 'Packet Volume A',
            'features': volume_a[:6],
            'feature_map': 'zz',
            'reps': 2,
            'entanglement': 'circular'
        })

    # Packet Volume B
    volume_b = collect([
        'dst_host_same_srv_rate', 'dst_host_diff_srv_rate',
        'dst_host_same_src_port_rate', 'dst_host_srv_diff_host_rate',
        'same_srv_rate', 'diff_srv_rate'
    ])
    if len(volume_b) >= 5:
        groups.append({
            'name': 'Packet Volume B',
            'features': volume_b[:6],
            'feature_map': 'zz',
            'reps': 2,
            'entanglement': 'circular'
        })

    # Directionality A
    directionality = collect([
        'serror_rate', 'srv_serror_rate',
        'rerror_rate', 'srv_rerror_rate',
        'src_bytes', 'dst_bytes'
    ])
    if len(directionality) >= 5:
        groups.append({
            'name': 'Directionality A',
            'features': directionality[:6],
            'feature_map': 'pauli',
            'reps': 3
        })

    # TCP Flags A
    flags = collect([
        'flag', 'logged_in', 'num_failed_logins',
        'is_guest_login', 'is_host_login', 'num_compromised'
    ])
    if len(flags) >= 5:
        groups.append({
            'name': 'TCP Flags A',
            'features': flags[:6],
            'feature_map': 'zz',
            'reps': 2,
            'entanglement': 'linear'
        })

    # Fallback: create generic groups if any are missing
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


def run_ensemble_qsvm_kdd(
    max_samples: int = 2000,
    balance_ratio: float = 1.0,
    C: float = 1.0,
    random_state: int = 42,
    n_jobs: int = -1
):
    print("="*60)
    print("IMPROVED ENSEMBLE QSVM FOR NSL-KDD")
    print("="*60)

    X_train, X_test, y_train, y_test, feature_names, _ = load_and_preprocess_kdd(
        max_samples=max_samples,
        balance_ratio=balance_ratio
    )

    print(f"\nTraining samples: {len(X_train)}")
    print(f"Test samples: {len(X_test)}")
    print(f"Features: {len(feature_names)}")
    train_counts = dict(zip(*np.unique(y_train, return_counts=True)))
    test_counts = dict(zip(*np.unique(y_test, return_counts=True)))
    print(f"Class distribution (train): {train_counts}")
    print(f"Class distribution (test): {test_counts}")

    feature_groups = get_kdd_feature_groups(feature_names)
    print(f"\nCreated {len(feature_groups)} feature groups (4 total expected):")
    for group in feature_groups:
        print(f"  {group['name']}: {len(group['features'])} features")

    ensemble = EnsembleQSVM(feature_groups, C=C)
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

    return results


if __name__ == "__main__":
    results = run_ensemble_qsvm_kdd(
        max_samples=2000,
        balance_ratio=1.0,
        C=1.0,
        random_state=42,
        n_jobs=-1
    )
