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
from wmk_qsvm.cicids_loader import load_cicids_data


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
    def __init__(self, feature_groups: List[Dict], C: float = 1.0):
        self.feature_groups = feature_groups
        self.C = C
        self.qsvms = []
        self.meta_classifier = None
        self.optimal_threshold = 0.0
        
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
            
            f1 = f1_score(y_val, qsvm.predict(X_val, n_jobs=n_jobs))
            print(f"{group_config['name']} F1: {f1:.4f}")
            
            self.qsvms.append(qsvm)
        
        train_decisions = np.column_stack([
            qsvm.decision_function(X_train_split, n_jobs=n_jobs)
            for qsvm in tqdm(self.qsvms, desc="Computing train decisions", leave=False)
        ])
        
        val_decisions = np.column_stack([
            qsvm.decision_function(X_val, n_jobs=n_jobs)
            for qsvm in tqdm(self.qsvms, desc="Computing val decisions", leave=False)
        ])
        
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
        
        meta_probs = self.meta_classifier.predict_proba(val_decisions)[:, 1]
        
        best_f1 = 0
        best_threshold = 0
        for threshold in np.linspace(-2, 2, 100):
            y_pred = (meta_probs > threshold).astype(int)
            f1 = f1_score(y_val, y_pred)
            if f1 > best_f1:
                best_f1 = f1
                best_threshold = threshold
        
        self.optimal_threshold = best_threshold
        print(f"\nOptimal threshold: {self.optimal_threshold:.3f}, Val F1: {best_f1:.4f}")
        
        return self
    
    def predict(self, X: np.ndarray, n_jobs: int = -1) -> np.ndarray:
        decisions = np.column_stack([
            qsvm.decision_function(X, n_jobs=n_jobs) for qsvm in self.qsvms
        ])
        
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
    """Create micro-groups with max 3-4 features each for better QSVM performance."""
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
    
    # Flow Timing (3 features) - keep small
    timing_features = get_features_by_keywords(['Flow Duration', 'Flow IAT Mean', 'Flow IAT Std'])
    if not timing_features:
        timing_features = get_features_by_keywords(['Duration', 'IAT Mean', 'IAT Std'])
    if len(timing_features) >= 3:
        groups.append({
            'name': 'Flow Timing',
            'features': timing_features[:3],
            'feature_map': 'zz',
            'reps': 2,
            'entanglement': 'linear'
        })
    
    # Packet Volume A (3 features): counts and average size
    volume_a_features = get_features_by_keywords([
        'Total Fwd Packets', 'Total Backward Packets', 'Average Packet Size'
    ])
    if len(volume_a_features) >= 3:
        groups.append({
            'name': 'Packet Volume A',
            'features': volume_a_features[:3],
            'feature_map': 'zz',
            'reps': 2,
            'entanglement': 'circular'
        })
    
    # Packet Volume B (3 features): length statistics
    volume_b_features = get_features_by_keywords([
        'Fwd Packet Length Mean', 'Bwd Packet Length Mean', 'Packet Length Variance'
    ])
    if not volume_b_features or len(volume_b_features) < 3:
        volume_b_features = get_features_by_keywords([
            'Fwd Packet Length Mean', 'Bwd Packet Length Mean', 'Packet Length Std'
        ])
    if len(volume_b_features) >= 3:
        groups.append({
            'name': 'Packet Volume B',
            'features': volume_b_features[:3],
            'feature_map': 'zz',
            'reps': 2,
            'entanglement': 'circular'
        })
    
    # Directionality A (3 features): byte counts
    dir_a_features = get_features_by_keywords([
        'Total Length of Fwd Packets', 'Total Length of Bwd Packets', 'Flow Bytes/s'
    ])
    if not dir_a_features or len(dir_a_features) < 3:
        dir_a_features = get_features_by_keywords(['Fwd Header Length', 'Bwd Header Length', 'Flow Packets/s'])
    if len(dir_a_features) >= 3:
        groups.append({
            'name': 'Directionality A',
            'features': dir_a_features[:3],
            'feature_map': 'pauli',
            'reps': 3
        })
    
    # Directionality B (3 features): subflow metrics
    dir_b_features = get_features_by_keywords([
        'Subflow Fwd Bytes', 'Subflow Bwd Bytes', 'Subflow Fwd Packets'
    ])
    if len(dir_b_features) >= 3:
        groups.append({
            'name': 'Directionality B',
            'features': dir_b_features[:3],
            'feature_map': 'pauli',
            'reps': 3
        })
    
    # TCP Flags A (3 features)
    flags_a_features = get_features_by_keywords(['SYN Flag Count', 'ACK Flag Count', 'FIN Flag Count'])
    if len(flags_a_features) >= 3:
        groups.append({
            'name': 'TCP Flags A',
            'features': flags_a_features[:3],
            'feature_map': 'zz',
            'reps': 2,
            'entanglement': 'linear'
        })
    
    # TCP Flags B (3 features)
    flags_b_features = get_features_by_keywords(['RST Flag Count', 'PSH Flag Count', 'URG Flag Count'])
    if len(flags_b_features) >= 3:
        groups.append({
            'name': 'TCP Flags B',
            'features': flags_b_features[:3],
            'feature_map': 'zz',
            'reps': 2,
            'entanglement': 'linear'
        })
    
    # Fallback: if we got very few groups, create generic micro-groups
    if len(groups) < 3:
        n_features = min(len(feature_names), 18)
        chunk_size = 3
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
    print("ENSEMBLE QSVM FOR CIC-IDS-2017")
    print("="*60)
    
    data = load_cicids_data(
        data_path=data_path,
        n_features=None,
        max_samples=max_samples,
        test_ratio=test_ratio,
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
    print(f"\nCreated {len(feature_groups)} feature groups:")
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
    
    print("\n" + "="*60)
    print(f"Baseline (paper): 94.40%")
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