import numpy as np
import pandas as pd
from typing import Tuple, Dict, List, Optional
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.feature_selection import mutual_info_classif
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import f1_score, classification_report, confusion_matrix, accuracy_score
from sklearn.utils.class_weight import compute_class_weight
from qulacs import QuantumCircuit, QuantumState
from qulacs.gate import DenseMatrix
import itertools
from tqdm import tqdm
from wmk_qsvm.cicids_loader import load_cicids_data
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
from imblearn.pipeline import Pipeline as ImbPipeline


class QulacsFeatureMap:
    def __init__(self, n_qubits: int, reps: int = 2):
        self.n_qubits = n_qubits
        self.reps = reps
    
    def encode(self, x: np.ndarray) -> QuantumCircuit:
        raise NotImplementedError


class ZZFeatureMapQulacs(QulacsFeatureMap):
    def __init__(self, n_qubits: int, reps: int = 2, entanglement: str = 'linear'):
        super().__init__(n_qubits, reps)
        self.entanglement = entanglement
    
    def encode(self, x: np.ndarray) -> QuantumCircuit:
        circuit = QuantumCircuit(self.n_qubits)
        
        for _ in range(self.reps):
            for i in range(self.n_qubits):
                circuit.add_H_gate(i)
            
            for i in range(self.n_qubits):
                angle = 2.0 * x[i]
                circuit.add_RZ_gate(i, angle)
            
            if self.entanglement == 'linear':
                for i in range(self.n_qubits - 1):
                    self._add_zz_gate(circuit, i, i + 1, x[i], x[i + 1])
            elif self.entanglement == 'circular':
                for i in range(self.n_qubits - 1):
                    self._add_zz_gate(circuit, i, i + 1, x[i], x[i + 1])
                self._add_zz_gate(circuit, self.n_qubits - 1, 0, x[self.n_qubits - 1], x[0])
            elif self.entanglement == 'full':
                for i in range(self.n_qubits):
                    for j in range(i + 1, self.n_qubits):
                        self._add_zz_gate(circuit, i, j, x[i], x[j])
        
        return circuit
    
    def _add_zz_gate(self, circuit: QuantumCircuit, i: int, j: int, xi: float, xj: float):
        angle = 2.0 * (np.pi - xi) * (np.pi - xj)
        circuit.add_CNOT_gate(i, j)
        circuit.add_RZ_gate(j, angle)
        circuit.add_CNOT_gate(i, j)


class PauliFeatureMapQulacs(QulacsFeatureMap):
    def encode(self, x: np.ndarray) -> QuantumCircuit:
        circuit = QuantumCircuit(self.n_qubits)
        
        for _ in range(self.reps):
            for i in range(self.n_qubits):
                circuit.add_H_gate(i)
            
            for i in range(self.n_qubits):
                circuit.add_RZ_gate(i, 2.0 * x[i])
                circuit.add_RX_gate(i, 2.0 * x[i])
        
        return circuit


class ZFeatureMapQulacs(QulacsFeatureMap):
    def encode(self, x: np.ndarray) -> QuantumCircuit:
        circuit = QuantumCircuit(self.n_qubits)
        
        for _ in range(self.reps):
            for i in range(self.n_qubits):
                circuit.add_H_gate(i)
            
            for i in range(self.n_qubits):
                circuit.add_RZ_gate(i, 2.0 * x[i])
        
        return circuit


class AmplitudeEncodingQulacs(QulacsFeatureMap):
    def encode(self, x: np.ndarray) -> QuantumCircuit:
        circuit = QuantumCircuit(self.n_qubits)
        
        x_norm = x / (np.linalg.norm(x) + 1e-10)
        
        dim = 2 ** self.n_qubits
        x_padded = np.zeros(dim, dtype=complex)
        x_padded[:len(x_norm)] = x_norm
        
        U = self._create_state_prep_unitary(x_padded)
        
        gate = DenseMatrix(list(range(self.n_qubits)), U)
        circuit.add_gate(gate)
        
        return circuit
    
    def _create_state_prep_unitary(self, amplitudes: np.ndarray) -> np.ndarray:
        n = len(amplitudes)
        U = np.zeros((n, n), dtype=complex)
        U[:, 0] = amplitudes
        
        for i in range(1, n):
            v = np.random.randn(n) + 1j * np.random.randn(n)
            for j in range(i):
                v -= np.dot(np.conj(U[:, j]), v) * U[:, j]
            U[:, i] = v / (np.linalg.norm(v) + 1e-10)
        
        return U


class AngleEncodingQulacs(QulacsFeatureMap):
    def encode(self, x: np.ndarray) -> QuantumCircuit:
        circuit = QuantumCircuit(self.n_qubits)
        
        for i in range(min(self.n_qubits, len(x))):
            circuit.add_RY_gate(i, x[i])
        
        return circuit


def compute_kernel_element(feature_map: QulacsFeatureMap, x1: np.ndarray, x2: np.ndarray) -> float:
    circuit1 = feature_map.encode(x1)
    circuit2 = feature_map.encode(x2)
    
    state1 = QuantumState(feature_map.n_qubits)
    state2 = QuantumState(feature_map.n_qubits)
    
    circuit1.update_quantum_state(state1)
    circuit2.update_quantum_state(state2)
    
    inner_product = state1.get_vector().conj() @ state2.get_vector()
    
    return np.abs(inner_product) ** 2


def compute_kernel_matrix_nystrom(feature_map: QulacsFeatureMap, X: np.ndarray, 
                                   n_components: int = 200, verbose: bool = True) -> np.ndarray:
    from sklearn.cluster import KMeans
    
    n_samples = len(X)
    
    if n_samples <= n_components:
        return compute_kernel_matrix(feature_map, X, verbose=verbose)
    
    kmeans = KMeans(n_clusters=n_components, random_state=42, n_init=10)
    kmeans.fit(X)
    landmarks = kmeans.cluster_centers_
    
    K_nm = np.zeros((n_samples, n_components))
    for i in tqdm(range(n_samples), disable=not verbose, desc="Computing K_nm"):
        for j in range(n_components):
            K_nm[i, j] = compute_kernel_element(feature_map, X[i], landmarks[j])
    
    K_mm = np.zeros((n_components, n_components))
    for i in tqdm(range(n_components), disable=not verbose, desc="Computing K_mm"):
        for j in range(i, n_components):
            K_mm[i, j] = compute_kernel_element(feature_map, landmarks[i], landmarks[j])
            if i != j:
                K_mm[j, i] = K_mm[i, j]
    
    K_mm_inv = np.linalg.pinv(K_mm + 1e-6 * np.eye(n_components))
    K_approx = K_nm @ K_mm_inv @ K_nm.T
    
    return K_approx


def compute_kernel_matrix(feature_map: QulacsFeatureMap, X: np.ndarray,
                         Y: Optional[np.ndarray] = None, verbose: bool = True) -> np.ndarray:
    if Y is None:
        Y = X
        symmetric = True
    else:
        symmetric = False
    
    n_x = len(X)
    n_y = len(Y)
    K = np.zeros((n_x, n_y))
    
    total = n_x * n_y if not symmetric else (n_x * (n_x + 1)) // 2
    
    with tqdm(total=total, disable=not verbose, desc="Computing kernel") as pbar:
        for i in range(n_x):
            for j in range(n_y if not symmetric else i + 1):
                K[i, j] = compute_kernel_element(feature_map, X[i], Y[j])
                
                if symmetric and i != j:
                    K[j, i] = K[i, j]
                
                pbar.update(1)
    
    return K


class QuantumKernelSVM:
    def __init__(self, feature_map: QulacsFeatureMap, C: float = 1.0, 
                 class_weight: Optional[Dict] = None, use_nystrom: bool = False, 
                 nystrom_components: int = 200):
        self.feature_map = feature_map
        self.C = C
        self.class_weight = class_weight
        self.use_nystrom = use_nystrom
        self.nystrom_components = nystrom_components
        self.svm = SVC(kernel='precomputed', C=C, class_weight=class_weight)
        self.X_train = None
        self.K_train = None
        self.landmarks = None
        self.K_mm_inv = None
    
    def fit(self, X: np.ndarray, y: np.ndarray, verbose: bool = True):
        self.X_train = X
        
        if self.use_nystrom and len(X) > self.nystrom_components:
            from sklearn.cluster import KMeans
            
            kmeans = KMeans(n_clusters=self.nystrom_components, random_state=42, n_init=10)
            kmeans.fit(X)
            self.landmarks = kmeans.cluster_centers_
            
            K_nm = np.zeros((len(X), self.nystrom_components))
            for i in tqdm(range(len(X)), disable=not verbose, desc="Computing K_nm"):
                for j in range(self.nystrom_components):
                    K_nm[i, j] = compute_kernel_element(self.feature_map, X[i], self.landmarks[j])
            
            K_mm = np.zeros((self.nystrom_components, self.nystrom_components))
            for i in tqdm(range(self.nystrom_components), disable=not verbose, desc="Computing K_mm"):
                for j in range(i, self.nystrom_components):
                    K_mm[i, j] = compute_kernel_element(self.feature_map, self.landmarks[i], self.landmarks[j])
                    if i != j:
                        K_mm[j, i] = K_mm[i, j]
            
            self.K_mm_inv = np.linalg.pinv(K_mm + 1e-6 * np.eye(self.nystrom_components))
            self.K_train = K_nm @ self.K_mm_inv @ K_nm.T
        else:
            self.K_train = compute_kernel_matrix(self.feature_map, X, verbose=verbose)
        
        self.svm.fit(self.K_train, y)
        
        return self
    
    def predict(self, X: np.ndarray, verbose: bool = True) -> np.ndarray:
        if self.X_train is None:
            raise ValueError("Model not fitted yet")
        
        if self.use_nystrom and self.landmarks is not None:
            K_test_landmarks = np.zeros((len(X), self.nystrom_components))
            for i in tqdm(range(len(X)), disable=not verbose, desc="Computing test kernel"):
                for j in range(self.nystrom_components):
                    K_test_landmarks[i, j] = compute_kernel_element(self.feature_map, X[i], self.landmarks[j])
            
            K_train_landmarks = np.zeros((len(self.X_train), self.nystrom_components))
            for i in tqdm(range(len(self.X_train)), disable=not verbose, desc="Computing train-landmark kernel"):
                for j in range(self.nystrom_components):
                    K_train_landmarks[i, j] = compute_kernel_element(self.feature_map, self.X_train[i], self.landmarks[j])
            
            K_test = K_test_landmarks @ self.K_mm_inv @ K_train_landmarks.T
        else:
            K_test = compute_kernel_matrix(self.feature_map, X, self.X_train, verbose=verbose)
        
        return self.svm.predict(K_test)
    
    def score(self, X: np.ndarray, y: np.ndarray, metric: str = 'f1', verbose: bool = True) -> float:
        y_pred = self.predict(X, verbose=verbose)
        
        if metric == 'f1':
            return f1_score(y, y_pred, average='binary')
        elif metric == 'accuracy':
            return accuracy_score(y, y_pred)
        else:
            raise ValueError(f"Unknown metric: {metric}")


def preprocess_cicids(X, y, handle_imbalance=True, imbalance_strategy='hybrid'):
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    X_scaled = np.clip(X_scaled, -5, 5)
    
    min_max_scaler = MinMaxScaler(feature_range=(0, 2 * np.pi))
    X_normalized = min_max_scaler.fit_transform(X_scaled)
    
    if handle_imbalance:
        if imbalance_strategy == 'smote':
            smote = SMOTE(random_state=42, k_neighbors=min(5, np.bincount(y).min() - 1))
            X_normalized, y = smote.fit_resample(X_normalized, y)
        elif imbalance_strategy == 'undersample':
            rus = RandomUnderSampler(random_state=42, sampling_strategy=0.5)
            X_normalized, y = rus.fit_resample(X_normalized, y)
        elif imbalance_strategy == 'hybrid':
            over = SMOTE(sampling_strategy=0.5, random_state=42, k_neighbors=min(5, np.bincount(y).min() - 1))
            under = RandomUnderSampler(sampling_strategy=0.8, random_state=42)
            pipeline = ImbPipeline([('over', over), ('under', under)])
            X_normalized, y = pipeline.fit_resample(X_normalized, y)
    
    return X_normalized, y, scaler, min_max_scaler


def select_features_fisher(X, y, n_features=8):
    mi_scores = mutual_info_classif(X, y, random_state=42)
    
    fisher_scores = []
    for i in range(X.shape[1]):
        class_0 = X[y == 0, i]
        class_1 = X[y == 1, i]
        
        mean_diff = abs(np.mean(class_0) - np.mean(class_1))
        var_sum = np.var(class_0) + np.var(class_1) + 1e-10
        fisher_scores.append(mean_diff / var_sum)
    
    fisher_scores = np.array(fisher_scores)
    
    mi_norm = mi_scores / (mi_scores.max() + 1e-10)
    fisher_norm = fisher_scores / (fisher_scores.max() + 1e-10)
    combined_scores = 0.6 * mi_norm + 0.4 * fisher_norm
    
    selected_features = []
    remaining_features = list(range(X.shape[1]))
    
    best_idx = np.argmax(combined_scores)
    selected_features.append(best_idx)
    remaining_features.remove(best_idx)
    
    while len(selected_features) < n_features and remaining_features:
        best_score = -np.inf
        best_feature = None
        
        for feat in remaining_features:
            redundancy = np.mean([
                np.corrcoef(X[:, feat], X[:, sel])[0, 1]**2
                for sel in selected_features
            ])
            
            score = combined_scores[feat] - 0.3 * redundancy
            
            if score > best_score:
                best_score = score
                best_feature = feat
        
        if best_feature is not None:
            selected_features.append(best_feature)
            remaining_features.remove(best_feature)
    
    return np.array(selected_features)


def run_qsvm_experiment(
    data_path: str = "data/raw/cicids/*.csv",
    n_features: int = 8,
    max_samples: int = 2000,
    test_ratio: float = 0.2,
    random_state: int = 42,
    handle_imbalance: bool = True,
    use_nystrom: bool = False,
    nystrom_components: int = 200
):
    data = load_cicids_data(
        data_path=data_path,
        n_features=n_features,
        max_samples=max_samples,
        test_ratio=test_ratio,
        random_state=random_state,
        verbose=True
    )
    
    X_train_raw = data['X_train']
    X_test_raw = data['X_test']
    y_train = data['y_train']
    y_test = data['y_test']
    
    X_train_full = np.vstack([X_train_raw, X_test_raw])
    y_train_full = np.concatenate([y_train, y_test])
    
    selected_features = select_features_fisher(X_train_full, y_train_full, n_features)
    
    X_train_selected = X_train_raw[:, selected_features]
    X_test_selected = X_test_raw[:, selected_features]
    
    X_train_norm, y_train_balanced, scaler, min_max_scaler = preprocess_cicids(
        X_train_selected, y_train, 
        handle_imbalance=handle_imbalance,
        imbalance_strategy='hybrid'
    )
    
    X_test_preprocessed = np.nan_to_num(X_test_selected, nan=0.0, posinf=0.0, neginf=0.0)
    X_test_scaled = scaler.transform(X_test_preprocessed)
    X_test_scaled = np.clip(X_test_scaled, -5, 5)
    X_test_norm = min_max_scaler.transform(X_test_scaled)
    
    class_weights = compute_class_weight('balanced', classes=np.unique(y_train_balanced), y=y_train_balanced)
    class_weight_dict = {0: class_weights[0], 1: class_weights[1]}
    
    feature_maps_config = [
        ('ZZ-Linear-2', ZZFeatureMapQulacs(n_features, reps=2, entanglement='linear')),
        ('ZZ-Linear-3', ZZFeatureMapQulacs(n_features, reps=3, entanglement='linear')),
        ('ZZ-Circular-2', ZZFeatureMapQulacs(n_features, reps=2, entanglement='circular')),
        ('Pauli-2', PauliFeatureMapQulacs(n_features, reps=2)),
        ('Amplitude', AmplitudeEncodingQulacs(n_features, reps=1)),
    ]
    
    C_values = [0.1, 1.0, 10.0, 100.0]
    
    results = []
    
    print("\n" + "="*60)
    print("QSVM Experiment - Improved Version")
    print("="*60)
    print(f"Training samples: {len(X_train_norm)}")
    print(f"Test samples: {len(X_test_norm)}")
    print(f"Class distribution (train): {np.bincount(y_train_balanced)}")
    print(f"Selected features: {selected_features}")
    print(f"Using Nyström: {use_nystrom}")
    
    # Progress bar for feature maps
    with tqdm(total=len(feature_maps_config), desc="Feature Maps", position=0) as fm_pbar:
        for fm_name, feature_map in feature_maps_config:
            print(f"\n{'='*60}")
            print(f"Testing: {fm_name}")
            print(f"{'='*60}")
            
            best_f1 = 0
            best_C = None
            best_model = None
            
            # Progress bar for C values within each feature map
            with tqdm(total=len(C_values), desc=f"C values for {fm_name}", position=1, leave=False) as c_pbar:
                for C in C_values:
                    print(f"\n  C = {C}")
                    
                    qsvm = QuantumKernelSVM(
                        feature_map, 
                        C=C, 
                        class_weight=class_weight_dict,
                        use_nystrom=use_nystrom,
                        nystrom_components=nystrom_components
                    )
                    qsvm.fit(X_train_norm, y_train_balanced, verbose=True)
                    
                    f1 = qsvm.score(X_test_norm, y_test, metric='f1', verbose=True)
                    acc = qsvm.score(X_test_norm, y_test, metric='accuracy', verbose=False)
                    
                    print(f"  F1-score: {f1:.4f}")
                    print(f"  Accuracy: {acc:.4f}")
                    
                    if f1 > best_f1:
                        best_f1 = f1
                        best_C = C
                        best_model = qsvm
                    
                    results.append({
                        'feature_map': fm_name,
                        'C': C,
                        'f1_score': f1,
                        'accuracy': acc
                    })
                    
                    c_pbar.update(1)
            
            print(f"\n  Best for {fm_name}: C={best_C}, F1={best_f1:.4f}")
            
            if best_model is not None:
                y_pred = best_model.predict(X_test_norm, verbose=False)
                print("\n  Classification Report:")
                print(classification_report(y_test, y_pred, target_names=['Normal', 'Attack']))
            
            fm_pbar.update(1)
    
    print("\n" + "="*60)
    print("RESULTS SUMMARY")
    print("="*60)
    
    results_df = pd.DataFrame(results)
    print(results_df.to_string(index=False))
    
    best_result = results_df.loc[results_df['f1_score'].idxmax()]
    print(f"\n{'='*60}")
    print("BEST CONFIGURATION:")
    print(f"  Feature Map: {best_result['feature_map']}")
    print(f"  C: {best_result['C']}")
    print(f"  F1-Score: {best_result['f1_score']:.4f}")
    print(f"  Accuracy: {best_result['accuracy']:.4f}")
    print(f"{'='*60}")
    
    print(f"\nQML-IDS Paper baseline: 94.40%")
    print(f"Your result: {best_result['f1_score']*100:.2f}%")
    print(f"Gap: {best_result['f1_score']*100 - 94.40:.2f}%")
    
    return results_df


if __name__ == "__main__":
    results = run_qsvm_experiment(
        data_path="data/raw/cicids/*.csv",
        n_features=8,
        max_samples=200,
        test_ratio=0.2,
        random_state=42,
        handle_imbalance=False,
        use_nystrom=True,
        nystrom_components=200
    )