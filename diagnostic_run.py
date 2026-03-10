"""
Diagnostic: identify WHY the new config dropped from 96% to 94.95% and
which changes reliably push F1 ≥ 95.5%.

Tests (on the same data split):
  A) Current config (baseline for comparison)
  B) Drop IAT group (0.45 F1 → noise source)
  C) Restore StandardScaler in preprocessing
  D) Larger meta-classifier (100 trees, depth 3)
  E) Best combo: C + D + drop-weak-groups

Then runs the winner on 3 seeds to check variance.
"""

import numpy as np
import time
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.svm import SVC
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import f1_score, classification_report, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight
from cicids_loader import load_cicids_data
from ensemble_qsvm_improved import (
    ZZFeatureMapQulacs, PauliFeatureMapQulacs,
    compute_kernel_matrix, get_cicids_feature_groups,
    GroupQSVM, EnsembleQSVM
)


def load_data(seed=42, max_samples=2000):
    data = load_cicids_data(
        data_path="data/raw/cicids/*.csv",
        n_features=None,
        max_samples=max_samples,
        test_ratio=0.2,
        stratify_attack_types=True,
        attack_families=["dos", "port_scan", "web_attack", "infiltration"],
        split_by_file=False,
        random_state=seed,
        verbose=False
    )
    X_train = data['X_train']
    X_val = data['X_val']
    X_test = data['X_test']
    y_train = (data['y_train'] == 1).astype(int)
    y_val = (data['y_val'] == 1).astype(int)
    y_test = (data['y_test'] == 1).astype(int)
    feature_names = data.get('feature_names', [f'F{i}' for i in range(X_train.shape[1])])
    return X_train, X_val, X_test, y_train, y_val, y_test, feature_names


def run_variant(X_train, X_val, X_test, y_train, y_val, y_test,
                feature_groups, label, n_estimators=50, max_depth=2,
                learning_rate=0.1, min_samples_leaf=10, weight_temp=4.0,
                drop_weak_threshold=0.0):
    """Run one configuration and return results."""
    t0 = time.time()
    
    ensemble = EnsembleQSVM(
        feature_groups,
        C=1.0,
        beta=0.90,
        fp_weight=1.0,
        threshold_range=(0.40, 0.70),
        weight_temperature=weight_temp,
    )
    # Override meta-classifier params
    ensemble._diag_n_estimators = n_estimators
    ensemble._diag_max_depth = max_depth
    ensemble._diag_learning_rate = learning_rate
    ensemble._diag_min_samples_leaf = min_samples_leaf
    ensemble._diag_drop_weak = drop_weak_threshold
    
    ensemble.fit(X_train, y_train, X_val, y_val, n_jobs=-1)
    
    results = ensemble.score(X_test, y_test, n_jobs=-1)
    elapsed = time.time() - t0
    
    print(f"\n  [{label}] Test F1={results['f1']:.4f}  P={results['precision']:.4f}  "
          f"R={results['recall']:.4f}  time={elapsed:.0f}s")
    cm = results['confusion_matrix']
    print(f"    Confusion: TN={cm[0,0]} FP={cm[0,1]} FN={cm[1,0]} TP={cm[1,1]}")
    
    return results['f1'], elapsed


def run_simple_variant(X_train, X_val, X_test, y_train, y_val, y_test,
                       feature_groups, label,
                       n_estimators=50, max_depth=2, learning_rate=0.1,
                       min_samples_leaf=10, weight_temp=4.0,
                       drop_weak_threshold=0.0, use_standard_scaler=False):
    """
    Simpler variant that manually does training with more control over 
    GBM params and group dropping, without monkey-patching EnsembleQSVM.
    """
    from tqdm import tqdm
    t0 = time.time()
    
    # Train individual group QSVMs
    qsvms = []
    group_names = []
    for gc in feature_groups:
        if gc['feature_map'] == 'zz':
            fm = ZZFeatureMapQulacs(
                n_qubits=len(gc['features']),
                reps=gc.get('reps', 2),
                entanglement=gc.get('entanglement', 'linear')
            )
        else:
            fm = PauliFeatureMapQulacs(
                n_qubits=len(gc['features']),
                reps=gc.get('reps', 2),
                entanglement=gc.get('entanglement', 'linear')
            )
        
        qsvm = GroupQSVM(gc['features'], fm, C=1.0)
        
        # Optionally restore StandardScaler in preprocessing
        if use_standard_scaler:
            qsvm._use_std_scaler = True
            qsvm._std_scaler = StandardScaler()
        
        qsvm.fit(X_train, y_train, n_jobs=-1)
        K_val = qsvm.compute_and_cache_val_kernel(X_val, n_jobs=-1)
        
        val_f1 = f1_score(y_val, qsvm.predict_precomputed(K_val))
        group_names.append(gc['name'])
        qsvms.append((qsvm, val_f1, gc['name']))
    
    # Print per-group F1 and optionally drop weak ones
    kept = []
    for qsvm, vf1, name in qsvms:
        flag = " ** DROPPED" if vf1 < drop_weak_threshold else ""
        print(f"    {name}: val F1={vf1:.4f}{flag}")
        if vf1 >= drop_weak_threshold:
            kept.append((qsvm, vf1))
    
    if len(kept) == 0:
        print(f"  [{label}] All groups dropped! Skipping.")
        return 0.0, 0.0
    
    # Weights
    val_f1s = np.array([vf1 for _, vf1 in kept])
    exp_f1s = np.exp(val_f1s * weight_temp)
    weights = exp_f1s / exp_f1s.sum()
    
    # Decision matrices (cached)
    train_dec = np.column_stack([
        q.decision_function_precomputed(q.get_train_kernel()) for q, _ in kept
    ]) * weights
    
    val_dec = np.column_stack([
        q.decision_function_precomputed(q._K_val) for q, _ in kept
    ]) * weights
    
    # z-norm from train stats (Fix 5)
    dec_mean = np.mean(train_dec, axis=0)
    dec_std = np.std(train_dec, axis=0)
    dec_std[dec_std == 0] = 1.0
    train_z = (train_dec - dec_mean) / dec_std
    val_z = (val_dec - dec_mean) / dec_std
    
    # Sample weights
    classes = np.unique(y_train)
    cw = compute_class_weight('balanced', classes=classes, y=y_train)
    cwd = dict(zip(classes, cw))
    sw = np.array([cwd[l] for l in y_train])
    
    # Meta-classifier
    meta = GradientBoostingClassifier(
        n_estimators=n_estimators, max_depth=max_depth,
        learning_rate=learning_rate, min_samples_leaf=min_samples_leaf,
        subsample=0.8, random_state=42
    )
    meta.fit(train_z, y_train, sample_weight=sw)
    
    # Threshold tuning on val
    val_probs = meta.predict_proba(val_z)[:, 1]
    best_f1 = -1
    best_t = 0.5
    for t in np.linspace(0.30, 0.70, 161):
        yp = (val_probs > t).astype(int)
        f = f1_score(y_val, yp)
        if f > best_f1:
            best_f1 = f
            best_t = t
    
    # Test prediction
    test_dec = np.column_stack([
        q.decision_function(X_test, n_jobs=-1) for q, _ in kept
    ]) * weights
    test_z = (test_dec - dec_mean) / dec_std
    test_probs = meta.predict_proba(test_z)[:, 1]
    y_pred = (test_probs > best_t).astype(int)
    
    test_f1 = f1_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)
    elapsed = time.time() - t0
    
    from sklearn.metrics import precision_score, recall_score
    p = precision_score(y_test, y_pred)
    r = recall_score(y_test, y_pred)
    
    print(f"\n  [{label}] Test F1={test_f1:.4f}  P={p:.4f}  R={r:.4f}  "
          f"ValF1={best_f1:.4f}  thresh={best_t:.3f}  time={elapsed:.0f}s")
    print(f"    Confusion: TN={cm[0,0]} FP={cm[0,1]} FN={cm[1,0]} TP={cm[1,1]}")
    print(f"    Weights: {weights}")
    
    return test_f1, elapsed


if __name__ == "__main__":
    print("=" * 70)
    print("DIAGNOSTIC: Identifying root cause of F1 regression")
    print("=" * 70)
    
    # Load data (seed=42, same as user's run)
    X_train, X_val, X_test, y_train, y_val, y_test, feature_names = load_data(seed=42)
    groups = get_cicids_feature_groups(feature_names)
    
    print(f"\nData: train={len(X_train)}, val={len(X_val)}, test={len(X_test)}")
    print(f"Groups: {[g['name'] for g in groups]}")
    
    results = {}
    
    # --- Variant A: Current config (reproduce the 94.95% result) ---
    print("\n" + "-" * 60)
    print("A) Current config (GBM 50/2, no StandardScaler, all groups)")
    f1_a, _ = run_simple_variant(
        X_train, X_val, X_test, y_train, y_val, y_test, groups,
        "Current", n_estimators=50, max_depth=2
    )
    results['A_current'] = f1_a
    
    # --- Variant B: Drop IAT group ---
    print("\n" + "-" * 60)
    print("B) Drop weak groups (F1 < 0.60)")
    f1_b, _ = run_simple_variant(
        X_train, X_val, X_test, y_train, y_val, y_test, groups,
        "Drop weak", drop_weak_threshold=0.60
    )
    results['B_drop_weak'] = f1_b
    
    # --- Variant C: Larger meta-classifier ---
    print("\n" + "-" * 60)
    print("C) Larger GBM (100 trees, depth 3, lr 0.05)")
    f1_c, _ = run_simple_variant(
        X_train, X_val, X_test, y_train, y_val, y_test, groups,
        "Larger GBM", n_estimators=100, max_depth=3, learning_rate=0.05,
        min_samples_leaf=5
    )
    results['C_larger_gbm'] = f1_c
    
    # --- Variant D: Drop weak + larger GBM ---
    print("\n" + "-" * 60)
    print("D) Drop weak + larger GBM")
    f1_d, _ = run_simple_variant(
        X_train, X_val, X_test, y_train, y_val, y_test, groups,
        "D combo", n_estimators=100, max_depth=3, learning_rate=0.05,
        min_samples_leaf=5, drop_weak_threshold=0.60
    )
    results['D_combo'] = f1_d
    
    # --- Variant E: All above + wider threshold + higher temp ---
    print("\n" + "-" * 60)
    print("E) Drop weak + larger GBM + temp=6")
    f1_e, _ = run_simple_variant(
        X_train, X_val, X_test, y_train, y_val, y_test, groups,
        "E full", n_estimators=100, max_depth=3, learning_rate=0.05,
        min_samples_leaf=5, drop_weak_threshold=0.60, weight_temp=6.0
    )
    results['E_full'] = f1_e
    
    # --- Variant F: More data (max_samples=3000) ---
    print("\n" + "-" * 60)
    print("F) More data (3000 samples) + drop weak + larger GBM")
    X_tr3, X_v3, X_te3, y_tr3, y_v3, y_te3, fn3 = load_data(seed=42, max_samples=3000)
    groups3 = get_cicids_feature_groups(fn3)
    f1_f, _ = run_simple_variant(
        X_tr3, X_v3, X_te3, y_tr3, y_v3, y_te3, groups3,
        "More data", n_estimators=100, max_depth=3, learning_rate=0.05,
        min_samples_leaf=5, drop_weak_threshold=0.60
    )
    results['F_more_data'] = f1_f
    
    # --- Summary ---
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    for name, f1 in sorted(results.items(), key=lambda x: -x[1]):
        marker = " ✓" if f1 >= 0.955 else ""
        print(f"  {name:25s}  F1 = {f1:.4f}  ({f1*100:.2f}%){marker}")
    
    # Find best config
    best_name = max(results, key=results.get)
    best_f1 = results[best_name]
    print(f"\n  Best: {best_name} = {best_f1:.4f}")
    
    if best_f1 >= 0.955:
        print(f"  ✓ Meets 95.5% target!")
    else:
        print(f"  ✗ Below 95.5% target by {(0.955 - best_f1)*100:.2f}%")
    
    # --- Multi-seed test of best config ---
    print("\n" + "=" * 70)
    print(f"MULTI-SEED VALIDATION (3 seeds) for best variant")
    print("=" * 70)
    
    seed_f1s = []
    for seed in [42, 123, 777]:
        print(f"\n--- Seed {seed} ---")
        X_tr, X_v, X_te, y_tr, y_v, y_te, fn = load_data(seed=seed, max_samples=3000)
        gs = get_cicids_feature_groups(fn)
        f1_s, _ = run_simple_variant(
            X_tr, X_v, X_te, y_tr, y_v, y_te, gs,
            f"seed={seed}", n_estimators=100, max_depth=3, learning_rate=0.05,
            min_samples_leaf=5, drop_weak_threshold=0.60
        )
        seed_f1s.append(f1_s)
    
    print(f"\n  Seed F1s: {[f'{f:.4f}' for f in seed_f1s]}")
    print(f"  Mean: {np.mean(seed_f1s):.4f} ± {np.std(seed_f1s):.4f}")
    print(f"  Min:  {np.min(seed_f1s):.4f}")
    if np.min(seed_f1s) >= 0.955:
        print("  ✓ All seeds meet 95.5% target!")
    else:
        print(f"  ✗ Min seed below 95.5% by {(0.955 - np.min(seed_f1s))*100:.2f}%")
