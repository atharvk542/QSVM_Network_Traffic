"""Quick 3-seed test of the updated ensemble QSVM."""
import numpy as np, time
from cicids_loader import load_cicids_data
from ensemble_qsvm_improved import EnsembleQSVM, get_cicids_feature_groups
from sklearn.metrics import f1_score, classification_report

SEEDS = [42, 123, 777]
results = []

for seed in SEEDS:
    print(f"\n{'='*60}")
    print(f"SEED {seed}")
    print(f"{'='*60}")
    
    data = load_cicids_data(
        data_path="data/raw/cicids/*.csv",
        n_features=None,
        max_samples=2000,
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
    
    feature_groups = get_cicids_feature_groups(feature_names)
    
    ensemble = EnsembleQSVM(
        feature_groups,
        C=1.0,
        beta=0.90,
        fp_weight=1.0,
        threshold_range=(0.30, 0.70),
        weight_temperature=4.0
    )
    
    t0 = time.time()
    ensemble.fit(X_train, y_train, X_val, y_val, n_jobs=-1)
    train_time = time.time() - t0
    
    res = ensemble.score(X_test, y_test, n_jobs=-1)
    
    print(f"\n  F1={res['f1']:.4f}  P={res['precision']:.4f}  R={res['recall']:.4f}  time={train_time:.0f}s")
    print(f"  Confusion:\n{res['confusion_matrix']}")
    
    results.append(res['f1'])

print(f"\n{'='*60}")
print("MULTI-SEED SUMMARY")
print(f"{'='*60}")
f1s = np.array(results)
for seed, f1 in zip(SEEDS, f1s):
    marker = " ✓" if f1 >= 0.955 else " ✗"
    print(f"  Seed {seed}: F1 = {f1:.4f} ({f1*100:.2f}%){marker}")
print(f"\n  Mean: {f1s.mean():.4f} ± {f1s.std():.4f}")
print(f"  Min:  {f1s.min():.4f}")
print(f"  Max:  {f1s.max():.4f}")
if f1s.min() >= 0.955:
    print("  ✓ ALL seeds ≥ 95.5%!")
elif f1s.mean() >= 0.955:
    print(f"  ~ Mean ≥ 95.5% but min seed is {f1s.min():.4f}")
else:
    print(f"  ✗ Mean below 95.5% target")
