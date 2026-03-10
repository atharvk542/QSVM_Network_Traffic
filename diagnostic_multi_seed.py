"""
Multi-seed diagnostic to understand variance and error patterns.
Runs the current EnsembleQSVM on 3 seeds, reports per-group and ensemble F1,
and analyzes per-group agreement on misclassified test samples.
"""
import numpy as np
import sys
import time
from sklearn.metrics import f1_score, classification_report, confusion_matrix
from cicids_loader import load_cicids_data
from ensemble_qsvm_improved import (
    EnsembleQSVM, get_cicids_feature_groups
)

SEEDS = [42, 123, 789]
MAX_SAMPLES = 2000
N_JOBS = -1


def run_one_seed(seed: int):
    print(f"\n{'='*60}")
    print(f"  SEED {seed}")
    print(f"{'='*60}")
    
    data = load_cicids_data(
        data_path="data/raw/cicids/*.csv",
        n_features=None,
        max_samples=MAX_SAMPLES,
        test_ratio=0.2,
        stratify_attack_types=True,
        attack_families=["dos", "port_scan", "web_attack", "infiltration"],
        split_by_file=False,
        random_state=seed,
        verbose=False,
    )
    
    X_train = data['X_train']
    X_test = data['X_test']
    y_train = (data['y_train'] == 1).astype(int)
    y_test = (data['y_test'] == 1).astype(int)
    feature_names = data.get('feature_names', [f'F{i}' for i in range(X_train.shape[1])])
    
    feature_groups = get_cicids_feature_groups(feature_names)
    
    ensemble = EnsembleQSVM(
        feature_groups,
        C=1.0,
        beta=0.90,
        fp_weight=1.0,
        threshold_range=(0.48, 0.68),
        weight_temperature=4.0,
    )
    
    t0 = time.time()
    ensemble.fit(X_train, y_train, n_jobs=N_JOBS)
    train_time = time.time() - t0
    
    # Per-group test predictions and F1
    group_f1s = []
    group_preds = []
    for i, qsvm in enumerate(ensemble.qsvms):
        pred = qsvm.predict(X_test, n_jobs=N_JOBS)
        f1 = f1_score(y_test, pred)
        group_f1s.append(f1)
        group_preds.append(pred)
        print(f"  {feature_groups[i]['name']:20s} test F1: {f1:.4f}")
    
    # Ensemble prediction
    y_pred = ensemble.predict(X_test, n_jobs=N_JOBS)
    ens_f1 = f1_score(y_test, y_pred)
    
    # Error analysis
    errors = y_pred != y_test
    fp_mask = (y_pred == 1) & (y_test == 0)
    fn_mask = (y_pred == 0) & (y_test == 1)
    
    print(f"\n  Ensemble test F1: {ens_f1:.4f}")
    print(f"  Threshold: {ensemble.optimal_threshold:.3f}")
    print(f"  Train time: {train_time:.1f}s")
    print(f"  FP: {fp_mask.sum()}, FN: {fn_mask.sum()}")
    print(f"  Group weights: {ensemble.group_weights}")
    
    # Per-group agreement on misclassified samples
    if errors.sum() > 0:
        print(f"\n  Error analysis ({errors.sum()} errors):")
        for i, name in enumerate(fg['name'] for fg in feature_groups):
            group_correct = (group_preds[i] == y_test)
            # How often does this group get it right when ensemble gets it wrong?
            right_when_ens_wrong = group_correct[errors].sum()
            print(f"    {name:20s}: correct on {right_when_ens_wrong}/{errors.sum()} ensemble errors")
    
    return {
        'seed': seed,
        'ensemble_f1': ens_f1,
        'group_f1s': group_f1s,
        'fp': fp_mask.sum(),
        'fn': fn_mask.sum(),
        'threshold': ensemble.optimal_threshold,
        'weights': ensemble.group_weights.copy(),
        'train_time': train_time,
    }


if __name__ == "__main__":
    all_results = []
    for seed in SEEDS:
        r = run_one_seed(seed)
        all_results.append(r)
    
    print(f"\n{'='*60}")
    print("  SUMMARY ACROSS SEEDS")
    print(f"{'='*60}")
    
    f1s = [r['ensemble_f1'] for r in all_results]
    print(f"  F1 scores: {[f'{f:.4f}' for f in f1s]}")
    print(f"  Mean F1:   {np.mean(f1s):.4f}  ±  {np.std(f1s):.4f}")
    print(f"  Min F1:    {np.min(f1s):.4f}")
    print(f"  Max F1:    {np.max(f1s):.4f}")
    
    # Per-group F1 across seeds
    n_groups = len(all_results[0]['group_f1s'])
    print(f"\n  Per-group test F1 (mean ± std across seeds):")
    for g in range(n_groups):
        gf1s = [r['group_f1s'][g] for r in all_results]
        print(f"    Group {g}: {np.mean(gf1s):.4f} ± {np.std(gf1s):.4f}")
    
    fps = [r['fp'] for r in all_results]
    fns = [r['fn'] for r in all_results]
    print(f"\n  FP: {fps}, FN: {fns}")
    print(f"  Mean errors: {np.mean(np.array(fps)+np.array(fns)):.1f}")
