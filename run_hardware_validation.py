"""
Noisy-simulation validation entry script.

Runs the existing simulated ProjectedKernelQSVM pipeline on the Satellite dataset
(n_train~120, seed=42, ZZZ_adj, 6-feature groups), then re-extracts the same
features under a Qiskit fake-backend noise model (local Aer simulation
calibrated from a real IBM device snapshot) and compares F1 scores.

NOTE: this is a noisy-simulation check, not a live hardware run. Real
hardware access (ibm_kingston) was attempted but was not completed within
budget/queue constraints; see paper Methods for details. Swap
FAKE_BACKEND_NAME below and re-run against get_ibm_device(...) if hardware
access is restored.
"""

import json
import numpy as np
from pathlib import Path

from experiments import load_dataset, compute_group_params
from qsvm_model import ProjectedKernelQSVM
from grouping import get_conditional_mi_groups
from hardware_kernel import (
    build_pennylane_qnode,
    build_zz_qnode,
    get_fake_device,
    check_circuit_depth,
    extract_zzz_adj_hardware_batch,
)
from sklearn.svm import SVC
from sklearn.metrics import f1_score

FAKE_BACKEND_NAME = "FakeBrisbane"

# ── Data load ─────────────────────────────────────────────────────────────────
data = load_dataset("satellite", "data/raw/adbench", max_samples=200, random_state=42)
# max_samples=200 with the loader's default 60/20/20 split lands at n_train≈120

n_features = data["n_features"]
n_groups, group_size = compute_group_params(n_features, target_group_size=6)
groups, _ = get_conditional_mi_groups(
    data["X_train"], data["y_train"], n_groups=n_groups, group_size=group_size
)

print(f"Dataset: satellite  n_features={n_features}  n_groups={n_groups}  group_size={group_size}")
print(f"X_train shape: {data['X_train'].shape}  X_test shape: {data['X_test'].shape}")

# ── Simulated (exact) pipeline ────────────────────────────────────────────────
sim_model = ProjectedKernelQSVM(
    feature_groups=groups,
    C=10.0,
    use_kta=False,
    observable_set="ZZZ_adj",
    random_state=42,
    verbose=False,
)
sim_model.fit(data["X_train"], data["y_train"], data["X_val"], data["y_val"])
sim_f1 = sim_model.score(data["X_test"], data["y_test"])["f1"]
print(f"\nExact-simulation F1: {sim_f1:.4f}")

# ── Fake-backend (noisy) device setup ────────────────────────────────────────
device = get_fake_device(group_size, backend_name=FAKE_BACKEND_NAME, shots=1024)

# ── Circuit depth check ───────────────────────────────────────────────────────
# Circular entanglement (used in exact simulation) includes a wraparound CNOT
# that is not native to most hardware coupling maps; the transpiler routes it
# via SWAPs, silently inflating noise. Compare both so the choice is visible,
# then use linear entanglement for the noisy-backend circuits below.
print("\nCircuit depth diagnostics (structure only, dummy parameters):")
check_circuit_depth(group_size, n_layers=3, backend=device.backend, linear=False)
check_circuit_depth(group_size, n_layers=3, backend=device.backend, linear=True)
print()

# ── Noisy feature extraction ─────────────────────────────────────────────────
_cache_train = Path("results/noisy_Z_train_linear.npy")
_cache_test  = Path("results/noisy_Z_test_linear.npy")

if _cache_train.exists() and _cache_test.exists():
    Z_train_noisy = np.load(_cache_train)
    Z_test_noisy  = np.load(_cache_test)
    print(f"  Loaded from cache: Z_train_noisy={Z_train_noisy.shape}  Z_test_noisy={Z_test_noisy.shape}")
else:
    zz_pairs = [(q, q + 1) for q in range(group_size - 1)]
    noisy_Z_train_list, noisy_Z_test_list = [], []

    for g, (fm, prep) in enumerate(zip(sim_model._feature_maps, sim_model._preprocessors)):
        print(f"  Noisy extraction — group {g + 1}/{n_groups}")
        z_qnode  = build_pennylane_qnode(fm, group_size, device, force_linear=True)
        zz_qnode = build_zz_qnode(fm, group_size, device, zz_pairs, force_linear=True)

        X_tr_g = prep.transform(data["X_train"])
        X_te_g = prep.transform(data["X_test"])

        # extract_zzz_adj_hardware_batch now submits one broadcasted device
        # execution per circuit per group (2 executions/group) instead of one
        # execution per sample -- this is what made the previous live-hardware
        # attempt cost ~1900 job submissions across the full grid.
        noisy_Z_train_list.append(
            extract_zzz_adj_hardware_batch(z_qnode, zz_qnode, X_tr_g, group_size)
        )
        noisy_Z_test_list.append(
            extract_zzz_adj_hardware_batch(z_qnode, zz_qnode, X_te_g, group_size)
        )

    Z_train_noisy = np.concatenate(noisy_Z_train_list, axis=1)
    Z_test_noisy  = np.concatenate(noisy_Z_test_list, axis=1)

    Path("results").mkdir(exist_ok=True)
    np.save(_cache_train, Z_train_noisy)
    np.save(_cache_test,  Z_test_noisy)
    print(f"  Cached: Z_train_noisy={Z_train_noisy.shape}  Z_test_noisy={Z_test_noisy.shape}")

# ── SVM fit on noisy-simulation features ─────────────────────────────────────
# Same scale-rule bandwidth as the exact pipeline (no threshold tuning here).
gamma = 1.0 / (Z_train_noisy.shape[1] * Z_train_noisy.var())
svm = SVC(kernel="rbf", C=10.0, gamma=gamma, class_weight="balanced")
svm.fit(Z_train_noisy, data["y_train"])
noisy_f1 = f1_score(data["y_test"], svm.predict(Z_test_noisy))

print(f"\nExact-simulation F1: {sim_f1:.4f}   Noisy-simulation F1: {noisy_f1:.4f}")

with open("results/noisy_validation.json", "w") as f:
    json.dump(
        {
            "sim_f1": sim_f1,
            "noisy_f1": noisy_f1,
            "fake_backend": FAKE_BACKEND_NAME,
            "groups": len(groups),
            "note": "noisy local simulation (Qiskit fake backend), not live hardware",
        },
        f,
        indent=2,
    )
print("Saved results/noisy_validation.json")