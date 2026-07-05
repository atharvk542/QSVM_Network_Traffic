import json
import numpy as np
from pathlib import Path

from experiments import load_dataset, compute_group_params
from qsvm_model import ProjectedKernelQSVM
from grouping import get_conditional_mi_groups
from hardware_kernel import (
    build_pennylane_qnode,
    build_zz_qnode,
    get_ibm_device,
    extract_zzz_adj_hardware_batch,
)
from sklearn.svm import SVC
from sklearn.metrics import f1_score

data = load_dataset("satellite", "data/raw/adbench", max_samples=200, random_state=42)
# max_samples=200 with the loader's default 60/20/20 split lands at n_train≈120

n_features = data["n_features"]
n_groups, group_size = compute_group_params(n_features, target_group_size=6)
groups, _ = get_conditional_mi_groups(
    data["X_train"], data["y_train"], n_groups=n_groups, group_size=group_size
)

print(f"Dataset: satellite  n_features={n_features}  n_groups={n_groups}  group_size={group_size}")
print(f"X_train shape: {data['X_train'].shape}  X_test shape: {data['X_test'].shape}")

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
print(f"\nSimulated F1: {sim_f1:.4f}")

device = get_ibm_device(group_size, backend_name="ibm_kingston", shots=1024)

_cache_train = Path("results/hw_Z_train.npy")
_cache_test  = Path("results/hw_Z_test.npy")

if _cache_train.exists() and _cache_test.exists():
    Z_train_hw = np.load(_cache_train)
    Z_test_hw  = np.load(_cache_test)
    print(f"  Loaded from cache: Z_train_hw={Z_train_hw.shape}  Z_test_hw={Z_test_hw.shape}")
else:
    zz_pairs = [(q, q + 1) for q in range(group_size - 1)]
    hw_Z_train_list, hw_Z_test_list = [], []

    for g, (fm, prep) in enumerate(zip(sim_model._feature_maps, sim_model._preprocessors)):
        print(f"  Hardware extraction — group {g + 1}/{n_groups}")
        z_qnode  = build_pennylane_qnode(fm, group_size, device)
        zz_qnode = build_zz_qnode(fm, group_size, device, zz_pairs)

        X_tr_g = prep.transform(data["X_train"])
        X_te_g = prep.transform(data["X_test"])

        hw_Z_train_list.append(
            extract_zzz_adj_hardware_batch(z_qnode, zz_qnode, X_tr_g, group_size)
        )
        hw_Z_test_list.append(
            extract_zzz_adj_hardware_batch(z_qnode, zz_qnode, X_te_g, group_size)
        )

    Z_train_hw = np.concatenate(hw_Z_train_list, axis=1)
    Z_test_hw  = np.concatenate(hw_Z_test_list, axis=1)

    # Cache immediately — protects against losing expensive hardware results if
    # anything downstream errors.
    Path("results").mkdir(exist_ok=True)
    np.save(_cache_train, Z_train_hw)
    np.save(_cache_test,  Z_test_hw)
    print(f"  Cached: Z_train_hw={Z_train_hw.shape}  Z_test_hw={Z_test_hw.shape}")

# ── SVM fit on hardware features ──────────────────────────────────────────────
gamma = 1.0 / (Z_train_hw.shape[1] * Z_train_hw.var())
svm = SVC(kernel="rbf", C=10.0, gamma=gamma, class_weight="balanced")
svm.fit(Z_train_hw, data["y_train"])
hw_f1 = f1_score(data["y_test"], svm.predict(Z_test_hw))

print(f"\nSimulated F1: {sim_f1:.4f}   Hardware F1: {hw_f1:.4f}")

json.dump(
    {"sim_f1": sim_f1, "hw_f1": hw_f1, "groups": len(groups)},
    open("results/hardware_validation.json", "w"),
    indent=2,
)
print("Saved results/hardware_validation.json")
