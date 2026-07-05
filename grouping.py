"""All feature grouping strategies and CMI matrix computation."""

from __future__ import annotations

import warnings
from typing import Dict, List, Optional, Tuple

import numpy as np
import scipy.stats
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import minimum_spanning_tree
from sklearn.cluster import SpectralClustering

from utils import discretize_features, select_features_mi


def compute_conditional_mi_matrix(
    X: np.ndarray, y: np.ndarray, n_bins: int = 10
) -> np.ndarray:
    """
    Compute D×D matrix M where M[i,j] = I(f_i; f_j | y).

    For each class z, computes I(f_i; f_j | Z=z) via frequency-based entropy
    estimation on the class-conditional subset, then takes the class-weighted sum.
    Diagonal is set to 0 (self-CMI is not meaningful for grouping).
    """
    X_disc = discretize_features(X, n_bins).astype(int)
    D = X.shape[1]
    M = np.zeros((D, D), dtype=np.float64)

    classes = np.unique(y)
    class_probs = np.array([np.mean(y == c) for c in classes])
    eps = 1e-10

    for i in range(D):
        for j in range(i + 1, D):
            cmi_ij = 0.0
            for c, p_c in zip(classes, class_probs):
                mask = y == c
                n_c = int(mask.sum())
                if n_c < 2:
                    continue
                xi = X_disc[mask, i]
                xj = X_disc[mask, j]

                joint_hist, _, _ = np.histogram2d(
                    xi, xj,
                    bins=n_bins,
                    range=[[-0.5, n_bins - 0.5], [-0.5, n_bins - 0.5]],
                )
                joint_prob = (joint_hist + eps) / (joint_hist.sum() + eps * joint_hist.size)
                marg_i = joint_prob.sum(axis=1)
                marg_j = joint_prob.sum(axis=0)

                Hi = scipy.stats.entropy(marg_i)
                Hj = scipy.stats.entropy(marg_j)
                Hij = scipy.stats.entropy(joint_prob.ravel())

                mi_c = max(0.0, Hi + Hj - Hij)
                cmi_ij += p_c * mi_c

            M[i, j] = cmi_ij
            M[j, i] = cmi_ij

    return M


def balance_cluster_assignment(
    labels: np.ndarray,
    affinity_matrix: np.ndarray,
    n_groups: int,
    group_size: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Post-process spectral clustering labels so every cluster has exactly
    group_size members.

    If len(labels) > n_groups * group_size, surplus features (lowest max
    affinity to any other feature) are dropped first.

    Returns (balanced_labels, kept_indices) where kept_indices are the
    positions in the original labels array that were retained, and
    balanced_labels[i] is the group id for kept_indices[i].
    """
    n_keep = n_groups * group_size
    n_total = len(labels)
    all_idx = np.arange(n_total)

    # Drop surplus features ranked by lowest max affinity
    if n_total > n_keep:
        max_aff = affinity_matrix.max(axis=1)
        kept_pos = np.argsort(max_aff)[::-1][:n_keep]
        kept_pos = np.sort(kept_pos)
        all_idx = all_idx[kept_pos]
        labels = labels[kept_pos]
        affinity_matrix = affinity_matrix[np.ix_(kept_pos, kept_pos)]

    labels = labels.copy().tolist()

    # Iteratively move the weakest-link member of the largest cluster to the
    # smallest cluster it has the highest affinity to, until all are balanced.
    for _ in range(len(labels) * n_groups):
        counts = [labels.count(g) for g in range(n_groups)]
        max_g = int(np.argmax(counts))
        min_g = int(np.argmin(counts))
        if counts[max_g] <= group_size and counts[min_g] >= group_size:
            break

        members_of_max = [i for i, l in enumerate(labels) if l == max_g]
        within_aff = [
            float(affinity_matrix[i, members_of_max].mean()) for i in members_of_max
        ]
        weakest = members_of_max[int(np.argmin(within_aff))]

        candidate_groups = [g for g in range(n_groups) if counts[g] < group_size]
        if not candidate_groups:
            break
        members_by_group = {
            g: [i for i, l in enumerate(labels) if l == g] for g in candidate_groups
        }
        best_g = max(
            candidate_groups,
            key=lambda g: (
                float(affinity_matrix[weakest, members_by_group[g]].mean())
                if members_by_group[g] else 0.0
            ),
        )
        labels[weakest] = best_g

    return np.array(labels), all_idx


def mst_from_cmi(cmi_submatrix: np.ndarray) -> List[Tuple[int, int]]:
    """
    Compute the maximum spanning tree of the CMI graph for a single group.

    Returns MST edges as local qubit-index pairs (0 to group_size-1).
    Uses scipy minimum_spanning_tree on the negated matrix to get the maximum.
    """
    neg = -cmi_submatrix.copy()
    np.fill_diagonal(neg, 0.0)
    mst = minimum_spanning_tree(csr_matrix(neg))
    mst_coo = mst.tocoo()
    return list(zip(mst_coo.row.tolist(), mst_coo.col.tolist()))


def get_conditional_mi_groups(
    X_train: np.ndarray,
    y_train: np.ndarray,
    n_groups: int = 5,
    group_size: int = 6,
    n_bins: int = 10,
    use_mst: bool = False,
) -> Tuple[List[Dict], np.ndarray]:
    """
    Partition features into groups that maximize within-group conditional MI
    using spectral clustering on the CMI affinity matrix.

    Returns (groups, cmi_matrix). When use_mst=True, each group dict gains an
    "entanglement_pairs" key holding the MST edge list in local qubit indices.
    """
    M = compute_conditional_mi_matrix(X_train, y_train, n_bins)
    D = X_train.shape[1]

    A = M.copy()
    std = float(M.std())
    if std > 0:
        A = np.exp(M / std)
    np.fill_diagonal(A, 0)

    sc = SpectralClustering(n_clusters=n_groups, affinity="precomputed", random_state=42)
    labels = sc.fit_predict(A)
    balanced_labels, kept_idx = balance_cluster_assignment(labels, A, n_groups, group_size)
    # Log any dropped features for transparency
    n_dropped = D - len(kept_idx)
    if n_dropped > 0:
        dropped = sorted(set(range(D)) - set(kept_idx.tolist()))
        print(f"  [grouping] Dropped {n_dropped} low-affinity features: {dropped}")

    groups = []
    for g in range(n_groups):
        local_pos = np.where(balanced_labels == g)[0]
        feat_idx = kept_idx[local_pos].tolist()
        groups.append(
            {
                "name": f"CMI-Group-{g + 1}",
                "features": feat_idx,
                "entanglement": "circular",
                "n_layers": 3,
            }
        )

    if use_mst:
        for group in groups:
            feat_idx = group["features"]
            submatrix = M[np.ix_(feat_idx, feat_idx)]
            group["entanglement_pairs"] = mst_from_cmi(submatrix)
            group["entanglement"] = "mst"

    return groups, M


def get_correlation_groups(
    X_train: np.ndarray,
    n_groups: int = 5,
    group_size: int = 6,
) -> List[Dict]:
    """
    Partition features using pairwise Pearson correlation as affinity (Baseline 2).
    No label information is used — isolates contribution of class-conditioned dependence.
    """
    C = np.abs(np.corrcoef(X_train.T))
    C = np.nan_to_num(C, nan=0.0)
    np.fill_diagonal(C, 0)

    sc = SpectralClustering(n_clusters=n_groups, affinity="precomputed", random_state=42)
    labels = sc.fit_predict(C)
    balanced_labels, kept_idx = balance_cluster_assignment(labels, C, n_groups, group_size)
    # Log any dropped features for transparency
    n_dropped = X_train.shape[1] - len(kept_idx)
    if n_dropped > 0:
        dropped = sorted(set(range(X_train.shape[1])) - set(kept_idx.tolist()))
        print(f"  [grouping] Dropped {n_dropped} low-affinity features: {dropped}")

    groups = []
    for g in range(n_groups):
        local_pos = np.where(balanced_labels == g)[0]
        feat_idx = kept_idx[local_pos].tolist()
        groups.append(
            {
                "name": f"Corr-Group-{g + 1}",
                "features": feat_idx,
                "entanglement": "circular",
                "n_layers": 3,
            }
        )

    return groups


def get_random_groups(
    n_features: int, group_size: int = 6, seed: int = 42
) -> List[Dict]:
    """Random feature assignment (Baseline 4). No data, no labels."""
    indices = np.arange(n_features)
    np.random.default_rng(seed).shuffle(indices)

    groups = []
    g_idx = 0
    for start in range(0, n_features, group_size):
        feat_idx = indices[start : start + group_size].tolist()
        if not feat_idx:
            break
        groups.append(
            {
                "name": f"Rand-Group-{g_idx + 1}",
                "features": feat_idx,
                "entanglement": "circular",
                "n_layers": 3,
            }
        )
        g_idx += 1

    return groups


def compute_within_group_cmi(
    group_feature_indices: List[int], cmi_matrix: np.ndarray
) -> float:
    """
    Mean pairwise CMI within a group (upper triangle, excluding diagonal).

    This is the x-axis variable in the CMI-KTA scatter plot and must be computed
    for all grouping strategies so every group appears in the correlation analysis.
    """
    idx = list(group_feature_indices)
    n = len(idx)
    if n < 2:
        return 0.0
    submatrix = cmi_matrix[np.ix_(idx, idx)]
    mask = np.triu(np.ones((n, n), dtype=bool), k=1)
    vals = submatrix[mask]
    return float(np.mean(vals)) if len(vals) > 0 else 0.0


def get_feature_groups(feature_names: List[str]) -> List[Dict]:
    """Hand-crafted semantic grouping (Baseline 1). Migrated verbatim from original code."""
    fm_idx = {name: i for i, name in enumerate(feature_names)}

    def _idx(kw: str) -> Optional[int]:
        for name, i in fm_idx.items():
            if kw.lower() in name.lower():
                return i
        return None

    def _get(kws: List[str]) -> List[int]:
        seen, out = set(), []
        for kw in kws:
            i = _idx(kw)
            if i is not None and i not in seen:
                out.append(i)
                seen.add(i)
        return out

    groups = []

    vol_a = _get(
        [
            "Average Packet Size",
            "Packet Length Mean",
            "Packet Length Std",
            "Packet Length Variance",
            "Total Length of Fwd Packets",
            "Total Length of Bwd Packets",
        ]
    )
    if len(vol_a) >= 5:
        groups.append(
            {
                "name": "Packet Volume A",
                "features": vol_a[:6],
                "entanglement": "circular",
                "n_layers": 3,
            }
        )

    vol_b = _get(
        [
            "Fwd Packet Length Mean",
            "Bwd Packet Length Mean",
            "Fwd Packet Length Std",
            "Bwd Packet Length Std",
            "Fwd Packet Length Max",
            "Bwd Packet Length Max",
        ]
    )
    if len(vol_b) >= 5:
        groups.append(
            {
                "name": "Packet Volume B",
                "features": vol_b[:6],
                "entanglement": "circular",
                "n_layers": 3,
            }
        )

    dir_a = _get(
        [
            "Total Length of Fwd Packets",
            "Total Length of Bwd Packets",
            "Flow Bytes/s",
            "Flow Packets/s",
            "Fwd Packet Length Mean",
            "Bwd Packet Length Mean",
        ]
    )
    if len(dir_a) < 5:
        dir_a = _get(
            [
                "Fwd Header Length",
                "Bwd Header Length",
                "Flow Packets/s",
                "Flow Bytes/s",
                "Total Length of Fwd Packets",
                "Total Length of Bwd Packets",
            ]
        )
    if len(dir_a) >= 5:
        groups.append(
            {
                "name": "Directionality A",
                "features": dir_a[:6],
                "entanglement": "linear",
                "n_layers": 3,
            }
        )

    flags = _get(
        [
            "SYN Flag Count",
            "ACK Flag Count",
            "FIN Flag Count",
            "RST Flag Count",
            "PSH Flag Count",
            "URG Flag Count",
        ]
    )
    if len(flags) >= 5:
        groups.append(
            {
                "name": "TCP Flags A",
                "features": flags[:6],
                "entanglement": "linear",
                "n_layers": 2,
            }
        )

    iat = _get(
        [
            "Flow IAT Mean",
            "Flow IAT Std",
            "Flow IAT Max",
            "Flow IAT Min",
            "Fwd IAT Total",
            "Bwd IAT Total",
        ]
    )
    if len(iat) >= 5:
        groups.append(
            {
                "name": "IAT Statistics",
                "features": iat[:6],
                "entanglement": "circular",
                "n_layers": 3,
            }
        )

    if len(groups) < 3:
        n = min(len(feature_names), 24)
        for i in range(0, n, 6):
            groups.append(
                {
                    "name": f"Micro-Group {i // 6 + 1}",
                    "features": list(range(i, min(i + 6, n))),
                    "entanglement": "linear",
                    "n_layers": 3,
                }
            )

    return groups


def get_mi_feature_groups(X_train: np.ndarray, y_train: np.ndarray) -> List[Dict]:
    """Build 5 feature groups of 6 ranked by marginal mutual information (Baseline 3)."""
    mi_indices, _ = select_features_mi(X_train, y_train, n_features=30)
    return [
        {
            "name": f"MI-Group-{i + 1}",
            "features": mi_indices[i * 6 : (i + 1) * 6].tolist(),
            "entanglement": "circular",
            "n_layers": 3,
        }
        for i in range(5)
    ]
