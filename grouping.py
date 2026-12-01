"""Feature-grouping strategies and the conditional-mutual-information (CMI) matrix.

Every strategy returns a list of group dicts::

    {"name": str, "features": [column indices], "entanglement": str, "n_layers": int}

Each group is later encoded by its own small circuit (one qubit per feature).

Strategies
----------
* ``get_conditional_mi_groups`` — the paper's informed strategy: spectral
  clustering on exp(CMI / std(CMI)), rebalanced to equal group sizes.
* ``get_correlation_groups``     — same, but with |Pearson r| (no labels).
* ``get_random_groups``          — random assignment (baseline).
* ``get_mi_feature_groups``      — top marginal-MI features in blocks of six.
* ``get_feature_groups``         — hand-written groups for CIC-IDS-2017 names.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import scipy.stats
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import minimum_spanning_tree
from sklearn.cluster import SpectralClustering

from utils import discretize_features, select_features_mi


def _group(name: str, features: List[int], entanglement: str = "circular",
           n_layers: int = 3) -> Dict:
    return {
        "name": name,
        "features": features,
        "entanglement": entanglement,
        "n_layers": n_layers,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Conditional mutual information
# ─────────────────────────────────────────────────────────────────────────────

def compute_conditional_mi_matrix(
    X: np.ndarray, y: np.ndarray, n_bins: int = 10
) -> np.ndarray:
    """
    Compute the D×D matrix M with M[i, j] = I(f_i; f_j | y)  (paper Eq. 1).

    Features are quantile-binned into ``n_bins`` bins. For each class c, the
    mutual information I(f_i; f_j | y=c) is estimated from a smoothed 2-D
    histogram, and the class-probability-weighted sum is taken. The diagonal
    is 0 (self-CMI is not meaningful for grouping).
    """
    X_disc = discretize_features(X, n_bins).astype(int)
    D = X.shape[1]
    M = np.zeros((D, D), dtype=np.float64)

    classes = np.unique(y)
    class_probs = np.array([np.mean(y == c) for c in classes])
    eps = 1e-10  # histogram smoothing so log(0) never occurs
    bin_range = [[-0.5, n_bins - 0.5], [-0.5, n_bins - 0.5]]

    for i in range(D):
        for j in range(i + 1, D):
            cmi_ij = 0.0
            for c, p_c in zip(classes, class_probs):
                mask = y == c
                if int(mask.sum()) < 2:
                    continue

                joint_hist, _, _ = np.histogram2d(
                    X_disc[mask, i], X_disc[mask, j], bins=n_bins, range=bin_range,
                )
                joint_prob = (joint_hist + eps) / (joint_hist.sum() + eps * joint_hist.size)

                # I(X; Y) = H(X) + H(Y) - H(X, Y)
                h_i = scipy.stats.entropy(joint_prob.sum(axis=1))
                h_j = scipy.stats.entropy(joint_prob.sum(axis=0))
                h_ij = scipy.stats.entropy(joint_prob.ravel())
                cmi_ij += p_c * max(0.0, h_i + h_j - h_ij)

            M[i, j] = cmi_ij
            M[j, i] = cmi_ij

    return M


def compute_within_group_cmi(
    group_feature_indices: List[int], cmi_matrix: np.ndarray
) -> float:
    """
    Mean pairwise CMI within a group (upper triangle, excluding diagonal).

    Computed for every grouping strategy so every group can appear in the
    CMI-vs-KTA analysis.
    """
    idx = list(group_feature_indices)
    n = len(idx)
    if n < 2:
        return 0.0
    submatrix = cmi_matrix[np.ix_(idx, idx)]
    vals = submatrix[np.triu(np.ones((n, n), dtype=bool), k=1)]
    return float(np.mean(vals)) if len(vals) > 0 else 0.0


# ─────────────────────────────────────────────────────────────────────────────
# Spectral clustering + rebalancing
# ─────────────────────────────────────────────────────────────────────────────

def balance_cluster_assignment(
    labels: np.ndarray,
    affinity_matrix: np.ndarray,
    n_groups: int,
    group_size: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Post-process spectral clustering labels so every cluster has exactly
    ``group_size`` members.

    1. If there are more than n_groups * group_size features, drop the
       surplus ones with the lowest maximum affinity to any other feature.
    2. Repeatedly take the largest cluster's weakest member (lowest mean
       affinity to its own cluster) and move it to the under-full cluster it
       has the highest mean affinity to.

    Returns (balanced_labels, kept_indices): kept_indices are positions in
    the original ``labels`` array that were retained, and balanced_labels[i]
    is the group id of kept_indices[i].
    """
    n_keep = n_groups * group_size
    kept_idx = np.arange(len(labels))

    if len(labels) > n_keep:
        max_aff = affinity_matrix.max(axis=1)
        kept_pos = np.sort(np.argsort(max_aff)[::-1][:n_keep])
        kept_idx = kept_idx[kept_pos]
        labels = labels[kept_pos]
        affinity_matrix = affinity_matrix[np.ix_(kept_pos, kept_pos)]

    labels = labels.copy().tolist()

    def members(g: int) -> List[int]:
        return [i for i, lab in enumerate(labels) if lab == g]

    for _ in range(len(labels) * n_groups):  # safety bound on iterations
        counts = [labels.count(g) for g in range(n_groups)]
        largest = int(np.argmax(counts))
        smallest = int(np.argmin(counts))
        if counts[largest] <= group_size and counts[smallest] >= group_size:
            break

        largest_members = members(largest)
        within_aff = [float(affinity_matrix[i, largest_members].mean()) for i in largest_members]
        weakest = largest_members[int(np.argmin(within_aff))]

        candidates = [g for g in range(n_groups) if counts[g] < group_size]
        if not candidates:
            break
        candidate_members = {g: members(g) for g in candidates}

        def affinity_to(g: int) -> float:
            m = candidate_members[g]
            return float(affinity_matrix[weakest, m].mean()) if m else 0.0

        labels[weakest] = max(candidates, key=affinity_to)

    return np.array(labels), kept_idx


def _cluster_into_groups(
    affinity: np.ndarray,
    n_features: int,
    n_groups: int,
    group_size: int,
    name_prefix: str,
) -> List[Dict]:
    """Spectral-cluster an affinity matrix into equal-size feature groups."""
    sc = SpectralClustering(n_clusters=n_groups, affinity="precomputed", random_state=42)
    labels = sc.fit_predict(affinity)
    balanced_labels, kept_idx = balance_cluster_assignment(labels, affinity, n_groups, group_size)

    n_dropped = n_features - len(kept_idx)
    if n_dropped > 0:
        dropped = sorted(set(range(n_features)) - set(kept_idx.tolist()))
        print(f"  [grouping] Dropped {n_dropped} low-affinity features: {dropped}")

    return [
        _group(f"{name_prefix}-{g + 1}", kept_idx[np.where(balanced_labels == g)[0]].tolist())
        for g in range(n_groups)
    ]


def mst_from_cmi(cmi_submatrix: np.ndarray) -> List[Tuple[int, int]]:
    """
    Maximum spanning tree of one group's CMI graph, as local qubit-index pairs.
    (Computed as scipy's minimum spanning tree of the negated matrix.)
    """
    neg = -cmi_submatrix.copy()
    np.fill_diagonal(neg, 0.0)
    mst = minimum_spanning_tree(csr_matrix(neg)).tocoo()
    return list(zip(mst.row.tolist(), mst.col.tolist()))


# ─────────────────────────────────────────────────────────────────────────────
# Grouping strategies
# ─────────────────────────────────────────────────────────────────────────────

def get_conditional_mi_groups(
    X_train: np.ndarray,
    y_train: np.ndarray,
    n_groups: int = 5,
    group_size: int = 6,
    n_bins: int = 10,
    use_mst: bool = False,
) -> Tuple[List[Dict], np.ndarray]:
    """
    Partition features into groups with high within-group conditional MI.

    Affinity A = exp(M / std(M)) (paper Eq. 2), then spectral clustering and
    rebalancing. Returns (groups, cmi_matrix). With ``use_mst=True`` each group
    also gets an "entanglement_pairs" MST edge list (local qubit indices).
    """
    M = compute_conditional_mi_matrix(X_train, y_train, n_bins)

    A = M.copy()
    std = float(M.std())
    if std > 0:
        A = np.exp(M / std)
    np.fill_diagonal(A, 0)

    groups = _cluster_into_groups(A, X_train.shape[1], n_groups, group_size, "CMI-Group")

    if use_mst:
        for group in groups:
            feat_idx = group["features"]
            group["entanglement_pairs"] = mst_from_cmi(M[np.ix_(feat_idx, feat_idx)])
            group["entanglement"] = "mst"

    return groups, M


def get_correlation_groups(
    X_train: np.ndarray,
    n_groups: int = 5,
    group_size: int = 6,
) -> List[Dict]:
    """
    Partition features using |Pearson correlation| as affinity.
    No label information is used — isolates the contribution of class-conditioned dependence.
    """
    C = np.nan_to_num(np.abs(np.corrcoef(X_train.T)), nan=0.0)
    np.fill_diagonal(C, 0)
    return _cluster_into_groups(C, X_train.shape[1], n_groups, group_size, "Corr-Group")


def get_random_groups(
    n_features: int, group_size: int = 6, seed: int = 42
) -> List[Dict]:
    """Random feature assignment (baseline). No data, no labels."""
    indices = np.arange(n_features)
    np.random.default_rng(seed).shuffle(indices)
    return [
        _group(f"Rand-Group-{g + 1}", indices[start:start + group_size].tolist())
        for g, start in enumerate(range(0, n_features, group_size))
    ]


def get_mi_feature_groups(X_train: np.ndarray, y_train: np.ndarray) -> List[Dict]:
    """Five groups of six features, ranked by marginal mutual information with the label."""
    mi_indices, _ = select_features_mi(X_train, y_train, n_features=30)
    return [
        _group(f"MI-Group-{i + 1}", mi_indices[i * 6:(i + 1) * 6].tolist())
        for i in range(5)
    ]


def get_feature_groups(feature_names: List[str]) -> List[Dict]:
    """Hand-crafted semantic grouping for CIC-IDS-2017 feature names (baseline).

    Each candidate group is kept only if at least 5 of its keywords match a
    feature name. If fewer than 3 groups survive, falls back to consecutive
    blocks of 6 features ("micro-groups").
    """
    name_to_idx = {name: i for i, name in enumerate(feature_names)}

    def first_match(keyword: str) -> Optional[int]:
        for name, i in name_to_idx.items():
            if keyword.lower() in name.lower():
                return i
        return None

    def match_all(keywords: List[str]) -> List[int]:
        seen, out = set(), []
        for kw in keywords:
            i = first_match(kw)
            if i is not None and i not in seen:
                out.append(i)
                seen.add(i)
        return out

    groups = []

    def add_if_enough(name, features, entanglement, n_layers):
        if len(features) >= 5:
            groups.append(_group(name, features[:6], entanglement, n_layers))

    add_if_enough("Packet Volume A", match_all([
        "Average Packet Size", "Packet Length Mean", "Packet Length Std",
        "Packet Length Variance", "Total Length of Fwd Packets", "Total Length of Bwd Packets",
    ]), "circular", 3)

    add_if_enough("Packet Volume B", match_all([
        "Fwd Packet Length Mean", "Bwd Packet Length Mean", "Fwd Packet Length Std",
        "Bwd Packet Length Std", "Fwd Packet Length Max", "Bwd Packet Length Max",
    ]), "circular", 3)

    directionality = match_all([
        "Total Length of Fwd Packets", "Total Length of Bwd Packets", "Flow Bytes/s",
        "Flow Packets/s", "Fwd Packet Length Mean", "Bwd Packet Length Mean",
    ])
    if len(directionality) < 5:
        directionality = match_all([
            "Fwd Header Length", "Bwd Header Length", "Flow Packets/s",
            "Flow Bytes/s", "Total Length of Fwd Packets", "Total Length of Bwd Packets",
        ])
    add_if_enough("Directionality A", directionality, "linear", 3)

    add_if_enough("TCP Flags A", match_all([
        "SYN Flag Count", "ACK Flag Count", "FIN Flag Count",
        "RST Flag Count", "PSH Flag Count", "URG Flag Count",
    ]), "linear", 2)

    add_if_enough("IAT Statistics", match_all([
        "Flow IAT Mean", "Flow IAT Std", "Flow IAT Max",
        "Flow IAT Min", "Fwd IAT Total", "Bwd IAT Total",
    ]), "circular", 3)

    if len(groups) < 3:
        n = min(len(feature_names), 24)
        for i in range(0, n, 6):
            groups.append(_group(
                f"Micro-Group {i // 6 + 1}", list(range(i, min(i + 6, n))), "linear", 3
            ))

    return groups
