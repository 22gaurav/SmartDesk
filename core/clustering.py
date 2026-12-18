"""Similarity-graph clustering with anti-chaining refinement.

Steps:
1. Candidate edges from (mutual) top-k neighbours above the threshold.
2. Connected components of that graph become candidate groups.
3. Each component is re-split with average-linkage agglomerative clustering,
   which prevents A~B~C chains from joining unrelated A and C.
4. Members far from their group's centroid are dropped; groups with weak
   average pairwise similarity or too few members are rejected.
Files that end up in no group stay where they are ("ungrouped").
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from core.similarity import cosine_matrix, neighbour_edges


@dataclass
class Cluster:
    members: list[int]
    confidence: float                 # mean pairwise cosine similarity, 0..1
    centroid: np.ndarray = field(repr=False, default=None)


@dataclass
class ClusterResult:
    clusters: list[Cluster]
    ungrouped: list[int]
    backend: str


def _components(n: int, edges: list[tuple[int, int, float]]) -> list[list[int]]:
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b, _ in edges:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb
    groups: dict[int, list[int]] = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    return list(groups.values())


def _split_component(members: list[int], sims: np.ndarray, threshold: float) -> list[list[int]]:
    """Average-linkage split so every sub-group is cohesive as a whole."""
    if len(members) <= 2:
        return [members]
    from sklearn.cluster import AgglomerativeClustering

    sub = sims[np.ix_(members, members)]
    dist = np.clip(1.0 - sub, 0.0, 2.0)
    np.fill_diagonal(dist, 0.0)
    model = AgglomerativeClustering(n_clusters=None, metric="precomputed", linkage="average",
                                    distance_threshold=1.0 - threshold)
    labels = model.fit_predict(dist)
    out: dict[int, list[int]] = {}
    for member, label in zip(members, labels):
        out.setdefault(int(label), []).append(member)
    return list(out.values())


def _mean_pairwise_fast(emb: np.ndarray, members: list[int]) -> float:
    """Exact mean pairwise cosine for normalised vectors: (|sum|^2 - n) / (n(n-1))."""
    n = len(members)
    if n < 2:
        return 0.0
    total = emb[members].sum(axis=0)
    return float((total @ total - n) / (n * (n - 1)))


def _merge_similar(clusters: list[list[int]], emb: np.ndarray, merge_at: float,
                   cohesion: float) -> list[list[int]]:
    """Join groups whose centroids are very close (top-k limits can split a big topic).

    Greedy: repeatedly merge the closest pair of centroids whose union still passes the
    cohesion bar. Centroid sums are updated incrementally (one row per merge), so this
    is O(G·d) per merge instead of recomputing every centroid each time.
    """
    groups = [list(c) for c in clusters]
    g = len(groups)
    if g < 2:
        return groups
    sums = np.stack([emb[c].sum(axis=0) for c in groups]).astype(np.float64)
    sizes = np.array([len(c) for c in groups], dtype=np.float64)

    def unit(v: np.ndarray) -> np.ndarray:
        n = np.linalg.norm(v, axis=-1, keepdims=True)
        return v / (n + 1e-9)

    cents = unit(sums)
    sims = cents @ cents.T
    np.fill_diagonal(sims, -np.inf)
    alive = np.ones(g, dtype=bool)
    while True:
        flat = int(np.argmax(sims))
        i, j = divmod(flat, g)
        if sims[i, j] < merge_at:
            break
        total = sums[i] + sums[j]
        n = sizes[i] + sizes[j]
        if (total @ total - n) / (n * (n - 1)) >= cohesion:   # mean pairwise cosine
            groups[i] += groups[j]
            groups[j] = []
            sums[i], sizes[i] = total, n
            alive[j] = False
            sims[j, :] = sims[:, j] = -np.inf
            cents[i] = unit(total)
            row = cents @ cents[i]
            row[~alive] = -np.inf
            row[i] = -np.inf
            sims[i, :] = row
            sims[:, i] = row
        else:
            sims[i, j] = sims[j, i] = -np.inf            # this pair never merges
    return [c for c in groups if c]


def _attach_leftovers(groups: list[list[int]], emb: np.ndarray, n: int, min_group: int,
                      member_min: float) -> list[list[int]]:
    """Add a leftover file to a group only if it meets the same membership bar
    as existing members (similarity to the group centre); otherwise it stays."""
    real = [g for g in groups if len(g) >= min_group]
    if not real:
        return groups
    used = {i for g in real for i in g}
    leftovers = [i for i in range(n) if i not in used]
    if not leftovers:
        return groups
    cents = np.stack([emb[g].mean(axis=0) for g in real])
    cents /= np.linalg.norm(cents, axis=1, keepdims=True) + 1e-9
    scores = emb[leftovers] @ cents.T
    for row, i in enumerate(leftovers):
        best = int(np.argmax(scores[row]))
        if scores[row, best] >= member_min:
            real[best].append(i)
    return real + [g for g in groups if len(g) < min_group]


def _mean_pairwise(members: list[int], sims: np.ndarray) -> float:
    if len(members) < 2:
        return 0.0
    sub = sims[np.ix_(members, members)]
    n = len(members)
    return float((sub.sum() - np.trace(sub)) / (n * (n - 1)))


def _prune(members: list[int], emb: np.ndarray, member_min: float) -> list[int]:
    """Iteratively drop the member least similar to the centroid until all pass."""
    members = list(members)
    while len(members) > 1:
        centroid = emb[members].mean(axis=0)
        centroid /= np.linalg.norm(centroid) or 1.0
        scores = emb[members] @ centroid
        worst = int(np.argmin(scores))
        if scores[worst] >= member_min:
            break
        members.pop(worst)
    return members


def cluster_embeddings(emb: np.ndarray, k: int = 10, threshold: float = 0.65,
                       cohesion: float = 0.6, min_group: int = 2,
                       numpy_cutoff: int = 300) -> ClusterResult:
    """Cluster normalised embeddings; never forces a file into a group."""
    n = emb.shape[0]
    if n < min_group:
        return ClusterResult([], list(range(n)), "none")
    edges, backend = neighbour_edges(emb, k, threshold, numpy_cutoff, mutual=True)
    candidates: list[list[int]] = []
    for comp in _components(n, edges):
        if len(comp) < min_group:
            continue
        # Pairwise matrix for this component only (components are small).
        sims_c = cosine_matrix(emb[comp])
        for sub in _split_component(list(range(len(comp))), sims_c, threshold):
            # A member must sit reasonably close to the group's centre.
            kept = _prune([comp[i] for i in sub], emb, member_min=cohesion + 0.05)
            if len(kept) >= 1:
                candidates.append(kept)
    merge_at = min(0.97, threshold + 0.15)
    candidates = _merge_similar(candidates, emb, merge_at, cohesion)
    candidates = _attach_leftovers(candidates, emb, n, min_group, member_min=cohesion + 0.05)
    clusters: list[Cluster] = []
    grouped: set[int] = set()
    for kept in candidates:
        if len(kept) < min_group:
            continue
        conf = _mean_pairwise_fast(emb, kept)
        if conf < cohesion:
            continue
        centroid = emb[kept].mean(axis=0)
        centroid /= np.linalg.norm(centroid) or 1.0
        clusters.append(Cluster(sorted(kept), conf, centroid))
        grouped.update(kept)
    clusters.sort(key=lambda c: (-len(c.members), -c.confidence))
    ungrouped = [i for i in range(n) if i not in grouped]
    return ClusterResult(clusters, ungrouped, backend)


def match_existing_folders(clusters: list[Cluster], folder_emb: np.ndarray,
                           threshold: float) -> list[int | None]:
    """For each cluster, index of the most similar existing folder (or None).

    The result is only a *suggestion*: the UI requires explicit approval
    before any file is moved into an existing folder.
    """
    if folder_emb is None or len(folder_emb) == 0:
        return [None] * len(clusters)
    out: list[int | None] = []
    for c in clusters:
        scores = folder_emb @ c.centroid
        best = int(np.argmax(scores))
        out.append(best if scores[best] >= threshold else None)
    return out
