"""Nearest-neighbour search on normalised embeddings.

FAISS ``IndexFlatIP`` is used for larger sets; small sets use a direct NumPy
matrix product, which is faster than building an index. Either way the result
is a list of candidate neighbour edges – clustering happens elsewhere.
"""
from __future__ import annotations

import numpy as np


def _faiss_available() -> bool:
    try:
        import faiss  # noqa: F401
        return True
    except Exception:
        return False


def cosine_matrix(embeddings: np.ndarray) -> np.ndarray:
    """Full cosine similarity matrix (embeddings must be normalised)."""
    sims = embeddings @ embeddings.T
    np.clip(sims, -1.0, 1.0, out=sims)
    return sims


def knn(embeddings: np.ndarray, k: int = 10, numpy_cutoff: int = 300
        ) -> tuple[np.ndarray, np.ndarray, str]:
    """Return (similarities, indices, backend) for the top-k neighbours of each row.

    The row itself is excluded. ``indices`` uses -1 for missing neighbours.
    """
    n = embeddings.shape[0]
    if n <= 1:
        return np.zeros((n, 0), np.float32), np.zeros((n, 0), np.int64), "none"
    k_eff = min(k, n - 1)
    x = np.ascontiguousarray(embeddings, dtype=np.float32)
    if n > numpy_cutoff and _faiss_available():
        import faiss

        index = faiss.IndexFlatIP(x.shape[1])
        index.add(x)
        sims, idx = index.search(x, k_eff + 1)
        backend = "faiss"
    else:
        full = cosine_matrix(x)
        idx = np.argsort(-full, axis=1)[:, : k_eff + 1]
        sims = np.take_along_axis(full, idx, axis=1)
        backend = "numpy"
    out_s = np.zeros((n, k_eff), np.float32)
    out_i = np.full((n, k_eff), -1, np.int64)
    for row in range(n):
        keep = [(s, j) for s, j in zip(sims[row], idx[row]) if j != row and j >= 0][:k_eff]
        for col, (s, j) in enumerate(keep):
            out_s[row, col], out_i[row, col] = s, j
    return out_s, out_i, backend


def neighbour_edges(embeddings: np.ndarray, k: int, threshold: float,
                    numpy_cutoff: int = 300, mutual: bool = True
                    ) -> tuple[list[tuple[int, int, float]], str]:
    """Edges (i, j, sim) with i < j whose similarity passes ``threshold``.

    With ``mutual=True`` an edge requires each file to be in the other's top-k,
    which already suppresses many accidental "hub" connections.
    """
    sims, idx, backend = knn(embeddings, k, numpy_cutoff)
    neighbours = [set(int(j) for j in row if j >= 0) for row in idx]
    edges: dict[tuple[int, int], float] = {}
    for i in range(idx.shape[0]):
        for s, j in zip(sims[i], idx[i]):
            j = int(j)
            if j < 0 or s < threshold:
                continue
            if mutual and i not in neighbours[j]:
                continue
            a, b = (i, j) if i < j else (j, i)
            edges[(a, b)] = float(s)
    return [(a, b, s) for (a, b), s in edges.items()], backend
