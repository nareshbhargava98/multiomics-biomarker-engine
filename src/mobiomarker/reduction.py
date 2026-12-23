"""Dimensionality reduction, multi-omics integration and graph embedding.

Methods
-------
* PCA via the thin singular value decomposition of the column-centred data
  matrix (Jolliffe, *Principal Component Analysis*, 2002). Explained variance
  ratios are s_i^2 / sum(s^2).
* Multi-block integration in the spirit of Multiple Factor Analysis
  (Escofier & Pages 1994): each standardised omics block is divided by its
  first singular value so no single layer dominates, blocks are concatenated
  and a global PCA is computed.
* k-nearest-neighbour graph with Gaussian edge weights (adaptive bandwidth =
  distance to the k-th neighbour), symmetrised.
* 2-D visualisation coordinates by Laplacian eigenmaps (Belkin & Niyogi 2003):
  the eigenvectors of the symmetric normalised graph Laplacian with the
  smallest non-trivial eigenvalues.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np


@dataclass
class PCAResult:
    """PCA of an (n_samples, n_features) matrix."""

    scores: np.ndarray  # (n_samples, k)
    components: np.ndarray  # (k, n_features) - orthonormal rows
    singular_values: np.ndarray
    explained_variance: np.ndarray
    explained_variance_ratio: np.ndarray
    mean: np.ndarray

    def transform(self, x: np.ndarray) -> np.ndarray:
        return (np.asarray(x, float) - self.mean) @ self.components.T

    def inverse_transform(self, scores: np.ndarray) -> np.ndarray:
        return scores @ self.components + self.mean


def pca(x: np.ndarray, n_components: int | None = None) -> PCAResult:
    """PCA by SVD. ``x`` is samples x features. Signs are fixed so the largest
    absolute loading of each component is positive (deterministic output)."""
    x = np.asarray(x, dtype=float)
    n, p = x.shape
    mean = x.mean(axis=0)
    xc = x - mean
    u, s, vt = np.linalg.svd(xc, full_matrices=False)
    signs = np.sign(vt[np.arange(len(s)), np.argmax(np.abs(vt), axis=1)])
    signs[signs == 0] = 1.0
    u, vt = u * signs, vt * signs[:, None]
    total_var = (s**2).sum() / max(n - 1, 1)
    k = min(n_components or len(s), len(s))
    ev = s[:k] ** 2 / max(n - 1, 1)
    ratio = ev / total_var if total_var > 0 else np.zeros(k)
    return PCAResult(u[:, :k] * s[:k], vt[:k], s[:k], ev, ratio, mean)


def mfa_integrate(blocks: Sequence[np.ndarray], n_components: int = 10) -> tuple[PCAResult, list[float]]:
    """Weight each (samples x features) standardised block by 1 / first singular value, then PCA.

    Returns the global PCA and the per-block weights.
    """
    weighted, weights = [], []
    for b in blocks:
        bc = np.asarray(b, float) - np.mean(b, axis=0)
        s1 = np.linalg.svd(bc, compute_uv=False)[0]
        w = 1.0 / s1 if s1 > 0 else 1.0
        weights.append(float(w))
        weighted.append(bc * w)
    return pca(np.hstack(weighted), n_components), weights


def pairwise_sq_distances(x: np.ndarray, y: np.ndarray | None = None) -> np.ndarray:
    y = x if y is None else y
    d = (x**2).sum(1)[:, None] + (y**2).sum(1)[None, :] - 2 * x @ y.T
    return np.maximum(d, 0.0)


def knn_graph(x: np.ndarray, k: int = 15) -> np.ndarray:
    """Symmetric weighted kNN adjacency (dense; fine for a few thousand samples)."""
    n = len(x)
    k = min(k, n - 1)
    d2 = pairwise_sq_distances(x)
    np.fill_diagonal(d2, np.inf)
    nn = np.argsort(d2, axis=1, kind="stable")[:, :k]
    sigma2 = d2[np.arange(n), nn[:, -1]]
    sigma2[sigma2 == 0] = 1e-12
    w = np.zeros((n, n))
    rows = np.repeat(np.arange(n), k)
    cols = nn.ravel()
    w[rows, cols] = np.exp(-d2[rows, cols] / sigma2[rows])
    return np.maximum(w, w.T)


def spectral_embedding(adjacency: np.ndarray, n_components: int = 2) -> np.ndarray:
    """Laplacian eigenmaps on the symmetric normalised Laplacian."""
    deg = adjacency.sum(axis=1)
    deg[deg == 0] = 1e-12
    dinv = 1.0 / np.sqrt(deg)
    lap = np.eye(len(adjacency)) - dinv[:, None] * adjacency * dinv[None, :]
    vals, vecs = np.linalg.eigh(lap)
    emb = vecs[:, 1:n_components + 1] * dinv[:, None]
    emb /= np.linalg.norm(emb, axis=0, keepdims=True)
    signs = np.sign(emb[np.argmax(np.abs(emb), axis=0), np.arange(emb.shape[1])])
    return emb * signs
