"""Clustering, cluster-number selection and partition agreement.

Methods
-------
* k-means (Lloyd 1982) with k-means++ seeding (Arthur & Vassilvitskii 2007)
  and multiple seeded restarts, keeping the lowest within-cluster sum of
  squares.
* Silhouette coefficient (Rousseeuw 1987) implemented from pairwise
  distances, used to choose k.
* Graph-based fallback: asynchronous label propagation on the kNN graph
  (Raghavan, Albert & Kumara 2007) followed by an aggregation pass that
  merges communities joined by a large normalised cut (Shi & Malik 2000).
  The local-move + aggregation structure mirrors Louvain/Leiden (Blondel et
  al. 2008; Traag et al. 2019) but no modularity is optimised, so it needs no
  extra dependencies; it is offered as a lightweight Leiden-style fallback.
* Adjusted Rand index (Hubert & Arabie 1985) to compare partitions.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from math import comb

import numpy as np

from .reduction import pairwise_sq_distances


@dataclass
class KMeansResult:
    labels: np.ndarray
    centers: np.ndarray
    inertia: float
    n_iter: int

    def predict(self, x: np.ndarray) -> np.ndarray:
        return np.argmin(pairwise_sq_distances(np.asarray(x, float), self.centers), axis=1)


def kmeans_plus_plus(x: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    """k-means++ seeding: next centre sampled with probability proportional to D(x)^2."""
    n = len(x)
    centers = [x[rng.integers(n)]]
    d2 = pairwise_sq_distances(x, centers[0][None, :])[:, 0]
    for _ in range(1, k):
        total = d2.sum()
        idx = rng.integers(n) if total == 0 else rng.choice(n, p=d2 / total)
        centers.append(x[idx])
        d2 = np.minimum(d2, pairwise_sq_distances(x, x[idx][None, :])[:, 0])
    return np.array(centers)


def kmeans(x: np.ndarray, k: int, n_init: int = 10, max_iter: int = 300, tol: float = 1e-8, seed: int = 0) -> KMeansResult:
    """Lloyd's algorithm with k-means++ init; best of ``n_init`` restarts."""
    x = np.asarray(x, float)
    if not 1 <= k <= len(x):
        raise ValueError("k must be between 1 and n_samples")
    rng = np.random.default_rng(seed)
    best: KMeansResult | None = None
    for _ in range(n_init):
        centers = kmeans_plus_plus(x, k, rng)
        labels = np.zeros(len(x), dtype=int)
        it = 0
        for it in range(1, max_iter + 1):
            labels = np.argmin(pairwise_sq_distances(x, centers), axis=1)
            new = centers.copy()
            for j in range(k):
                members = x[labels == j]
                if len(members):
                    new[j] = members.mean(axis=0)
                else:  # re-seed an empty cluster at the worst-fitted point
                    far = np.argmax(pairwise_sq_distances(x, centers).min(axis=1))
                    new[j] = x[far]
            shift = np.max(np.abs(new - centers))
            centers = new
            if shift <= tol:
                break
        labels = np.argmin(pairwise_sq_distances(x, centers), axis=1)
        inertia = float(pairwise_sq_distances(x, centers)[np.arange(len(x)), labels].sum())
        if best is None or inertia < best.inertia - 1e-12:
            best = KMeansResult(labels, centers, inertia, it)
    assert best is not None
    return _canonical(best)


def _canonical(res: KMeansResult) -> KMeansResult:
    """Relabel clusters by decreasing size (ties: first appearance) for stable output."""
    labels, centers = res.labels, res.centers
    sizes = np.bincount(labels, minlength=len(centers))
    first = np.array([np.argmax(labels == j) if sizes[j] else len(labels) for j in range(len(centers))])
    order = np.lexsort((first, -sizes))
    remap = np.empty_like(order)
    remap[order] = np.arange(len(order))
    return KMeansResult(remap[labels], centers[order], res.inertia, res.n_iter)


def silhouette_samples(x: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """s(i) = (b - a) / max(a, b); singletons get 0 (Rousseeuw 1987)."""
    x = np.asarray(x, float)
    labels = np.asarray(labels)
    d = np.sqrt(pairwise_sq_distances(x))
    uniq = np.unique(labels)
    if len(uniq) < 2:
        raise ValueError("silhouette needs at least 2 clusters")
    s = np.zeros(len(x))
    for i in range(len(x)):
        own = labels == labels[i]
        n_own = own.sum()
        if n_own <= 1:
            continue
        a = d[i, own].sum() / (n_own - 1)
        b = min(d[i, labels == c].mean() for c in uniq if c != labels[i])
        s[i] = (b - a) / max(a, b) if max(a, b) > 0 else 0.0
    return s


def silhouette_score(x: np.ndarray, labels: np.ndarray) -> float:
    return float(silhouette_samples(x, labels).mean())


@dataclass
class KSelection:
    best_k: int
    scores: dict[int, float]
    result: KMeansResult
    all_results: dict[int, KMeansResult] = field(default_factory=dict)
    excluded: list[int] = field(default_factory=list)  # k rejected for tiny clusters


def choose_k(x: np.ndarray, k_range: range = range(2, 7), n_init: int = 10, seed: int = 0,
             min_cluster_size: int | None = None) -> KSelection:
    """Pick k maximising mean silhouette.

    Partitions whose smallest cluster has fewer than ``min_cluster_size``
    members (default ``max(3, 2% of n)``) are scored but not eligible: a
    single outlying sample split off as its own cluster can otherwise inflate
    the mean silhouette of the remaining clusters.
    """
    if min_cluster_size is None:
        min_cluster_size = max(3, int(np.ceil(0.02 * len(x))))
    scores: dict[int, float] = {}
    results: dict[int, KMeansResult] = {}
    for k in k_range:
        if k >= len(x):
            break
        r = kmeans(x, k, n_init=n_init, seed=seed)
        results[k] = r
        scores[k] = silhouette_score(x, r.labels)
    eligible = [k for k in scores if np.bincount(results[k].labels).min() >= min_cluster_size] or list(scores)
    best = max(eligible, key=lambda k: (scores[k], -k))
    return KSelection(best, scores, results[best], results, sorted(set(scores) - set(eligible)))


def label_propagation(adjacency: np.ndarray, max_iter: int = 100, seed: int = 0, min_size: int = 3,
                      merge_threshold: float = 0.05) -> np.ndarray:
    """Asynchronous weighted label propagation followed by an aggregation pass.

    Like Leiden/Louvain this alternates *local moves* with *aggregation*, but
    no modularity is optimised: (1) nodes repeatedly adopt the label with the
    largest summed edge weight among their neighbours; (2) communities are
    greedily merged while some pair has normalised cut
    ``cut(a, b) / min(vol(a), vol(b))`` >= ``merge_threshold`` (label
    propagation tends to fragment densely meshed groups into adjacent pieces
    that share a long boundary); (3) communities smaller than ``min_size`` are
    absorbed by their most strongly connected neighbour.
    """
    w = np.asarray(adjacency, float)
    n = len(w)
    rng = np.random.default_rng(seed)
    labels = np.arange(n)
    for _ in range(max_iter):
        changed = 0
        for i in rng.permutation(n):
            nbrs = np.flatnonzero(w[i])
            if len(nbrs) == 0:
                continue
            totals: dict[int, float] = {}
            for j in nbrs:
                totals[labels[j]] = totals.get(labels[j], 0.0) + w[i, j]
            top = max(totals.values())
            cands = [lab for lab, v in totals.items() if np.isclose(v, top)]
            new = labels[i] if labels[i] in cands else cands[rng.integers(len(cands))]
            if new != labels[i]:
                labels[i] = new
                changed += 1
        if changed == 0:
            break
    # aggregation: merge communities joined by a large normalised cut
    while merge_threshold > 0:
        uniq, inv = np.unique(labels, return_inverse=True)
        if len(uniq) == 1:
            break
        h = np.zeros((n, len(uniq)))
        h[np.arange(n), inv] = 1.0
        m = h.T @ w @ h
        vol = m.sum(axis=1)
        vol[vol == 0] = np.inf
        score = m / np.minimum(vol[:, None], vol[None, :])
        np.fill_diagonal(score, -np.inf)
        a, b = np.unravel_index(np.argmax(score), score.shape)
        if score[a, b] < merge_threshold:
            break
        labels[labels == uniq[b]] = uniq[a]
    # merge tiny communities
    for _ in range(n):
        uniq, counts = np.unique(labels, return_counts=True)
        small = uniq[counts < min_size]
        if len(small) == 0 or len(uniq) == 1:
            break
        c = small[0]
        members = labels == c
        link = {lab: w[np.ix_(members, labels == lab)].sum() for lab in uniq if lab != c}
        labels[members] = max(link, key=link.get)
    _, relabeled = np.unique(labels, return_inverse=True)
    sizes = np.bincount(relabeled)
    order = np.argsort(-sizes, kind="stable")
    remap = np.empty_like(order)
    remap[order] = np.arange(len(order))
    return remap[relabeled]


def adjusted_rand_index(a: np.ndarray, b: np.ndarray) -> float:
    """Hubert-Arabie adjusted Rand index between two partitions."""
    a, b = np.asarray(a), np.asarray(b)
    _, ai = np.unique(a, return_inverse=True)
    _, bi = np.unique(b, return_inverse=True)
    table = np.zeros((ai.max() + 1, bi.max() + 1), dtype=np.int64)
    np.add.at(table, (ai, bi), 1)
    sum_comb = sum(comb(int(v), 2) for v in table.ravel())
    sum_a = sum(comb(int(v), 2) for v in table.sum(axis=1))
    sum_b = sum(comb(int(v), 2) for v in table.sum(axis=0))
    total = comb(len(a), 2)
    expected = sum_a * sum_b / total if total else 0.0
    max_index = 0.5 * (sum_a + sum_b)
    if max_index == expected:
        return 1.0
    return float((sum_comb - expected) / (max_index - expected))
