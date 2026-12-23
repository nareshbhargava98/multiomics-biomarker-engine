"""Differential expression and marker ranking.

Methods
-------
* Welch's unequal-variance t-test (Welch 1947) or the Mann-Whitney U /
  Wilcoxon rank-sum test (Mann & Whitney 1947), both via ``scipy.stats``.
* log2 fold change as the difference in mean log2(CPM + 1) between groups.
* Benjamini-Hochberg false discovery rate (Benjamini & Hochberg 1995),
  implemented here: q_(i) = min_{j >= i} p_(j) * m / j, capped at 1.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from scipy import stats


def bh_fdr(pvalues: Sequence[float] | np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values. NaNs are ignored and stay NaN."""
    p = np.asarray(pvalues, dtype=float)
    q = np.full_like(p, np.nan)
    ok = ~np.isnan(p)
    m = int(ok.sum())
    if m == 0:
        return q
    pv = p[ok]
    order = np.argsort(pv, kind="stable")
    ranked = pv[order] * m / np.arange(1, m + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    adj = np.empty(m)
    adj[order] = np.minimum(ranked, 1.0)
    q[ok] = adj
    return q


@dataclass
class DETable:
    """Per-feature differential-expression statistics for group1 vs group2."""

    features: list[str]
    mean1: np.ndarray
    mean2: np.ndarray
    log2fc: np.ndarray
    statistic: np.ndarray
    pvalue: np.ndarray
    qvalue: np.ndarray
    method: str
    n1: int
    n2: int

    def significant(self, alpha: float = 0.05, min_abs_lfc: float = 0.0) -> np.ndarray:
        return (self.qvalue < alpha) & (np.abs(self.log2fc) >= min_abs_lfc)

    def top(self, n: int = 10, direction: str = "up", alpha: float = 0.05, min_abs_lfc: float = 0.0) -> list[int]:
        """Indices of the top significant features ranked by log2FC then p-value."""
        sig = self.significant(alpha, min_abs_lfc)
        sign = self.log2fc > 0 if direction == "up" else self.log2fc < 0
        idx = np.flatnonzero(sig & sign)
        key = -np.abs(self.log2fc[idx])
        return idx[np.lexsort((self.pvalue[idx], key))][:n].tolist()


def differential_expression(log_expr: np.ndarray, group1: np.ndarray, group2: np.ndarray,
                            features: Sequence[str], method: str = "welch") -> DETable:
    """Compare columns ``group1`` vs ``group2`` (boolean masks) of a features x samples matrix."""
    x = np.asarray(log_expr, float)
    g1, g2 = np.asarray(group1, bool), np.asarray(group2, bool)
    if g1.sum() < 2 or g2.sum() < 2:
        raise ValueError("each group needs at least 2 samples")
    a, b = x[:, g1], x[:, g2]
    m1, m2 = a.mean(axis=1), b.mean(axis=1)
    if method == "welch":
        with np.errstate(divide="ignore", invalid="ignore"):
            res = stats.ttest_ind(a, b, axis=1, equal_var=False)
        stat, p = np.asarray(res.statistic, float), np.asarray(res.pvalue, float)
    elif method == "mannwhitney":
        res = stats.mannwhitneyu(a, b, axis=1, alternative="two-sided")
        stat, p = np.asarray(res.statistic, float), np.asarray(res.pvalue, float)
        const = (a.std(axis=1) == 0) & (b.std(axis=1) == 0) & (m1 == m2)
        p[const] = np.nan
    else:
        raise ValueError("method must be 'welch' or 'mannwhitney'")
    return DETable(list(features), m1, m2, m1 - m2, stat, p, bh_fdr(p), method, int(g1.sum()), int(g2.sum()))


@dataclass
class ClusterMarkers:
    cluster: int
    table: DETable
    markers: list[int]  # indices into table.features

    @property
    def marker_names(self) -> list[str]:
        return [self.table.features[i] for i in self.markers]


def rank_markers(log_expr: np.ndarray, labels: np.ndarray, features: Sequence[str], method: str = "welch",
                 alpha: float = 0.05, min_lfc: float = 1.0, n_top: int = 50) -> list[ClusterMarkers]:
    """One-vs-rest DE for every cluster; markers are up-regulated significant features."""
    out = []
    labels = np.asarray(labels)
    for c in np.unique(labels):
        t = differential_expression(log_expr, labels == c, labels != c, features, method)
        out.append(ClusterMarkers(int(c), t, t.top(n_top, "up", alpha, min_lfc)))
    return out
