"""Patient stratification into molecular subtypes and outcome comparison.

Methods
-------
* Subtype assignment of new subjects with a nearest-centroid classifier in
  the training PCA space (Tibshirani et al. 2002 describe the shrunken
  variant; we use the plain centroid rule).
* Continuous outcomes across >= 2 subtypes: Kruskal-Wallis H test
  (Kruskal & Wallis 1952) with pairwise Mann-Whitney tests and BH adjustment.
* Binary outcomes: Pearson chi-square test of independence on the
  subtype x outcome table; Fisher's exact test when the table is 2x2 and any
  expected count is < 5 (Cochran's rule).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations
from typing import Sequence

import numpy as np
from scipy import stats

from .de import bh_fdr
from .io import FeatureMatrix
from .preprocess import log_cpm
from .reduction import PCAResult, pairwise_sq_distances


@dataclass
class OutcomeTest:
    outcome: str
    kind: str  # "continuous" | "binary"
    test: str
    statistic: float
    pvalue: float
    per_group: dict[str, dict[str, float]]
    pairwise: list[tuple[str, str, float, float]] = field(default_factory=list)  # (g1, g2, p, q)


def compare_continuous(values: np.ndarray, groups: Sequence[str], name: str = "outcome") -> OutcomeTest:
    values = np.asarray(values, float)
    groups = np.asarray(groups)
    levels = sorted(set(groups.tolist()))
    samples = [values[(groups == g) & ~np.isnan(values)] for g in levels]
    if len(levels) < 2:
        raise ValueError("need at least two groups")
    h, p = stats.kruskal(*samples)
    per = {g: {"n": float(len(s)), "median": float(np.median(s)), "q1": float(np.percentile(s, 25)),
               "q3": float(np.percentile(s, 75)), "mean": float(np.mean(s))} for g, s in zip(levels, samples)}
    pairs = list(combinations(range(len(levels)), 2))
    raw = [float(stats.mannwhitneyu(samples[i], samples[j], alternative="two-sided").pvalue) for i, j in pairs]
    q = bh_fdr(raw)
    pw = [(levels[i], levels[j], raw[k], float(q[k])) for k, (i, j) in enumerate(pairs)]
    return OutcomeTest(name, "continuous", "Kruskal-Wallis", float(h), float(p), per, pw)


def compare_binary(values: np.ndarray, groups: Sequence[str], name: str = "outcome") -> OutcomeTest:
    values = np.asarray(values).astype(int)
    groups = np.asarray(groups)
    levels = sorted(set(groups.tolist()))
    table = np.array([[np.sum((groups == g) & (values == 1)), np.sum((groups == g) & (values == 0))] for g in levels])
    per = {g: {"n": float(table[i].sum()), "events": float(table[i, 0]),
               "rate": float(table[i, 0] / table[i].sum()) if table[i].sum() else float("nan")}
           for i, g in enumerate(levels)}
    if (table.sum(axis=0) == 0).any():
        return OutcomeTest(name, "binary", "none (constant outcome)", float("nan"), 1.0, per)
    chi2, p, _, expected = stats.chi2_contingency(table, correction=False)
    if table.shape == (2, 2) and (expected < 5).any():
        res = stats.fisher_exact(table)
        return OutcomeTest(name, "binary", "Fisher exact", float(res.statistic), float(res.pvalue), per)
    return OutcomeTest(name, "binary", "Chi-square", float(chi2), float(p), per)


@dataclass
class SubtypeModel:
    """Frozen preprocessing + PCA + centroids for assigning new subjects."""

    filtered_features: list[str]
    hvf_features: list[str]
    hvf_mean: np.ndarray
    hvf_sd: np.ndarray
    pca: PCAResult
    centroids: np.ndarray  # (k, n_pcs)
    subtype_names: list[str]

    def embed(self, counts: FeatureMatrix) -> np.ndarray:
        index = {f: i for i, f in enumerate(counts.features)}
        missing = [f for f in self.filtered_features if f not in index]
        if missing:
            raise ValueError(f"{len(missing)} model features missing from input, e.g. {missing[:3]}")
        sub = counts.values[[index[f] for f in self.filtered_features]]
        le = log_cpm(sub)
        pos = {f: i for i, f in enumerate(self.filtered_features)}
        h = le[[pos[f] for f in self.hvf_features]]
        z = (h - self.hvf_mean[:, None]) / self.hvf_sd[:, None]
        return self.pca.transform(z.T)

    def assign(self, counts: FeatureMatrix) -> list[str]:
        scores = self.embed(counts)
        idx = np.argmin(pairwise_sq_distances(scores, self.centroids), axis=1)
        return [self.subtype_names[i] for i in idx]


def fit_subtype_model(filtered_features: list[str], hvf: FeatureMatrix, labels: np.ndarray,
                      pca_fit: PCAResult, subtype_names: list[str]) -> SubtypeModel:
    mu = hvf.values.mean(axis=1)
    sd = hvf.values.std(axis=1, ddof=1)
    sd[sd == 0] = 1.0
    scores = pca_fit.transform(((hvf.values - mu[:, None]) / sd[:, None]).T)
    cents = np.array([scores[labels == k].mean(axis=0) for k in range(len(subtype_names))])
    return SubtypeModel(filtered_features, list(hvf.features), mu, sd, pca_fit, cents, subtype_names)
