"""Expression-matrix preprocessing.

Methods
-------
* Library-size normalisation to counts per million (CPM) and log2(CPM + 1)
  transform (Robinson & Oshlack 2010 discuss library-size effects; CPM is the
  simplest scaling normaliser).
* Low-expression filtering: keep features with CPM >= ``min_cpm`` in at least
  ``min_fraction`` of samples (the filtering heuristic popularised by the
  edgeR/limma workflows, Law et al. 2016, F1000Research).
* Highly variable features: per-feature dispersion (variance / mean on the
  linear scale) is z-scored within bins of mean expression, following the
  binned-dispersion approach described by Satija et al. 2015 (Nat Biotechnol)
  and Zheng et al. 2017 (Nat Commun). Features with the largest normalised
  dispersion are retained.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .io import FeatureMatrix


def cpm(counts: np.ndarray) -> np.ndarray:
    """Counts per million per sample (columns are samples)."""
    counts = np.asarray(counts, dtype=float)
    if np.any(counts < 0):
        raise ValueError("counts must be non-negative")
    lib = counts.sum(axis=0)
    if np.any(lib == 0):
        raise ValueError("a sample has zero total counts")
    return counts / lib * 1e6


def log_cpm(counts: np.ndarray, pseudocount: float = 1.0) -> np.ndarray:
    return np.log2(cpm(counts) + pseudocount)


def filter_low_expression(counts: np.ndarray, min_cpm: float = 1.0, min_fraction: float = 0.1) -> np.ndarray:
    """Boolean mask of features passing the CPM filter."""
    c = cpm(counts)
    return (c >= min_cpm).mean(axis=1) >= min_fraction


def highly_variable_features(log_expr: np.ndarray, n_top: int = 500, n_bins: int = 20) -> tuple[np.ndarray, np.ndarray]:
    """Return (indices of top features, normalised dispersion per feature).

    Dispersion is computed on the de-logged scale; features are binned by mean
    log expression and dispersions are z-scored within each bin.
    """
    lin = np.expm1(np.asarray(log_expr) * np.log(2))  # back to CPM-like scale
    mean = lin.mean(axis=1)
    var = lin.var(axis=1, ddof=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        disp = np.where(mean > 0, var / mean, 0.0)
    log_disp = np.log(disp + 1e-12)
    log_mean = np.log1p(mean)
    edges = np.quantile(log_mean, np.linspace(0, 1, n_bins + 1))
    bins = np.clip(np.searchsorted(edges, log_mean, side="right") - 1, 0, n_bins - 1)
    z = np.zeros_like(log_disp)
    for b in np.unique(bins):
        m = bins == b
        sd = log_disp[m].std(ddof=1) if m.sum() > 1 else 0.0
        z[m] = (log_disp[m] - log_disp[m].mean()) / sd if sd > 0 else 0.0
    n_top = min(n_top, len(z))
    top = np.argsort(-z, kind="stable")[:n_top]
    return np.sort(top), z


def standardize_rows(x: np.ndarray) -> np.ndarray:
    """Z-score each feature (row) across samples; constant rows become zero."""
    mu = x.mean(axis=1, keepdims=True)
    sd = x.std(axis=1, ddof=1, keepdims=True)
    sd[sd == 0] = 1.0
    return (x - mu) / sd


@dataclass
class PreprocessResult:
    """Outputs of the RNA preprocessing pipeline."""

    filtered_counts: FeatureMatrix
    log_expr: FeatureMatrix  # log2 CPM of all filtered features (used for DE)
    hvf: FeatureMatrix  # log2 CPM of highly variable features (used for PCA)
    n_input_features: int
    n_after_filter: int
    hvf_scores: np.ndarray


def preprocess_counts(counts: FeatureMatrix, min_cpm: float = 1.0, min_fraction: float = 0.1,
                      n_hvf: int = 500) -> PreprocessResult:
    """Filter -> CPM -> log2 -> HVF selection."""
    keep = filter_low_expression(counts.values, min_cpm, min_fraction)
    filt = counts.subset_features(keep)
    le = FeatureMatrix(log_cpm(filt.values), filt.features, filt.samples)
    top, scores = highly_variable_features(le.values, n_top=n_hvf)
    return PreprocessResult(filt, le, le.subset_features(top), len(counts.features), int(keep.sum()), scores)
