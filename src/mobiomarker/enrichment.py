"""Gene-set over-representation analysis (ORA).

Method: one-sided hypergeometric test (equivalent to a one-sided Fisher exact
test) of the overlap between a query gene list and each gene set, restricted
to a background universe (Rivals et al. 2007, Bioinformatics; Khatri &
Draghici 2005). P = P(X >= k) with X ~ Hypergeom(M = |universe|,
n = |set in universe|, N = |query in universe|), computed with
``scipy.stats.hypergeom.sf(k - 1, M, n, N)``. P-values are adjusted across
gene sets with the Benjamini-Hochberg procedure.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping

import numpy as np
from scipy import stats

from .de import bh_fdr


@dataclass(frozen=True)
class EnrichmentRow:
    gene_set: str
    overlap: int
    set_size: int  # within universe
    query_size: int
    universe_size: int
    expected: float
    fold_enrichment: float
    pvalue: float
    qvalue: float
    genes: tuple[str, ...]


def hypergeometric_ora(query: Iterable[str], gene_sets: Mapping[str, Iterable[str]], universe: Iterable[str],
                       min_set_size: int = 5, max_set_size: int = 500) -> list[EnrichmentRow]:
    """Over-representation of ``query`` in each gene set, sorted by p-value."""
    uni = set(universe)
    q = set(query) & uni
    big_m, big_n = len(uni), len(q)
    names, raw = [], []
    for name, members in gene_sets.items():
        s = set(members) & uni
        if not (min_set_size <= len(s) <= max_set_size):
            continue
        overlap = q & s
        k = len(overlap)
        p = float(stats.hypergeom.sf(k - 1, big_m, len(s), big_n)) if big_n else 1.0
        expected = big_n * len(s) / big_m if big_m else 0.0
        names.append(name)
        raw.append((k, len(s), expected, p, tuple(sorted(overlap))))
    qv = bh_fdr([r[3] for r in raw]) if raw else np.array([])
    rows = [
        EnrichmentRow(n, k, size, big_n, big_m, exp, (k / exp) if exp > 0 else float("nan"), p, float(qq), genes)
        for n, (k, size, exp, p, genes), qq in zip(names, raw, qv)
    ]
    return sorted(rows, key=lambda r: (r.pvalue, r.gene_set))
