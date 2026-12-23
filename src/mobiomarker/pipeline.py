"""End-to-end multi-omics biomarker discovery and stratification pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping, Sequence

import numpy as np

from . import clustering, de, enrichment, preprocess, reduction, stratify
from .io import FeatureMatrix


@dataclass
class PipelineConfig:
    min_cpm: float = 1.0
    min_fraction: float = 0.1
    n_hvf: int = 500
    n_pcs: int = 10
    k_range: tuple[int, int] = (2, 6)
    n_init: int = 10
    knn: int = 15
    de_method: str = "welch"
    alpha: float = 0.05
    min_lfc: float = 1.0
    seed: int = 0
    use_protein: bool = True


@dataclass
class PipelineResult:
    config: PipelineConfig
    samples: list[str]
    prep: preprocess.PreprocessResult
    pca: reduction.PCAResult
    block_weights: list[float]
    selection: clustering.KSelection
    labels: np.ndarray
    subtype_names: list[str]
    graph_labels: np.ndarray
    graph_vs_kmeans_ari: float
    embedding: np.ndarray
    markers: list[de.ClusterMarkers]
    enrichment: dict[str, list[enrichment.EnrichmentRow]]
    outcome_tests: list[stratify.OutcomeTest]
    model: stratify.SubtypeModel
    notes: list[str] = field(default_factory=list)

    @property
    def subtypes(self) -> list[str]:
        return [self.subtype_names[i] for i in self.labels]




def _align(m: FeatureMatrix, samples: Sequence[str]) -> FeatureMatrix:
    pos = {s: i for i, s in enumerate(m.samples)}
    missing = [s for s in samples if s not in pos]
    if missing:
        raise ValueError(f"samples missing from {m.features[:1]}... block: {missing[:3]}")
    return m.subset_samples([pos[s] for s in samples])


def run_pipeline(counts: FeatureMatrix, gene_sets: Mapping[str, Sequence[str]],
                 clinical: Sequence[Mapping[str, str]] | None = None, protein: FeatureMatrix | None = None,
                 config: PipelineConfig | None = None) -> PipelineResult:
    cfg = config or PipelineConfig()
    notes: list[str] = []
    prep = preprocess.preprocess_counts(counts, cfg.min_cpm, cfg.min_fraction, cfg.n_hvf)
    z_rna = preprocess.standardize_rows(prep.hvf.values).T  # samples x features

    rna_pca = reduction.pca(z_rna, cfg.n_pcs)
    if protein is not None and cfg.use_protein:
        prot = _align(protein, counts.samples)
        z_prot = preprocess.standardize_rows(prot.values).T
        pc, weights = reduction.mfa_integrate([z_rna, z_prot], cfg.n_pcs)
        notes.append(f"Integrated RNA ({z_rna.shape[1]} HVF) + protein ({z_prot.shape[1]}) blocks by MFA weighting")
    else:
        pc, weights = rna_pca, [1.0]
        notes.append("RNA-only analysis")

    x = pc.scores
    sel = clustering.choose_k(x, range(cfg.k_range[0], cfg.k_range[1] + 1), cfg.n_init, cfg.seed)
    labels = sel.result.labels
    names = [f"MS{i + 1}" for i in range(sel.best_k)]

    graph = reduction.knn_graph(x, cfg.knn)
    glabels = clustering.label_propagation(graph, seed=cfg.seed)
    ari = clustering.adjusted_rand_index(labels, glabels)
    emb = reduction.spectral_embedding(graph, 2)

    markers = de.rank_markers(prep.log_expr.values, labels, prep.log_expr.features, cfg.de_method,
                              cfg.alpha, cfg.min_lfc)
    universe = prep.log_expr.features
    enr: dict[str, list[enrichment.EnrichmentRow]] = {}
    for cm in markers:
        t = cm.table
        up = np.flatnonzero(t.significant(cfg.alpha, cfg.min_lfc) & (t.log2fc > 0))
        enr[names[cm.cluster]] = enrichment.hypergeometric_ora([t.features[i] for i in up], gene_sets, universe)

    tests: list[stratify.OutcomeTest] = []
    if clinical:
        by_id = {r["sample_id"]: r for r in clinical}
        rows = [by_id.get(s) for s in counts.samples]
        if any(r is None for r in rows):
            notes.append("some samples lack clinical data; outcome tests use available samples")
        groups = np.array([names[l] for l, r in zip(labels, rows) if r is not None])
        present = [r for r in rows if r is not None]
        if present and "pfs_months" in present[0]:
            tests.append(stratify.compare_continuous(np.array([float(r["pfs_months"]) for r in present]),
                                                     groups, "pfs_months"))
        if present and "responder" in present[0]:
            tests.append(stratify.compare_binary(np.array([int(r["responder"]) for r in present]),
                                                 groups, "responder"))

    model = stratify.fit_subtype_model(prep.log_expr.features, prep.hvf, labels, rna_pca, names)
    return PipelineResult(cfg, list(counts.samples), prep, pc, weights, sel, labels, names, glabels, ari,
                          emb, markers, enr, tests, model, notes)


def format_report(res: PipelineResult, n_markers: int = 5, n_sets: int = 3) -> str:
    p = res.prep
    lines = [
        "MULTI-OMICS BIOMARKER REPORT (synthetic data)",
        "=" * 72,
        f"Samples: {len(res.samples)}   RNA features: {p.n_input_features} -> {p.n_after_filter} after CPM filter"
        f" -> {len(p.hvf.features)} HVF",
        *[f"Note: {n}" for n in res.notes],
        "",
        "PCA explained variance ratio (first 5 PCs): "
        + ", ".join(f"PC{i + 1} {100 * v:.1f}%" for i, v in enumerate(res.pca.explained_variance_ratio[:5])),
        "",
        "k-means++ (" + str(res.config.n_init) + " restarts) silhouette by k: "
        + ", ".join(f"k={k}: {s:.3f}" for k, s in res.selection.scores.items()),
        *([f"k excluded (a cluster smaller than the minimum size): {res.selection.excluded}"]
          if res.selection.excluded else []),
        f"Selected k = {res.selection.best_k}; label-propagation graph clusters: {len(np.unique(res.graph_labels))}"
        f" (ARI vs k-means {res.graph_vs_kmeans_ari:.3f})",
        "",
        "Subtype sizes: " + ", ".join(f"{n}={int((res.labels == i).sum())}" for i, n in enumerate(res.subtype_names)),
    ]
    for cm in res.markers:
        name = res.subtype_names[cm.cluster]
        t = cm.table
        n_sig = int((t.significant(res.config.alpha, res.config.min_lfc) & (t.log2fc > 0)).sum())
        top = ", ".join(f"{t.features[i]}({t.log2fc[i]:+.2f}, q={t.qvalue[i]:.1e})" for i in cm.markers[:n_markers])
        lines += ["", f"[{name}] {n_sig} up-regulated features (q<{res.config.alpha}, log2FC>={res.config.min_lfc})",
                  f"  top markers: {top or 'none'}"]
        for r in res.enrichment[name][:n_sets]:
            lines.append(f"  ORA {r.gene_set:<34} overlap {r.overlap:>2}/{r.set_size:<3} "
                         f"fold {r.fold_enrichment:5.1f}  q={r.qvalue:.1e}")
    if res.outcome_tests:
        lines += ["", "Stratification summary"]
        for t in res.outcome_tests:
            lines.append(f"  {t.outcome}: {t.test} statistic {t.statistic:.2f}, p = {t.pvalue:.2e}")
            for g, d in t.per_group.items():
                if t.kind == "continuous":
                    lines.append(f"    {g}: n={int(d['n'])}  median {d['median']:.1f} (IQR {d['q1']:.1f}-{d['q3']:.1f})")
                else:
                    lines.append(f"    {g}: n={int(d['n'])}  rate {100 * d['rate']:.1f}%")
            for g1, g2, pr, q in t.pairwise:
                lines.append(f"    {g1} vs {g2}: Mann-Whitney p={pr:.2e}, BH q={q:.2e}")
    return "\n".join(lines)
