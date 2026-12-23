"""Seeded simulators for every dataset bundled with this repository.

ALL DATA PRODUCED HERE IS SYNTHETIC. There are no real patients, samples,
genes or pathways behind these files. Feature names (``G0001``, ``P001``) and
gene-set names (``SYN_*``) are invented placeholders.

Model
-----
* RNA counts: gamma-Poisson (negative binomial) draws with gene-specific
  baseline means, sample-specific library-size factors and three latent
  molecular subtypes, each up-regulating its own block of "program" genes.
* Protein layer: log-scale Gaussian abundances; a subset tracks each subtype.
* Clinical table: age, sex, and two outcomes whose distribution depends on
  the latent subtype (progression-free months and a binary responder flag).
* Gene sets: one set per subtype program (mixed with off-program genes) plus
  random decoy sets, so over-representation analysis has a known answer.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .io import FeatureMatrix, write_matrix, write_table

DEFAULT_SEED = 20260214
DATA_DIR = Path(__file__).resolve().parent / "data"
SUBTYPE_NAMES = ("A", "B", "C")


@dataclass
class SyntheticCohort:
    rna_counts: FeatureMatrix
    protein: FeatureMatrix
    clinical: list[dict[str, object]]
    gene_sets: dict[str, list[str]]
    true_subtype: np.ndarray  # integer labels 0..K-1
    program_genes: dict[str, list[str]]


def simulate_cohort(n_per_subtype: tuple[int, ...] = (60, 50, 40), n_genes: int = 1500, n_proteins: int = 120,
                    program_size: int = 40, fold_change: float = 4.0, seed: int = DEFAULT_SEED) -> SyntheticCohort:
    """Simulate a multi-omics cohort with known subtype structure."""
    rng = np.random.default_rng(seed)
    k = len(n_per_subtype)
    labels = np.repeat(np.arange(k), n_per_subtype)
    labels = labels[rng.permutation(len(labels))]
    n = len(labels)
    genes = [f"G{i + 1:04d}" for i in range(n_genes)]
    samples = [f"S{j + 1:03d}" for j in range(n)]

    # gene baselines: a log-normal spread of expressed genes plus ~20% essentially
    # unexpressed genes, so that low-expression filtering has real work to do
    base = np.exp(rng.normal(2.2, 1.6, n_genes))
    off = rng.random(n_genes) < 0.2
    base[off] = np.exp(rng.normal(-3.0, 1.0, int(off.sum())))
    dispersion = 0.05 + 0.4 / np.sqrt(base + 1)
    lib = np.exp(rng.normal(0, 0.35, n))

    order = rng.permutation(np.flatnonzero(base > 8))  # programs use reasonably expressed genes
    if len(order) < k * program_size:
        raise ValueError(f"only {len(order)} expressed genes for {k} programs of {program_size}; increase n_genes")
    programs: dict[str, list[int]] = {}
    for s in range(k):
        programs[SUBTYPE_NAMES[s]] = sorted(order[s * program_size:(s + 1) * program_size].tolist())
    mu = np.outer(base, lib)
    for s in range(k):
        idx = programs[SUBTYPE_NAMES[s]]
        cols = labels == s
        mu[np.ix_(idx, np.flatnonzero(cols))] *= fold_change
    r = 1.0 / dispersion[:, None]
    lam = rng.gamma(shape=r, scale=mu / r)
    counts = rng.poisson(lam).astype(float)

    # protein layer
    prot = rng.normal(10.0, 1.0, (n_proteins, n)) + rng.normal(0, 0.8, n_proteins)[:, None]
    for s in range(k):
        idx = np.arange(s * 10, s * 10 + 10)
        prot[np.ix_(idx, np.flatnonzero(labels == s))] += 1.5
    proteins = [f"P{i + 1:03d}" for i in range(n_proteins)]

    # clinical outcomes depend on subtype
    pfs_scale = np.array([18.0, 9.0, 5.0, 12.0, 7.0])[:k]
    resp_p = np.array([0.55, 0.30, 0.12, 0.4, 0.2])[:k]
    clinical: list[dict[str, object]] = []
    for j in range(n):
        s = labels[j]
        clinical.append({
            "sample_id": samples[j],
            "age": int(np.clip(rng.normal(62, 10), 30, 90)),
            "sex": "F" if rng.random() < 0.5 else "M",
            "pfs_months": round(float(rng.gamma(2.0, pfs_scale[s] / 2.0)), 2),
            "responder": int(rng.random() < resp_p[s]),
        })

    # gene sets: 30 program genes + 10 random genes per program set, plus decoys
    gene_sets: dict[str, list[str]] = {}
    program_names = {"A": "SYN_PROGRAM_A_INTERFERON_LIKE", "B": "SYN_PROGRAM_B_PROLIFERATION_LIKE",
                     "C": "SYN_PROGRAM_C_STROMAL_LIKE"}
    for s in range(k):
        name = SUBTYPE_NAMES[s]
        members = rng.choice(programs[name], 30, replace=False).tolist()
        members += rng.choice(n_genes, 10, replace=False).tolist()
        gene_sets[program_names.get(name, f"SYN_PROGRAM_{name}")] = sorted({genes[i] for i in members})
    for d in range(20):
        size = int(rng.integers(15, 60))
        gene_sets[f"SYN_DECOY_{d + 1:02d}"] = sorted({genes[i] for i in rng.choice(n_genes, size, replace=False)})

    return SyntheticCohort(
        rna_counts=FeatureMatrix(counts, genes, samples),
        protein=FeatureMatrix(prot, proteins, list(samples)),
        clinical=clinical,
        gene_sets=gene_sets,
        true_subtype=labels,
        program_genes={k_: [genes[i] for i in v] for k_, v in programs.items()},
    )


def generate_all(out_dir: str | Path = DATA_DIR, seed: int = DEFAULT_SEED) -> dict[str, Path]:
    """Write every bundled synthetic file and return their paths."""
    out = Path(out_dir)
    c = simulate_cohort(seed=seed)
    paths = {
        "rna_counts": out / "synthetic_rna_counts.csv",
        "protein": out / "synthetic_protein.csv",
        "clinical": out / "synthetic_clinical.csv",
        "truth": out / "synthetic_truth.csv",
        "gene_sets": out / "synthetic_gene_sets.json",
    }
    write_matrix(paths["rna_counts"], c.rna_counts, integer=True)
    write_matrix(paths["protein"], c.protein)
    write_table(paths["clinical"], c.clinical, ["sample_id", "age", "sex", "pfs_months", "responder"])
    write_table(paths["truth"], [{"sample_id": s, "true_subtype": SUBTYPE_NAMES[t]}
                                 for s, t in zip(c.rna_counts.samples, c.true_subtype)], ["sample_id", "true_subtype"])
    with open(paths["gene_sets"], "w", encoding="utf-8") as handle:
        json.dump({
            "notice": "SYNTHETIC gene sets authored for this repository. Names and memberships are invented "
                      "and do not correspond to any real pathway database.",
            "seed": seed,
            "gene_sets": c.gene_sets,
        }, handle, indent=1)
    return paths
