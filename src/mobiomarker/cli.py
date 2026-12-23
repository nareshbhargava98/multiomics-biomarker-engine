"""Command-line interface: ``mobiomarker <command>`` (or ``python main.py <command>``)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

import numpy as np

from . import __version__, clustering, synthetic
from .io import read_gene_sets, read_matrix, read_table, write_table
from .pipeline import PipelineConfig, format_report, run_pipeline

DATA = synthetic.DATA_DIR
DEFAULTS = {
    "counts": DATA / "synthetic_rna_counts.csv",
    "protein": DATA / "synthetic_protein.csv",
    "clinical": DATA / "synthetic_clinical.csv",
    "gene_sets": DATA / "synthetic_gene_sets.json",
    "truth": DATA / "synthetic_truth.csv",
}
BANNER = "NOTE: research/educational tool. Synthetic data only. Not validated for clinical or regulatory use."


def _config(args: argparse.Namespace) -> PipelineConfig:
    return PipelineConfig(n_hvf=args.n_hvf, n_pcs=args.n_pcs, k_range=(args.k_min, args.k_max),
                          de_method=args.method, seed=args.seed, use_protein=not args.rna_only)


def cmd_generate(args: argparse.Namespace) -> int:
    for name, p in synthetic.generate_all(args.out, args.seed).items():
        print(f"wrote {name:<11} {p}")
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    counts = read_matrix(args.counts)
    protein = read_matrix(args.protein) if args.protein and not args.rna_only else None
    clinical = read_table(args.clinical) if args.clinical else None
    res = run_pipeline(counts, read_gene_sets(args.gene_sets), clinical, protein, _config(args))
    print(format_report(res))
    if args.truth and Path(args.truth).exists():
        truth = {r["sample_id"]: r["true_subtype"] for r in read_table(args.truth)}
        t = [truth[s] for s in res.samples]
        print(f"\nAgreement with simulated ground truth: ARI = {clustering.adjusted_rand_index(res.labels, t):.3f}")
    if args.out_dir:
        out = Path(args.out_dir)
        write_table(out / "subtypes.csv", [
            {"sample_id": s, "subtype": st, "embed_1": f"{e[0]:.5f}", "embed_2": f"{e[1]:.5f}",
             "pc1": f"{pc[0]:.4f}", "pc2": f"{pc[1]:.4f}"}
            for s, st, e, pc in zip(res.samples, res.subtypes, res.embedding, res.pca.scores)
        ], ["sample_id", "subtype", "embed_1", "embed_2", "pc1", "pc2"])
        marker_rows = []
        for cm in res.markers:
            t = cm.table
            for rank, i in enumerate(cm.markers, 1):
                marker_rows.append({"subtype": res.subtype_names[cm.cluster], "rank": rank, "feature": t.features[i],
                                    "log2fc": f"{t.log2fc[i]:.4f}", "pvalue": f"{t.pvalue[i]:.3e}",
                                    "qvalue": f"{t.qvalue[i]:.3e}"})
        write_table(out / "markers.csv", marker_rows, ["subtype", "rank", "feature", "log2fc", "pvalue", "qvalue"])
        enr = {k: [{"gene_set": r.gene_set, "overlap": r.overlap, "set_size": r.set_size,
                    "fold_enrichment": r.fold_enrichment, "pvalue": r.pvalue, "qvalue": r.qvalue}
                   for r in v] for k, v in res.enrichment.items()}
        summary = {
            "best_k": res.selection.best_k,
            "silhouette": {str(k): v for k, v in res.selection.scores.items()},
            "explained_variance_ratio": res.pca.explained_variance_ratio.tolist(),
            "enrichment": enr,
            "outcome_tests": [{"outcome": t.outcome, "test": t.test, "statistic": t.statistic, "pvalue": t.pvalue,
                               "per_group": t.per_group} for t in res.outcome_tests],
        }
        (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"\nwrote {out / 'subtypes.csv'}, {out / 'markers.csv'}, {out / 'summary.json'}")
    return 0


def cmd_assign(args: argparse.Namespace) -> int:
    """Fit on a training cohort, then assign subtypes to new subjects."""
    train = read_matrix(args.train_counts)
    res = run_pipeline(train, read_gene_sets(args.gene_sets), None, None,
                       PipelineConfig(n_hvf=args.n_hvf, n_pcs=args.n_pcs, seed=args.seed, use_protein=False))
    new = read_matrix(args.counts)
    assigned = res.model.assign(new)
    for s, a in zip(new.samples, assigned):
        print(f"{s},{a}")
    return 0


def cmd_demo(args: argparse.Namespace) -> int:
    print(BANNER, "\n")
    counts = read_matrix(DEFAULTS["counts"])
    protein = read_matrix(DEFAULTS["protein"])
    clinical = read_table(DEFAULTS["clinical"])
    sets = read_gene_sets(DEFAULTS["gene_sets"])
    truth = {r["sample_id"]: r["true_subtype"] for r in read_table(DEFAULTS["truth"])}
    res = run_pipeline(counts, sets, clinical, protein, PipelineConfig(seed=args.seed))
    print(format_report(res))
    t = [truth[s] for s in res.samples]
    print(f"\nAgreement with simulated ground truth: ARI = {clustering.adjusted_rand_index(res.labels, t):.3f}")

    # held-out assignment: fit on 80% of samples, assign the remaining 20%
    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(len(counts.samples))
    cut = int(0.8 * len(perm))
    tr, te = np.sort(perm[:cut]), np.sort(perm[cut:])
    fit = run_pipeline(counts.subset_samples(tr), sets, None, None, PipelineConfig(seed=args.seed, use_protein=False))
    held = counts.subset_samples(te)
    assigned = fit.model.assign(held)
    ari = clustering.adjusted_rand_index(assigned, [truth[s] for s in held.samples])
    print(f"Held-out nearest-centroid assignment ({len(te)} subjects, model fit on {len(tr)}): ARI vs truth = {ari:.3f}")
    return 0


def _add_common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--n-hvf", type=int, default=500)
    p.add_argument("--n-pcs", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="mobiomarker", description="Multi-omics biomarker discovery and stratification. " + BANNER)
    p.add_argument("--version", action="version", version=__version__)
    sub = p.add_subparsers(dest="command", required=True)

    g = sub.add_parser("generate-data", help="regenerate bundled synthetic data (seeded)")
    g.add_argument("--out", default=str(DATA))
    g.add_argument("--seed", type=int, default=synthetic.DEFAULT_SEED)
    g.set_defaults(func=cmd_generate)

    r = sub.add_parser("run", help="full pipeline: preprocess, reduce, cluster, DE, ORA, stratify")
    r.add_argument("--counts", default=str(DEFAULTS["counts"]))
    r.add_argument("--protein", default=str(DEFAULTS["protein"]))
    r.add_argument("--clinical", default=str(DEFAULTS["clinical"]))
    r.add_argument("--gene-sets", default=str(DEFAULTS["gene_sets"]))
    r.add_argument("--truth", default=str(DEFAULTS["truth"]), help="optional simulated truth for ARI")
    r.add_argument("--rna-only", action="store_true")
    r.add_argument("--method", choices=["welch", "mannwhitney"], default="welch")
    r.add_argument("--k-min", type=int, default=2)
    r.add_argument("--k-max", type=int, default=6)
    r.add_argument("--out-dir", help="write subtypes.csv, markers.csv, summary.json here")
    _add_common(r)
    r.set_defaults(func=cmd_run)

    a = sub.add_parser("assign", help="fit on training counts and assign subtypes to new subjects")
    a.add_argument("--train-counts", default=str(DEFAULTS["counts"]))
    a.add_argument("--gene-sets", default=str(DEFAULTS["gene_sets"]))
    a.add_argument("--counts", required=True)
    _add_common(a)
    a.set_defaults(func=cmd_assign)

    d = sub.add_parser("demo", help="run everything on bundled synthetic data")
    d.add_argument("--seed", type=int, default=0)
    d.set_defaults(func=cmd_demo)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
