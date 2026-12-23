---
name: marker-and-pathway-characterisation
description: Characterise each subtype with FDR-controlled marker features and hypergeometric over-representation against a supplied gene-set collection.
---

# Marker and pathway characterisation

## When to use
Subtypes are fixed and you need to describe what distinguishes them.

## Steps
1. Run the pipeline with `--out-dir results/`; open `markers.csv` and `summary.json`.
2. For each subtype report the number of up-regulated features (q < 0.05, log2FC >= 1) and the top 10 by log2FC.
3. Re-run with `--method mannwhitney`; report the overlap of top-20 marker lists between methods (Jaccard).
4. For ORA, confirm the universe is all tested features (not the whole genome) and list sets with q < 0.05 together with overlap / set size and fold enrichment.
5. Flag sets enriched in more than one subtype and sets with overlap < 3 genes as low-confidence.

## Output
Per subtype: marker table, ORA table, method-concordance number, two-sentence summary.

## Guardrails
Gene sets bundled here are synthetic. When using real collections, respect their licences and cite them; never paste their content into the repository.
