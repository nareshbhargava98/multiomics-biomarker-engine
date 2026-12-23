---
name: subtype-discovery
description: Discover molecular subtypes from a count matrix (optionally with a protein block), justify the number of clusters and check robustness across methods and seeds.
---

# Subtype discovery

## When to use
You have a features x samples count matrix and want data-driven patient groups.

## Steps
1. Run `mobiomarker run --counts counts.csv --protein protein.csv --out-dir results/` (omit `--protein` or add `--rna-only` for a single layer).
2. From the report record: features after filtering, HVF count, explained variance of PC1-PC5, silhouette for every k, any excluded k.
3. Accept a k only if its silhouette is clearly highest among eligible k and k-means vs graph clustering ARI >= 0.8.
4. Robustness: rerun with `mobiomarker run --seed 1`, `mobiomarker run --seed 2` and `mobiomarker run --n-hvf 1000`; compute ARI between label sets from `subtypes.csv`.
5. If the structure is weak (best silhouette < 0.1 or ARI < 0.5), report "no robust subtypes" instead of naming groups.

## Output
Table `run | k | silhouette | ARI vs reference`, subtype sizes, and a 2-D scatter description from `embed_1/embed_2`.

## Guardrails
Subtypes are statistical groupings of synthetic or de-identified research data, not diagnoses.
