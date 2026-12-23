---
name: outcome-stratification
description: Test whether an outcome differs across molecular subtypes with the right statistical test, and summarise effect sizes per subtype.
---

# Outcome stratification

## When to use
You have subtype labels and a clinical-style outcome table keyed by `sample_id`.

## Steps
1. Confirm every analysed sample has an outcome record; report how many are missing.
2. Choose the test by outcome type:
   - continuous / skewed (e.g. months): Kruskal-Wallis; if significant, follow up with pairwise `scipy.stats.mannwhitneyu` and correct with `de.bh_fdr`;
   - binary: Pearson chi-square; Fisher exact when a 2x2 table has any expected count < 5.
3. Run `mobiomarker run --clinical clinical.csv` (or call `stratify.compare_continuous` / `compare_binary`).
4. Report per-subtype n, median and IQR (continuous) or event rate (binary), the omnibus statistic and p-value, and pairwise q-values.
5. Note that subtypes were derived from the same samples; the comparison is exploratory and needs confirmation in an independent cohort.

## Output
Stratification table and three bullets: largest contrast, its magnitude, and the main caveat.

## Guardrails
Do not translate group-level differences into individual predictions or treatment recommendations.
