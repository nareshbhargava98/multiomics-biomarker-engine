---
name: new-sample-assignment
description: Assign new de-identified research samples to previously discovered subtypes with a frozen preprocessing + PCA + nearest-centroid model, and check assignment quality.
---

# New sample assignment

## When to use
A model cohort has defined subtypes and new samples need labels.

## Steps
1. Verify the new matrix contains every feature retained by the training filter (the command fails loudly otherwise).
2. Run `mobiomarker assign --train-counts train.csv --counts new.csv > assignments.csv`.
3. Hold-out check: split the training cohort 80/20 (as `mobiomarker demo` does), fit on 80 %, assign 20 %, and report ARI against the full-cohort labels.
4. Report the distribution of assigned subtypes and compare with training proportions; a large shift may indicate batch effects.

## Output
`assignments.csv`, hold-out ARI, subtype proportions (training vs new).

## Guardrails
Assignments are research labels, not diagnostic results. Do not apply to identifiable patient data.
