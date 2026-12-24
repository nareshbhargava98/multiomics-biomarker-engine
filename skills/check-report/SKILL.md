---
name: check-report
description: Reconcile the aggregate figures in the molecular biology example and verify a proposed JSON summary.
---

# Which samples were held out?

1. Use `examples/report-input.json` only. The figures are a snapshot from README.md · Demo output, src/mobiomarker/data/synthetic_clinical.csv.
2. Reconcile the evaluation subset with the 120 samples used for fitting. Keep the units and source references together.
3. Run `python -m agents.report` and compare with `examples/report-result.json`.
4. To evaluate a model answer, pass its raw JSON to `python -m agents.report check` on standard input.
   Reject mismatched values, missing sources and changed review status.
5. Explain this limit: A split within simulated data is not independent clinical validation. Leave approval to a human.
