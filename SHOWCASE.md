# Molecular biology: Which samples were held out?

Reconcile the evaluation subset with the 120 samples used for fitting.

**Source:** README.md · Demo output, src/mobiomarker/data/synthetic_clinical.csv in `multiomics-biomarker-engine`. The download includes the aggregate snapshot,
not the underlying dataset. These are synthetic project examples or software checks.

| Measure | Value |
| --- | ---: |
| Simulated samples | 150 |
| Held-out samples | 30 |

**Calculation:** 30 ÷ 150 × 100 = 20%

The held-out subset is distinct from the fitting count. Reporting both makes the evaluation easier to interpret. **Limit:** A split within simulated data is not independent clinical validation.

## Reproduce the calculation

From the extracted folder or repository root, use Python 3.11 or later. No dependencies or API keys are needed.

```console
python -m agents.report
python -m agents.report prompt
```

The first command calculates the [result](examples/report-result.json) from the
[source snapshot](examples/report-input.json). It does not rerun the underlying study.
The second prints the [model prompt](examples/report-prompt.txt) locally.

## Check a Claude or ChatGPT answer

Optionally paste only the supplied prompt into a new chat. Save the JSON reply without
Markdown fences as `reply.json`. Use `Get-Content -Raw reply.json | python -m agents.report check`
in PowerShell or `python -m agents.report check < reply.json` in a POSIX shell.
Try removing a source in a copy: the checker should reject it. No data is sent automatically.
Agreement checks arithmetic and provenance, not scientific validity.

[Review skill](skills/check-report/SKILL.md) · Research and education only. Human review required.
