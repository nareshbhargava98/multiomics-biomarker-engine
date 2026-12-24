# Skill index

The existing [AGENTS.md](AGENTS.md) defines the operating contract. These
playbooks are documentation for a human or compatible assistant; their
presence does not mean an autonomous runtime is running.

- [Evidence Handoff Review](skills/evidence-handoff-review.md)
- [Marker And Pathway Characterisation](skills/marker-and-pathway-characterisation.md)
- [New Sample Assignment](skills/new-sample-assignment.md)
- [Outcome Stratification](skills/outcome-stratification.md)
- [Subtype Discovery](skills/subtype-discovery.md)

The evidence-handoff example is a deterministic, offline metadata check.
Bundled examples are synthetic and not validated for clinical or regulatory use.

<!-- review-case -->
## Molecular biology example

[What happened between file and figure?](skills/review-processing-notes/SKILL.md) · [Metadata exercise](examples/evidence_case.json) · [Expected JSON](examples/expected-handoff.json)

Request the processing record associated with the figure and preserve both versions for comparison.

<!-- report-review -->
## Report review

[Which samples were held out?](SHOWCASE.md) · [Skill](skills/check-report/SKILL.md) · [Offline reviewer](agents/report.py)

A split within simulated data is not independent clinical validation.
