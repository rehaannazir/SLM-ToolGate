# V3 Human Adjudication Infrastructure

This directory contains the human-review infrastructure for V3 Stages 6-7.
It is intentionally separate from all frozen benchmark labels and frozen
research artifacts.

- `templates/`: blank review CSV templates; the pilot template is generated
  from local locked-test inputs without ground-truth labels.
- `labels/`: per-reviewer label CSVs. Reviewers are named by their own
  `reviewer_id`. No labels are pre-filled and no labels are invented.
- `register.csv`: pilot item register showing assignment status.
- `REVIEW_INSTRUCTIONS.md`: reviewer workflow and label definitions.
- `RUBRIC.md`: rubric for schema validity, argument grounding, executability,
  and the overall correctness label.

The data benchmark licensing/provenance question is unresolved; this
infrastructure does not redistribute benchmark data. Generated templates use
only local authorized artifacts and must not be published until the licensing
review is complete.
