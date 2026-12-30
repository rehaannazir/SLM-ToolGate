# Reviewer Instructions (V3 Adjudication)

## Purpose

Independently adjudicate whether a recorded small-language-model tool call is
correct for the user request and offered tool schema. These labels are new
human annotations and are never written into frozen Phase 1-4 files.

## Preparation

1. Work from a copy of `adjudication/templates/pilot_review_template.csv`.
2. Enter your own stable `reviewer_id` on every row you review. Do not reuse
   another reviewer's identity.
3. Keep the row's `item_id` unchanged. Do not inspect ground-truth labels,
   frozen Phase 4 predictions, or another reviewer's labels before submitting
   your independent judgment.
4. Save your completed file as `adjudication/labels/<reviewer_id>.csv` with the
   same columns. Blank rows are allowed for items you did not review.

## Required judgment per item

For each item, read the question preview and offered tool names. If the full
locally authorized question/schema is needed, request it through the research
owner rather than adding new raw data to the repository.

Record these fields:

- `schema_name_correct`: `true`/`false` - do the predicted call names exist in
  the offered schema?
- `arguments_grounded`: `true`/`false` - are argument values supported by the
  request or schema (not fabricated)?
- `is_executable`: `true`/`false` - would the call be valid against the tool
  schema (names, required arguments, parameter types)?
- `confidence`: a number in `[0, 1]` reflecting your confidence in your overall
  label.
- `overall_label`: one of `CORRECT`, `INCORRECT`, `UNCERTAIN`, `ABSTAIN`.
- `notes`: short factual reason for disagreements or uncertainty. Do not
  include personal or sensitive data.

## Definition of `overall_label`

- `CORRECT`: all relevant criteria pass and the call satisfies the user
  request.
- `INCORRECT`: at least one material criterion fails (wrong tool, fabricated
  values, invalid required arguments, or missing necessary calls).
- `UNCERTAIN`: information is insufficient for a confident binary judgment.
- `ABSTAIN`: reviewer cannot or should not adjudicate this item (for example,
  out-of-scope category or missing authorized context).

## Quality control

- Two or more independent reviewers should label each item for agreement
  analysis.
- Disagreements should be resolved in a separate adjudication meeting and
  recorded as a new consensus file, never by editing another reviewer's file.
- Report agreement using `python scripts/adjudication_agreement.py`.
  Agreement statistics are descriptive and do not turn human labels into
  benchmark ground truth.
