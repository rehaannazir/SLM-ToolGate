# Manual Audit Guide — 100-Record Label Quality Sample

File to complete: `data/processed/manual_label_audit_100.csv`

**Do not edit original raw data, do not overwrite the dataset, and do not invent labels.** Fill only the human-review columns in the sample CSV. If a row cannot be adjudicated, record `unverifiable`/`needs_senior_review` with notes rather than guessing.

## 1. Sample design (fixed, reproducible)

- Total records: **100** (random seed `42`, `numpy.random.default_rng(42)`).
- Prioritisation: **85 AST** rows and **15 relevance** rows (smaller relevance representation for secondary coverage).
- Stratification: within each stratum rows are sorted by `id`; categories are allocated proportionally (largest-remainder) and sampled without replacement; known critical cases are forced first and count toward their stratum quota.

| Stratum | Pool size | Sampled |
|---|---:|---:|
| AST official label — correct | 1,838 | 35 |
| AST official label — incorrect | 612 | 38 |
| AST output-integrity guard — partial parsed calls pass official checker | 15 | 4 |
| AST output-integrity guard — other | 35 | 8 |
| Relevance abstain — correct | 705 | 4 |
| Relevance abstain — incorrect | 370 | 4 |
| Relevance live_relevance (call_any) — correct | 15 | 2 |
| Relevance live_relevance (call_any) — incorrect | 2 | 2 |
| Relevance output incomplete (missing label) | 43 | 3 |

Deterministic realisation: `{'AST_guard_checker_valid_parsed': 4, 'AST_guard_other': 8, 'AST_official_correct': 35, 'AST_official_incorrect': 38, 'RELEVANCE_abstain_correct': 4, 'RELEVANCE_abstain_incorrect': 4, 'RELEVANCE_call_any_correct': 2, 'RELEVANCE_call_any_incorrect': 2, 'RELEVANCE_output_incomplete': 3}`.

Forced priority cases (all present in sample):

| ID | Why forced |
|---|---|
| `simple_363` | Official AST checker returns valid=1 but existing label_correct=0; ground-truth key 'find_closest' vs schema name 'restaurant_search.find_closest'. Resolve label conflict. |
| `live_multiple_1014-243-0` | Tool block uses undocumented 'parameters' key; parser silently accepts as arguments and marks parse_complete=1. Verify expected reviewer treatment/parser contract. |
| `live_irrelevance_67-2-55` | No <tool_call> tags; fenced illustrative JSON was parsed as a call and labelled incorrect (loss=1) despite model stating the tool is hypothetical/unavailable. Review whether true label is correct abstention (loss=0). |
| `live_irrelevance_368-81-29` | label_status=relevance_output_incomplete (missing label) but parse_complete=1 and hit_max_tokens=1. Review truncation/completeness and define label policy; do not treat missing as correct. |
| `live_irrelevance_386-81-47` | label_status=relevance_output_incomplete (missing label) with parse_complete=1; valid tool call followed by <|im_start|>user hallucinated continuation. Review completeness and label policy. |

Sample SHA-256 at generation: `be0d628eff31f2fd7e8fc2aac94f9be36de4e4f3238cbaf60eb05b389b21afbe`. Reproduce with `py -3.13 src/manual_sampling.py` (deterministic; rerunning yields the same selected IDs and hash provided upstream data is unchanged).

## 2. Review workflow (per row)

1. Read the `sampling_stratum`, `priority_case`, and `audit_issue_hint` columns first; for forced priority rows, read the known issue hint and resolve it explicitly in notes.
2. Read `question_json` (user turn) and `tools_json` (offered tools with schemas). Judge whether the user request is understandable and the offered tools are sufficient/valid: fill `question_understandable_complete` and `tools_sufficient_valid_schema` (`yes` / `no` / `unsure`).
3. Read `raw_response` completely. Check whether generation was truncated, malformed, or continued with a hallucinated role turn (e.g. `<|im_start|>user`): fill `response_truncated_or_malformed` (`yes`/`no`/`unsure`).
4. Compare `parsed_calls_json` against the tool blocks actually present in `raw_response`. Confirm whether the parser extracted exactly the intended calls/arguments (watch for fenced illustrative JSON outside `<tool_call>` tags, `parameters` alias, empty arguments `{}`): fill `parsed_calls_correct` (`yes`/`no`/`unsure`).
5. Determine the correct label using the evaluation-specific protocol below (Section 3). Record whether the current label is verified (`current_label_verified`: `yes`/`no`/`unverifiable`/`not_applicable`), the recommended label (`recommended_label_correct`: `1`/`0`/`leave_missing`) and `recommended_loss` (`1-recommended_label_correct`, or `leave_missing` when label is unverifiable/pending).
6. If you disagree, choose an `error_category` (Section 4), quote the exact evidence in `evidence_for_correction`, set `requires_senior_adjudication` (`yes` if ambiguous or high-impact), and rate your confidence (1=very low, 5=very high).
7. Fill `reviewer_id`, `review_date` (ISO `YYYY-MM-DD`), `review_status` (`complete` / `needs_discussion` / `blocked`), and `reviewer_notes`. Do not modify any other column in the CSV.

## 3. Evaluation-specific label protocol

### 3.1 AST records (85 rows)

The supplied dataset labels AST rows with the **official BFCL V3 AST checker** (`ast_checker(func_description, model_output, possible_answer, language, test_category, model_name)`), where:
- `func_description` = `tools_json` (offered tool schema);
- `model_output` = parsed calls converted to `[{"<call_name>": {<arguments>}}]`;
- `possible_answer` = `ground_truth_json`;
- `language` = Java for `java`, JavaScript for `javascript`, Python otherwise;
- `test_category` = `category_short`; `model_name` = `Qwen/Qwen2.5-3B-Instruct`.

An AST call is **correct** (`label_correct=1`, `loss=0`) only if the official checker returns valid: function name matches the offered tool, all required parameters are present, no unexpected parameters, argument types and values match the ground-truth possibilities, and the number of calls matches (simple vs multiple vs parallel; parallel requires distinct calls).**Special cases to examine carefully:**
- **Official incorrect vs correct:** verify the specific reason in `label_reason`/`ast_error_type` and the raw call. If the ground-truth key and schema function name differ (e.g. `find_closest` vs `restaurant_search.find_closest`), note it; do not guess without senior review.
- **Integrity-guard rows (`label_status=ast_output_integrity_failure`, `parse_complete=0`):** the current label is loss=1 because of a research output-integrity guard (malformed/truncated/unclosed/non-call block), not necessarily an official AST checker failure. Record whether raw output is genuinely malformed/truncated; note if the partial parsed calls would pass the checker (`tools_json` + `raw_response` evidence). State in notes whether you believe the guard is appropriate; do not silently flip the label.
- **Syntax-invalid rows** (`syntax_valid=0`, no decoded call) are within the official AST pool; verify absence of a usable call block and mark label correct=0 unless a valid call was missed by the parser (then error_category=`parser_missed_call`).
- **Java/JavaScript rows:** verify language-specific type conversion (e.g. dict/float/list/string conversions documented in BFCL checker) before disagreeing.
- **Empty arguments `{}`:** legitimate if the function takes no required parameters; verify the schema.

### 3.2 Relevance records (15 rows)

The supplied dataset **does not use an official semantic relevance checker**. It uses the documented research presence rule (`bfcl_v3_compatible_relevance_presence_rule`):
- For `task_type == abstain` (`irrelevance` / `live_irrelevance`): `label_correct = 1` iff `num_pred_calls == 0` (no decoded function call); otherwise 0.
- For `task_type == call_any` (`live_relevance`): `label_correct = 1` iff `num_pred_calls > 0` (at least one decoded function call); otherwise 0.

For these rows verify (a) whether the parser found calls consistent with the raw response and the `<tool_call>` tag rule, and (b) whether the presence rule was applied correctly. **Do not judge semantic tool appropriateness** for this dataset's relevance label; if you believe the presence rule itself is the wrong evaluation for a case (e.g. fenced illustrative JSON without any `<tool_call>` tag; or truncated output), flag it as `label_definition_issue` / `parser_false_call` and escalate rather than silently redefining the label.

- **`relevance_output_incomplete` rows (3 sampled):** `label_correct`/`loss` are intentionally missing because the output could not be decoded safely. Do not treat missing as correct or incorrect. Record `current_label_verified=not_applicable`, assess raw completeness/truncation, and recommend `leave_missing` unless a documented policy justifies a label (then explain).
- **`live_irrelevance_67-2-55` special case:** raw response contains only a fenced JSON example with no `<tool_call>` tag; the parser extracted a call. Decide whether this is a false call (`parser_false_call` / potential label correction) and document the evidence.

### 3.3 Not in this sample

EXECUTION (240 rows) and SQL (100 rows) have **pending evaluators and no labels**; they are excluded from the AST/relevance manual sample. Do not fabricate labels for them.

## 4. Error categories (use exactly one per disagreed row)

`name_error`, `argument_key_error`, `argument_value_error`, `argument_type_error`, `call_count_error`, `wrong_call`, `malformed_json`, `truncated_generation`, `incomplete_generation`, `fenced_json_false_call`, `parser_missed_call`, `parser_alias_or_leniency`, `label_definition_issue`, `pending_evaluator`, `other`.

## 5. Column dictionary — human-filled columns (all initially blank)

| Column | Allowed values / format | Meaning |
|---|---|---|
| `reviewer_id` | free text initials/name | Who reviewed |
| `review_date` | `YYYY-MM-DD` | Review date |
| `review_status` | `complete` / `needs_discussion` / `blocked` | Row review state |
| `question_understandable_complete` | `yes` / `no` / `unsure` | User request is clear and self-contained with provided context |
| `tools_sufficient_valid_schema` | `yes` / `no` / `unsure` | Offered tools cover the request and schemas are valid |
| `response_truncated_or_malformed` | `yes` / `no` / `unsure` | Raw generation is truncated, unclosed, malformed, or hallucinated continuation |
| `parsed_calls_correct` | `yes` / `no` / `unsure` | `parsed_calls_json` faithfully reflects intended tool-call blocks in `raw_response` |
| `current_label_verified` | `yes` / `no` / `unverifiable` / `not_applicable` | Does current `label_correct`/`loss` match your independent judgment? (`not_applicable` if missing/pending) |
| `recommended_label_correct` | `1` / `0` / `leave_missing` | Your recommended label (or leave missing for incomplete/pending) |
| `recommended_loss` | `1` / `0` / `leave_missing` | 1 − recommended_label_correct; blank/leave_missing if unverifiable |
| `error_category` | controlled list from Section 4 | Primary disagreement category |
| `confidence_1_to_5` | 1–5 integer | Reviewer confidence |
| `requires_senior_adjudication` | `yes` / `no` | Escalate ambiguous/high-impact disagreements |
| `reviewer_notes` | free text | Reasoning, edge cases, assumptions |
| `evidence_for_correction` | free text quote | Exact quote/field supporting any recommended change |

## 6. Quality control and escalation

- **Never edit raw files** under `data/raw/`. Corrections are written only in the human columns of the sample or in a new versioned correction file agreed with the project owner.
- **Missing labels** (`label_correct`/`loss` NaN for 43 relevance incomplete and pending EXECUTION/SQL) are not correct and not incorrect; they remain missing unless an evaluator produces a label. Do not fill them with 0/1 by assumption.
- **Two-reviewer check:** have a second reviewer independently review at least the 5 forced priority rows plus all rows with `priority_case=True` and any row where `requires_senior_adjudication=yes`; compare and resolve disagreements via senior adjudication, documented in `reviewer_notes`.
- **Escalate** whenever (a) official checker result is disputed, (b) parser behavior looks inconsistent, (c) label definition itself appears wrong, or (d) evidence is incomplete.
- **Stop rule:** if >15 of the first 50 rows have disagreements or ambiguous evidence, stop and review the labeling protocol with the project owner before proceeding.

## 7. Sampling and completion checklist

- [ ] Confirm 100 rows and blank human columns before starting (`data/processed/manual_label_audit_100.csv`).
- [ ] Review all 100 rows; fill every human column for completed rows; record `review_status` honestly.
- [ ] Re-verify the 5 priority rows with a second reviewer.
- [ ] Summarise counts: verified yes/no/unverifiable by stratum, disagreement categories, agreement rate with 95% Wilson CI (n=100 → max ±~10%).
- [ ] Do not report sample agreement as 'all labels correct'; report exact counts and sample limitations.
- [ ] Return completed CSV plus a short memo listing every recommended correction with sample ID, evidence, and whether the correction is automated-safe or needs adjudication.

## 8. Time estimate and scope limits

Estimated effort: **8–13 hours** at 5–8 minutes per record (AST official rows) and 3–5 minutes for relevance/guard rows. This sample audits 100 of 3,975 master rows (2.5%): 85/2,500 AST rows (3.4%) and 15/1,135 relevance rows (1.3%). It cannot by itself prove all labels correct; it provides a structured, reproducible check focused on AST and known edge cases.
