# V3 Adjudication Rubric

This rubric is for newly collected V3 human annotations. It does not modify
or replace frozen benchmark labels (`y_loss`, AST-derived labels, or Phase 1-4
labels).

## Criteria

| Criterion | Field | Pass condition | Failure examples |
|---|---|---|---|
| Tool-name validity | `schema_name_correct` | Every predicted call name exists in the offered tool schema. | Hallucinated tool, misspelled function name, call with no matching schema. |
| Argument grounding | `arguments_grounded` | Argument values are supported by the user request or offered schema descriptions/options. | Invented IDs, dates, or quantities not present or entailed by the request. |
| Executability | `is_executable` | Calls satisfy required names, types, and required parameters against the schema. | Missing required parameter, wrong argument type, malformed JSON arguments. |
| Overall correctness | `overall_label` | `CORRECT` only when the call(s) validly satisfy the request; `INCORRECT` when a material criterion fails; `UNCERTAIN`/`ABSTAIN` as defined in instructions. | — |

## Confidence scale

- `0.90-1.00`: unambiguous under the available context.
- `0.70-0.89`: likely judgment with minor ambiguity.
- `0.50-0.69`: substantial ambiguity.
- `< 0.50`: low confidence; prefer `UNCERTAIN` or `ABSTAIN`.

## Non-goals and safeguards

- Do not infer ground truth from frozen `y_loss` or model risk scores.
- Do not fabricate reviewer IDs, labels, or confidence values.
- Do not place raw benchmark data, secrets, or personal data in labels/notes
  without authorization and a completed licensing review.
