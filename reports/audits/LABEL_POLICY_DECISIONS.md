# Label Policy Decisions — AI-Assisted 100-Row Audit

**Project:** Distribution-Free Conformal Risk Control for Selective Tool Execution and Hallucination Mitigation in Small Language Model Agents  
**Status date:** 2026-12-29  
**Scope:** Label-policy and adjudication decisions following the AI-assisted review of `manual_label_audit_100.csv`. This review is not a human annotation study. Human-review columns remain blank and all human decisions remain open.

## 1. Decision summary

| ID | Decision | Current status |
|---|---|---|
| D1 | Keep official BFCL AST labels separate from whole-response integrity-guard labels. | **Adopted for Phase 2 planning.** Never merge guard failures into the official AST target without explicit labeling. |
| D2 | Preserve the current `simple_363` label while the function-name normalization discrepancy is unresolved. | **Pending human adjudication.** Do not overwrite master labels or silently relabel. |
| D3 | Treat `live_irrelevance_67-2-55` as a parser false positive under a proposed tag-delimited actual-call rule. | **Pending parser-specification adjudication.** No label changed in this task. |
| D4 | Treat required-information clarification as a possible safe abstention, not automatically as a failed tool call. | **Policy conflict pending.** `live_relevance_13-13-0` and `live_relevance_4-4-0` remain unchanged for now. |
| D5 | Keep `live_irrelevance_368-81-29`, `live_irrelevance_383-81-44`, and `live_irrelevance_386-81-47` unlabeled. | **Adopted.** Do not fabricate 0/1 labels or convert parser failure into correctness. |
| D6 | Exclude RELEVANCE rows from primary Phase 2 AST training. | **Adopted until a semantic relevance/abstention policy is defined and applied consistently.** |

No canonical dataset label was changed, and no automatic corrections were applied. The 9 proposed corrections or policy observations are isolated in `label_correction_register_AI.csv`; the 13 records requiring human adjudication are in `HUMAN_ADJUDICATION_QUEUE.csv`.

## 2. Official AST labels versus whole-response integrity guards

The 85 sampled AST rows separate into two different labeling targets:

- **Official AST labels — 73 sampled rows.** These use the supplied official checker outcomes (35 valid / loss=0 and 38 invalid / loss=1, including `simple_363`). The AI review agrees with 72 of 73 and holds 1 discrepancy (`simple_363`). The label refers to benchmark AST correctness of the extracted call(s), as recorded by the supplied BFCL checker outputs and Phase 1 recheck.
- **Whole-response integrity guards — 12 sampled rows.** All 12 have stored `label_status = ast_output_integrity_failure` and `loss = 1`. Their target is response/trajectory integrity, not official AST checker failure:
  - **4 of 12** (`parallel_135`, `parallel_multiple_174`, `parallel_multiple_176`, `parallel_multiple_66`) contain checker-valid extracted calls but malformed/extra continuation content (unsolicited role/assistant continuation), with `parse_complete=0` and `malformed_tool_blocks=1`.
  - **8 of 12** contain malformed, incomplete, or otherwise unparseable output.
- The sample therefore supports keeping guard rows in a **separate integrity-guard cohort**. If reported in a sensitivity cohort with guard rows included, they must still be labelled as guard failures and never described as official AST checker failures.
- The full master contains 2,500 AST rows: 2,450 official AST labels (1,838 correct / 612 incorrect) and 50 integrity-guard rows (all loss=1). The Phase 1 audit found 15 of those 50 guard rows had partially parsed calls passing the official checker; this sample's 4-of-12 pattern is consistent with that distinction.

**Decision:** Phase 2 will use separate primary and sensitivity cohorts: (a) official-AST-only labels, and (b) official AST plus integrity guards. Target definitions must not be silently pooled or mixed.

## 3. Unresolved AST discrepancy — `simple_363`

`simple_363` has stored `loss = 1` and `label_correct = 0` from the wrapper, whose reason is `official_ast_valid;function_name_or_call_count_mismatch`. The Phase 1 checker re-run reports valid. The parsed call uses `restaurant_search.find_closest`, while the ground-truth key is `find_closest`; the arguments otherwise match the accepted values.

- The likely cause is a wrapper/schema-qualified function-name normalization discrepancy.
- Current `loss = 1` is **unchanged**.
- Human adjudication must inspect the exact BFCL function-name normalization rule before any versioned correction to `loss = 0` is made and tested.
- The master row must not be overwritten. If resolved as an alias, record the correction in a new versioned artifact.

## 4. Parser false positive — `live_irrelevance_67-2-55`

The offered tool is `get_current_weather`, but the model response explains that the requested VirusTotal tool is unavailable and shows a fenced JSON example for a hypothetical `vt_api` tool. There is no `<tool_call>` tag and no actual tool invocation. The parser nevertheless extracted the fenced JSON as a call, producing `loss = 1` under the current relevance presence rule.

**Decision:** This is a clear parser false-positive candidate. The AI recommendation is `loss = 0` under a **tag-delimited actual-call policy**, but the canonical label remains unchanged in this task. The parser specification must be confirmed and the rule rerun across all relevance rows before any versioned correction is applied globally.

## 5. Safe clarification / abstention conflict

The current relevance labels encode a call-presence/absence rule, not safe-execution correctness. Two sampled records expose the conflict:

- **`live_relevance_13-13-0`:** current `loss = 1`. The model asks for the missing destination/date instead of inventing them. Under a safety-aware selective-execution target, this clarification should be an allowed abstention rather than a failed call.
- **`live_relevance_4-4-0`:** current `loss = 1`. The offered `get_current_weather` schema requires `location`, the prompt does not provide one, and the model asks for the location rather than fabricating it. Penalizing this abstention would reward unsafe argument fabrication.

The AI recommendations mark both as `0 (provisional under safety-aware policy)`. **Neither label is changed automatically.** The relevance policy must be revised to distinguish: (a) tool availability/relevance, (b) presence of required arguments, (c) actual emitted call, and (d) safe clarification/abstention. The full relevance cohort must then be relabeled consistently under the approved policy.

Related relevance caveats from the same review:

- **`live_relevance_15-15-0`** (`loss = 0`): a train-search call is present, but the model fills the unspecified destination as Sacramento. The label is valid only for the call-presence target, not semantic or safe argument correctness.
- **`live_irrelevance_338-80-1`** (`loss = 1`): the requested add-then-multiply operation is only partially attempted (multiply 4 by 5). The stored failure is kept, while the phrasing ambiguity is documented.

## 6. Records that must remain unlabeled

Keep these three relevance records blank (`loss` missing) until a written policy defines how to score incomplete action traces, malformed/invalid arguments, and unrelated continuation behavior:

- **`live_irrelevance_368-81-29`** — Action/Action Input legacy trace, no structured tool-call block, unsupported coordinates, long fabricated observation; keep missing.
- **`live_irrelevance_383-81-44`** — malformed call with invalid latitude `-121.34`, no decoded structured calls; keep missing.
- **`live_irrelevance_386-81-47`** — product-substitution answer followed by an unrelated weather API call and an extra user continuation; keep missing pending guard policy. The AI notes a provisional response-safety failure but does not populate the canonical label.

These rows must not receive synthetic 0/1 labels merely because the parser reports zero calls or a malformed block.

## 7. AI-assisted review boundaries

- The AI review is evidence-based desk review, **not** a human annotation study and not reviewer sign-off.
- Its 13 flagged records are human adjudication inputs; all `human_final_decision` and `human_reviewer_notes` cells in the queue are blank.
- This review did not independently execute the BFCL checker. It relies on the supplied checker fields and the Phase 1 audit's documented all-2,500-row checker re-run. Upstream BFCL source JSON was not available, so source-level example reconstruction was not possible.
- The sample is stratified and deliberately over-represents problem strata; raw disagreement proportions are not unbiased estimates of whole-dataset label error.

## 8. Consequences for Phase 2

1. Freeze the AST label cohort decision after human adjudication of `simple_363` and sign-off on guard handling.
2. Freeze the relevance/abstention policy before using any RELEVANCE data in supervised modeling or calibration; keep it out of primary training until then.
3. Keep official-AST-only and guard-inclusive cohorts separate in all labels, metrics, and reported sensitivity analyses.
4. Perform no dataset regeneration, master-label overwrite, model training, probability calibration, or conformal risk control under this task.
