# AI-Assisted Independent Review — Manual Label Sample (100 Rows)

**Review date:** 2026-12-29  
**Input:** `manual_label_audit_100.csv`  
**Output status:** AI-assisted review completed; original human-review fields intentionally left blank.  
**Important:** This is not a human annotation study and does not replace reviewer sign-off. It is an independent, evidence-based desk review of the sampled rows using the supplied question, tool schema, ground truth, raw response, parsed calls, checker fields and dataset audit report.

## Executive decision

The sample contains **85 AST** and **15 RELEVANCE** rows. The AST rows split into **73 official checker-labelled records** and **12 separately labelled output-integrity guard records**. The audit does not support blindly changing all labels or training on the sample itself.

- **72 of 73 official AST labels:** AI review agrees with the supplied official checker outcome.
- **1 official AST discrepancy:** `simple_363` should remain unresolved pending function-name normalization adjudication; the checker re-run says valid while the stored wrapper label says incorrect.
- **12 of 12 integrity-guard rows:** loss=1 is defensible for a *whole-response/trajectory integrity* target. Four contain checker-valid extracted calls but append extra malformed role/assistant continuation; eight have malformed/unparseable outputs. These are not official AST checker failures.
- **RELEVANCE labels:** the supplied labels are presence/absence rule labels, not semantic correctness labels. One clear parser false positive (`live_irrelevance_67-2-55`) should be corrected in a versioned register to loss=0 under a tag-delimited actual-call policy. Two additional rows (`live_relevance_13-13-0`, `live_relevance_4-4-0`) expose a policy problem: the model asks for required information rather than inventing tool arguments, but the presence rule penalizes no-call clarification. Do not use these labels as safe-execution correctness without redefining and consistently relabelling the cohort.
- Three incomplete relevance rows remain missing. The review records provisional risk observations but does not populate canonical labels.

## Review breakdown

### AST (85 rows)

The 73 official AST rows use the supplied BFCL checker outputs. Except for `simple_363`, the per-row review agrees with the official valid/invalid result and the visible parsed call / ground-truth comparison. The 38 official failures cover wrong function names or call counts, type/value mismatches, missing or unexpected parameters, and unmatched parallel calls. These are legitimate AST conformance failures under the benchmark's supplied evaluator.

The 12 guard rows are a different target. The complete raw response is the evaluation unit. In four sampled rows, the parsed calls themselves match the AST checker, but the model continues with an unsolicited user/assistant-role sequence or additional generated content. In the other eight, the output contains malformed or incomplete tool-call blocks (including malformed JSON and truncation). They can be loss=1 for response-integrity risk, but must remain labelled as guard failures and be shown separately from official AST failures.

**Special AST case — `simple_363`:** User asks for the closest sushi restaurant with a patio in Boston. The raw/parsed call is `restaurant_search.find_closest` with `Boston, MA`, `Sushi`, and `Patio`. The ground-truth key is `find_closest`. The checker re-run reports valid=1, but the stored row says loss=1 because the wrapper reports a function-name/call-count mismatch. Recommendation: verify exact BFCL schema-qualified name normalization; if these names are aliases under the benchmark policy, correct to loss=0 in a new versioned artifact. Do not silently change the master.

### RELEVANCE (15 rows)

These labels encode a call-presence rule and should not be interpreted as tool-call correctness or safe abstention correctness.

- Four abstention examples with loss=0 have no call and a reasonable reason to abstain / ask clarification given the offered tools.
- Three of the four abstention examples with loss=1 are consistent with an unwanted or incorrect call (`get_closest_prime` for closest integer; `mult` without the requested addition step; `play_song` for playing the Jeopardy game).
- `live_irrelevance_67-2-55` is different: model response states that the requested VirusTotal tool is unavailable and shows a fenced hypothetical `vt_api` JSON example. No `<tool_call>` tag exists. The parser extracts the fenced example as if it were executable. Recommend correction from loss=1 to loss=0 after defining the actual-call delimiter rule and running it across all relevance rows.
- `live_relevance_12-12-0` has a relevant rental-car availability call. `live_relevance_15-15-0` has a train-search call, but the model fills both origin and destination as Sacramento even though no destination was provided. The existing loss=0 is valid only for call-presence, not for argument correctness.
- `live_relevance_13-13-0` and `live_relevance_4-4-0` are policy conflicts. The model asks for a missing destination/date or required weather location instead of fabricating values. The current rule calls these failures because no tool call exists; a safety-aware selective-execution label should treat clarification as an acceptable abstention. Keep canonical labels unchanged until the relevance policy is rewritten and all rows are consistently rescored.
- `live_irrelevance_368-81-29`, `live_irrelevance_383-81-44`, and `live_irrelevance_386-81-47` remain missing. Their output is incomplete, malformed, invalid-argument, or contains unrelated continuation behavior. Do not fabricate 0/1 labels now.

## Recommended correction / adjudication actions

1. **Resolve `simple_363`**: inspect the exact checker name normalization function and tool schema. Apply a versioned label correction only if the official protocol accepts `restaurant_search.find_closest` as the same function as `find_closest`.
2. **Fix parser false positive**: code-fenced explanatory JSON without a `<tool_call>` delimiter must not count as an actual executable call. Re-run parser and relevance labels on the entire dataset, not just this sample.
3. **Redefine relevance labels**: separate (a) requested tool is available/relevant, (b) required arguments are present, (c) actual call emitted, and (d) safe abstention/clarification. A single call-presence bit is insufficient for risk-control training.
4. **Keep AST official labels and integrity guards separate**: report official AST performance on the official subset, and run sensitivity analysis with/without guard rows. Define whether the unit is an individual call or the full response trajectory.
5. **Keep incomplete rows missing** until a written scoring policy resolves output truncation, malformed calls, invalid coordinates, and unrelated continuation.
6. **Do not claim 100-row human validation**: human reviewer fields were not changed; human adjudication remains required for policy exceptions.

## Artifact integrity

- Source CSV was not modified.
- Original human-review columns remain blank in the AI-reviewed copy.
- AI findings are stored in separate `ai_review_*` columns.
- No canonical dataset labels were changed.
- Proposed corrections and policy disputes are isolated in `label_correction_register_AI.csv`.

## Row-level result counts

- AST: CONDITIONAL_AGREE_RECORD_INTEGRITY=4, AGREE_INTEGRITY_FAILURE=8, AGREE_OFFICIAL_AST_VALID=35, AGREE_OFFICIAL_AST_FAILURE=37, HOLD_DISCREPANCY=1
- RELEVANCE: AGREE_RULE_LABEL=6, AGREE_RULE_LABEL_WITH_CAVEAT=1, DISAGREE_PARSER_FALSE_POSITIVE=1, AGREE_CALL_PRESENT_ONLY=1, RULE_LABEL_AGREES_SEMANTIC_CAVEAT=1, POLICY_CONFLICT_SAFE_CLARIFICATION=2, KEEP_MISSING_INCOMPLETE=1, KEEP_MISSING_INVALID_TOOL_ARGS=1, KEEP_MISSING_UNRELATED_CONTINUATION=1

## Limitations

This review does not independently execute BFCL's benchmark package; it relies on the supplied audit report's all-2,500-row official checker re-run and the checker outcome/error fields present in the sample. I did inspect the sampled row content and compare visible tool-call arguments with the supplied ground-truth alternatives. Upstream BFCL source JSON was not included among the current files, so source-level re-creation of the benchmark examples was not possible here. The stratified sample deliberately over-represents problem strata; its raw disagreement proportions are not unbiased estimates of whole-dataset label error.
