# V3 Complete Feature Verification (All 18 Configuration C Features)

**Date:** 2026-12-30  
**Status:** `COMPLETE` — all 18/18 feature definitions are verified and carry `COMPLETE` extraction status.  
**Status vocabulary:** `COMPLETE`, `PARTIAL`, `BLOCKED`, `DEFERRED`, `FAILED`, `NOT_APPLICABLE`.

## 1. Verification basis

| Item | Value |
|---|---|
| Raw master (read-only) | `data/raw/BFCL_ML_Project_V5_2/BFCL_Qwen25_V5_2_ALL_3975_COMPLETE.csv` |
| Rows / SHA-256 | `3,975` / `46d460291bf7ed0a655a535ff453d88126003ecfe25add6e6764134b96969483` |
| Recovered V5.2 feature-generation notebook | `C:\Users\User\Downloads\BFCL_Qwen25_V5_2_COMPLETE_3975_T4.ipynb` (external provenance; `130,471` bytes; SHA-256 `e8779db36452ad76038f06ba80ac0eac5526495727d2ac177fac50f9407fe68c`) |
| Extractor | `src/slm_toolgate/features/extractor.py` |
| Offline embedder | `src/slm_toolgate/features/embeddings.py`; `sentence-transformers/all-MiniLM-L6-v2` revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`, `local_files_only=True` |
| Verification script | `scripts/verify_v3_features.py --cosine-limit 0` (read-only over the raw master) |
| Verification output | `results/v3/feature_verification/feature_verification_summary.json` |
| Frozen feature order | Exact `gate.gate_config.FEATURE_NAMES` order; 18 unique names |
| Feature statuses | All 18 `COMPLETE`; `FeatureExtractionResult.approximations == ()` |

The original V5.2 feature-generation notebook was recovered on 2026-12-30.
Its exact definitions for `arg_grounding_frac`, `query_tool_cosine`, schema
normalization, query formatting, and scalar-leaf handling are now implemented
in the extractor. No `PARTIAL` reconstruction statuses remain.

## 2. Exact recovered formulas for the two formerly approximate features

### `arg_grounding_frac` (exact V5.2 schema-features predicate)

- Decode frozen `question_json`; `format_bfcl_messages` preserves message list
  shapes; `query_text` joins only `role == "user"` message contents with
  newlines.
- Normalize offered tools with `normalize_tools_schema(..., normalize_types=True)`
  (type aliases mapped to JSON-schema types; `any` type removed).
- For each parsed call, resolve the matching tool schema. For each argument
  key/value, take the property description plus enum values as
  `context_norm`; flatten argument values recursively into scalar leaves
  (`dict`/`list` values traversed).
- A leaf is ignored when it is `None`, a `bool`, or normalizes to empty text.
  For each eligible leaf:
  - numeric leaf: grounded when the exact float appears among numbers extracted
    from the query text (`-?\d+(?:,\d{3})*(?:\.\d+)?`) OR its normalized text
    appears as a space-delimited substring in `query_norm + context_norm`;
  - text leaf: grounded when the full normalized text appears as a
    space-delimited substring in `query_norm + context_norm`, OR at least 50%
    of its normalized tokens appear in the union of query words and context
    words.
- Result = grounded eligible leaves / total eligible leaves. Returns `None`
  when no parsed calls exist; returns `1.0` when calls exist but no scalar leaf
  is eligible (the notebook's documented empty-denominator convention).

### `query_tool_cosine` (exact V5.2 `add_query_tool_cosine`)

- Build one `(query, tool_document)` pair per parsed call whose tool name matches
  an offered tool:
  - query = user-only `query_text` (joined contents of `role == "user"` messages);
  - tool document = space-joined normalized schema fields `name`, `description`,
    then for each property: `key`, `description`, `type` (from
    `normalize_tools_schema(..., normalize_types=True)` / `_v52_extract_tool_map`).
- Embed all query/document texts with the pinned local MiniLM backbone
  (`AutoTokenizer.from_pretrained` + `AutoModel.from_pretrained`,
  `local_files_only=True`), padding/truncation to `max_length=256`,
  attention-masked mean pooling, and L2 normalization.
- For each pair compute the dot product; return the mean over pairs. Returns
  `None` when there are no calls, no call matches a tool with a non-empty
  document, or the local embedder is unavailable.

## 3. Measured full-row verification results

### Recomputed against frozen raw-master columns

| Feature(s) | Rows compared | Matches | Mismatches | MAE | Max abs error | Tolerance |
|---|---:|---:|---:|---:|---:|---:|
| `num_available_tools`, `num_pred_calls` | 3,975 | 3,975 | 0 | 0.0 | 0.0 | `1e-12` |
| `name_in_schema_frac` | 3,175 | 3,175 | 0 | 0.0 | 0.0 | `1e-12` |
| `required_coverage` | 3,175 | 3,175 | 0 | `3.50e-20` | `5.55e-17` | `1e-12` |
| `unknown_param_frac` | 3,175 | 3,175 | 0 | `4.15e-20` | `5.55e-17` | `1e-12` |
| `schema_complexity` | 3,134 | 3,134 | 0 | `1.56e-16` | `8.88e-16` | `1e-12` |
| `argument_count_ratio` | 3,134 | 3,134 | 0 | `5.71e-19` | `1.11e-16` | `1e-12` |
| `arg_grounding_frac` | 3,175 present (of 3,975) | 3,175 | 0 | `3.41e-19` | `1.11e-16` | `1e-12` |
| `query_tool_cosine` | 3,134 present (of 3,975) | 3,134 | 0 | `8.05e-8` | `5.30e-7` | `1e-6` |

- `arg_grounding_frac` missing-pattern check across all `3,975` rows:
  `missing_pattern_mismatches = 0` (`3,175` present, `800` absent).
- `query_tool_cosine` missing-pattern check across all `3,975` rows:
  `missing_pattern_mismatches = 0` (`3,134` present, `841` absent).
- `query_tool_cosine` full-row local CPU evaluation took `217.569 s`; its
  `1e-6` tolerance reflects float32 matrix-operation ordering differences
  between the original Tesla T4 run and local CPU inference. Only `23/3,134`
  rows are strictly `< 1e-9` exact; all `3,134/3,134` are within `1e-6`, with
  maximum absolute difference `5.297766982881313e-7`.

### Recorded-value pass-through identity replay

- `3,975` rows × `18` features = `71,550` cell checks; `0` mismatches;
  `feature_order_exact = true`.
- This verifies the exact-order pass-through identity for frozen recorded
  values when `prefer_recorded_values=True`; it is **not** an independent
  recomputation of token aggregates.

### Token/metadata fields

- `prompt_token_len` and `gen_token_len` are exact generation metadata fields
  (non-missing `3,975/3,975`; live paths take trace metadata verbatim).
- Seven token aggregates (`mean_log_prob`, `min_token_prob`, `mean_entropy`,
  `max_entropy`, `mean_margin`, `name_mean_log_prob`, `args_mean_log_prob`) are
  exact aggregates of real per-token trace statistics; the frozen raw master
  stores only final aggregates, not per-token traces, so independent row-level
  recomputation from that CSV is impossible. Coverage checks (`3,975/3,975`
  for the first five; `3,180/3,975` for name/args with matching `795` missing)
  and synthetic-trace contract tests verify their definitions. They are never
  fabricated when a live trace is absent.

## 4. All 18 statuses

| # | Feature | Status | Evidence summary |
|---|---|---|---|
| 1 | `prompt_token_len` | `COMPLETE` | Metadata field; 3,975/3,975 present; trace contract tests |
| 2 | `gen_token_len` | `COMPLETE` | Metadata field; 3,975/3,975 present; trace contract tests |
| 3 | `num_available_tools` | `COMPLETE` | 3,975/3,975 exact |
| 4 | `num_pred_calls` | `COMPLETE` | 3,975/3,975 exact |
| 5 | `mean_log_prob` | `COMPLETE` | Exact trace aggregate; 3,975/3,975 coverage; contract tests |
| 6 | `min_token_prob` | `COMPLETE` | Exact trace aggregate; 3,975/3,975 coverage; contract tests |
| 7 | `mean_entropy` | `COMPLETE` | Exact trace aggregate; 3,975/3,975 coverage; contract tests |
| 8 | `max_entropy` | `COMPLETE` | Exact trace aggregate; 3,975/3,975 coverage; contract tests |
| 9 | `mean_margin` | `COMPLETE` | Exact trace aggregate; 3,975/3,975 coverage; contract tests |
| 10 | `name_mean_log_prob` | `COMPLETE` | Exact trace aggregate; 3,180 present / 795 absent; contract tests |
| 11 | `args_mean_log_prob` | `COMPLETE` | Exact trace aggregate; 3,180 present / 795 absent; contract tests |
| 12 | `name_in_schema_frac` | `COMPLETE` | Frozen schema definition; 3,175/3,175 exact |
| 13 | `required_coverage` | `COMPLETE` | Frozen schema definition; 3,175/3,175 within `1e-12` |
| 14 | `unknown_param_frac` | `COMPLETE` | Frozen schema definition; 3,175/3,175 within `1e-12` |
| 15 | `arg_grounding_frac` | `COMPLETE` | Recovered exact V5.2 predicate; 3,175/3,175 present exact; 0 missing-pattern mismatches |
| 16 | `schema_complexity` | `COMPLETE` | 3,134/3,134 within `1e-12` |
| 17 | `argument_count_ratio` | `COMPLETE` | 3,134/3,134 within `1e-12` |
| 18 | `query_tool_cosine` | `COMPLETE` | Recovered exact V5.2 formula; 3,134/3,134 within `1e-6`; 0 missing-pattern mismatches |

**Feature status summary:** `COMPLETE` 18, `PARTIAL` 0, `BLOCKED` 0,
`DEFERRED` 0, `FAILED` 0, `NOT_APPLICABLE` 0.

## 5. Fail-closed behavior and preservation

- `ProductionInferenceService._evaluate_features` still requires every frozen
  feature name to carry extraction status `COMPLETE` before calling the frozen
  `RiskGate`. Any non-`COMPLETE` status (tested by injecting
  `query_tool_cosine=PARTIAL`) returns `BLOCKED` with
  `partial_or_unverified_features_blocked`, no decision/probability, no
  monitoring event, and no tool execution.
- Live traced requests whose extraction supplies all 18 `COMPLETE` features now
  complete through the frozen gate; missing token statistics still block
  (`missing_required_features`), and a request without a trace blocks with
  `missing_generation_trace`.
- No frozen dataset, split, label, model, calibrator, threshold, config, or
  Phase 1–4 output was modified; the feature schema and frozen gate constants
  are unchanged.
- The recovered notebook is external provenance recorded in
  `reports/v3/DATA_AND_MODEL_PROVENANCE.md`; only clean implementation code and
  verification logic were added to the repository.

## 6. Conclusion

All 18 Configuration C feature definitions are now **`COMPLETE`** under the
six-status vocabulary, with full-row evidence for every deterministically
recomputable feature and explicit documentation of the trace-aggregate
verification boundary. This is an exact-extractor verification result; it does
**not** claim live Qwen model inference (see
`reports/v3/QWEN_RUNTIME_VERIFICATION.md`).
