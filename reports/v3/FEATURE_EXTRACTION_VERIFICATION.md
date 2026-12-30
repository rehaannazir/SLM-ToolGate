# V3 Feature Extraction Verification (All 18 Features)

**Date:** 2026-12-30  
**Scope:** Exact formula, inputs, source, missing behavior, identity handling, and measured verification for every Configuration C feature.  
**Status vocabulary:** `COMPLETE`, `PARTIAL`, `BLOCKED`, `DEFERRED`, `FAILED`, `NOT_APPLICABLE`.

## 1. Verification basis and commands

- **Raw master (read-only):** `data/raw/BFCL_ML_Project_V5_2/BFCL_Qwen25_V5_2_ALL_3975_COMPLETE.csv`
  - Rows: `3,975`
  - SHA-256: `46d460291bf7ed0a655a535ff453d88126003ecfe25add6e6764134b96969483`
- **Extractor source:** `src/slm_toolgate/features/extractor.py`,
  `src/slm_toolgate/features/embeddings.py`; schema-alignment function is the
  frozen `phase5_common.compute_schema_features` (`src/phase5_common.py`).
- **Offline embedder:** `sentence-transformers/all-MiniLM-L6-v2` at revision
  `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`, `local_files_only=True`.
- **Verification script:** `scripts/verify_v3_features.py --cosine-limit 0`
  (read-only over the frozen raw master; writes only
  `results/v3/feature_verification/feature_verification_summary.json`).
- **Frozen feature order:** exact `gate.gate_config.FEATURE_NAMES` order with 18
  unique names. `extract_feature_vector` always returns the ordered mapping.
- **Recorded-value identity replay:** `3,975` rows × `18` cells = `71,550`
  cell checks, `0` mismatches, `feature_order_exact = true`. This verifies the
  pass-through identity for frozen recorded values when
  `prefer_recorded_values=True`; it is not an independent recomputation of
  token aggregates.
- **Live-path statuses:** 16 features `COMPLETE`; `arg_grounding_frac` and
  `query_tool_cosine` are `PARTIAL`. Live extraction fails closed before the
  frozen `RiskGate` whenever any of the 18 statuses is not `COMPLETE`
  (`partial_or_unverified_features_blocked` in
  `ProductionInferenceService._evaluate_features`). The precomputed frozen
  feature-vector replay path does not use the approximate extractors.

## 2. All 18 features: formula, inputs, missing behavior, verification, status

| # | Feature | Formula / extraction definition | Inputs / source | Missing behavior | Measured verification | Status |
|---|---|---|---|---|---|---|
| 1 | `prompt_token_len` | `int(record["prompt_token_len"])` when present, else `int(trace.prompt_token_len)`; adapter sets it to the tokenizer-encoded chat-prompt `input_ids.shape[-1]`. | Live: `GenerationTrace.prompt_token_len` from `LocalHFAdapter.generate`; recorded: raw master field. | Live request without a trace is blocked before gate (`missing_generation_trace`); the raw extractor falls back to `0` only in the non-service default trace construction. Never synthesized from token content. | Raw master non-missing `3,975/3,975` (min `173`, max `6120`); identity replay exact; contract tests on synthetic traces. | `COMPLETE` |
| 2 | `gen_token_len` | `int(record["gen_token_len"])` when present, else `trace.gen_token_len`, else number of token steps when trace steps exist; adapter sets number of decoded generated tokens. | Live: `GenerationTrace.gen_token_len` / `len(token_steps)`; recorded: raw master field. | `None` when no recorded value and no trace steps/length; live service blocks missing trace; not invented. | Raw master non-missing `3,975/3,975` (min `7`, max `1024`); identity replay exact. | `COMPLETE` |
| 3 | `num_available_tools` | `len(tools)` after parsing offered `tools_json` / `tools` list. | Structured offered tool list; frozen `tools_json`. | Non-list/missing input parses to `[]` → `0`; raw recorded value used when `prefer_recorded_values=True`. | Recomputed on all `3,975/3,975` rows: `3,975` exact, `0` mismatches, MAE `0.0`. | `COMPLETE` |
| 4 | `num_pred_calls` | `len(calls)` after parsing `parsed_calls_json` / `parsed_calls` list. | Structured predicted call list; frozen `parsed_calls_json`. | Non-list/missing input parses to `[]` → `0`; no calls invented. | Recomputed on all `3,975/3,975` rows: `3,975` exact, `0` mismatches, MAE `0.0`. | `COMPLETE` |
| 5 | `mean_log_prob` | `mean(log_prob)` over real generated token steps (natural-log token probability). | `GenerationTrace.token_steps[i].log_prob` from live model logits (`log_softmax`). | `None` when no token steps; never back-filled from recorded CSV during live extraction (warning emitted if trace lacks it). | Raw master non-missing `3,975/3,975` (min `-0.6254619530361255`, max `-3.140797062895853e-05`); per-token traces are not stored in raw master so row-level recomputation is impossible; synthetic-trace contract tests pass. | `COMPLETE` |
| 6 | `min_token_prob` | `exp(min(log_prob))` over real generated token steps. | `GenerationTrace.token_steps[i].log_prob`. | `None` when no token steps; never fabricated. | Raw master non-missing `3,975/3,975` (min `0.0367010556350666`, max `0.9991003032385184`); contract tests pass. | `COMPLETE` |
| 7 | `mean_entropy` | `mean(entropy)` over token steps carrying real predictive entropy. | `TokenStep.entropy` computed from full per-step logit distribution. | `None` when no step carries entropy; not synthesized. | Raw master non-missing `3,975/3,975` (min `0.0004260422864003`, max `1.5610633384546009`); contract tests pass. | `COMPLETE` |
| 8 | `max_entropy` | `max(entropy)` over token steps carrying real predictive entropy. | `TokenStep.entropy`. | `None` when no step carries entropy. | Raw master non-missing `3,975/3,975` (min `0.0112384036183357`, max `7.23067569732666`); contract tests pass. | `COMPLETE` |
| 9 | `mean_margin` | `mean(margin)` over token steps carrying real top-1/top-2 log-probability margin. | `TokenStep.margin`. | `None` when no step carries margin. | Raw master non-missing `3,975/3,975` (min `0.4423188275310414`, max `0.9999620742993812`); contract tests pass. | `COMPLETE` |
| 10 | `name_mean_log_prob` | `mean(log_prob)` over token steps annotated `kind == "name"`. | `TokenStep.kind` from decoded character-span annotation in `LocalHFAdapter` (approximate annotation metadata, not benchmark truth). | `None` when no `name`-annotated steps (e.g. no parsed call/tool name). | Raw master non-missing `3,180/3,975`, missing `795` (min `-0.9126002689202628`, max `0.0`); missingness matches absent-span rows; contract tests pass. | `COMPLETE` |
| 11 | `args_mean_log_prob` | `mean(log_prob)` over token steps annotated `kind == "args"`. | `TokenStep.kind` from decoded character-span annotation. | `None` when no `args`-annotated steps. | Raw master non-missing `3,180/3,975`, missing `795` (min `-0.2953090450445177`, max `-2.9802318390892424e-08`); contract tests pass. | `COMPLETE` |
| 12 | `name_in_schema_frac` | `n_name_hits / n_calls`, where a call is a hit when `str(call.name)` is a key in `{str(tool.name): tool.parameters}`; returns `0.0` when `calls` is empty. | Frozen `phase5_common.compute_schema_features(calls, tools)`. | No separate missing convention: empty calls → `0.0`; non-mapping call still counts in `n_calls`. | Recomputed on all `3,175/3,175` non-missing raw rows: `3,175` exact, `0` mismatches, MAE `0.0`. | `COMPLETE` |
| 13 | `required_coverage` | For each call: if name in schema, `#(required keys present in parsed args) / len(required)` when `required` non-empty else `1.0`; if name not in schema → `0.0`. Feature is mean over calls (`0.0` if none). Args string is JSON-parsed; non-mapping args treated as `{}`. | Frozen `phase5_common.compute_schema_features`. | Empty calls → `0.0`; invalid JSON argument string → treated as `{}`; no invented keys. | Recomputed on `3,175/3,175` rows: `3,175` exact, `0` mismatches, MAE `3.4967654318902567e-20`, max abs error `5.551115123125783e-17` (floating round-off only). | `COMPLETE` |
| 14 | `unknown_param_frac` | For each call: if name in schema, `#(arg keys not in schema properties) / len(args)` when `len(args) > 0` else `0.0`; if name not in schema → `1.0`. Feature is mean over calls (`0.0` if none). | Frozen `phase5_common.compute_schema_features`. | Empty calls → `0.0`; invalid JSON arguments → `{}` → `0.0` for matched call. | Recomputed on `3,175/3,175` rows: `3,175` exact, `0` mismatches, MAE `4.15240895036968e-20`, max abs error `5.551115123125783e-17`. | `COMPLETE` |
| 15 | `arg_grounding_frac` | Flatten scalar leaves of arguments across all calls (recursive dict/list values; exclude `None` and booleans; keep leaves containing alphanumeric text). If no eligible leaves → `None`. Context = `question_text(question)` (all message contents joined) + `_tool_schema_text(tool)` for matched tools. A leaf is grounded if: (a) lowercase string is a substring of lowercase context; OR (b) numeric value (full-string parse, or bool excluded) matches any context number within `1e-9` or relative ratio within `1e-4`; OR (c) all non-stopword alphanumeric tokens of the leaf (lowercased letters or decimal numbers, after thousands-separator normalization) appear in the context token set (leaf tokens non-empty). Output = `grounded / eligible_leaves`. | Calls arguments, offered tools, question text; deterministic heuristic (`compute_arg_grounding_frac`). | `None` when no eligible values; with `prefer_recorded_values=False` and no match context varies; live path blocked by `PARTIAL` status anyway. | Recomputed on `3,175` non-missing rows: **`2,704` exact (`0.8516535433070866`), `471` mismatches**; `43` missing predictions all on target `1.0`; MAE `0.060967876160477406`; p95 abs error `0.5`; max abs error `1.0`. | `PARTIAL` |
| 16 | `schema_complexity` | Over matched tools (one per call whose name is in schema): `score = 1 + props + 2*required + enum + maxdepth`; `props` counts property keys at all nested levels, `required` counts required entries, `enum` counts enum list entries, `maxdepth` is maximum nesting depth from properties/items/anyOf/oneOf/allOf (root depth `0`); feature = mean `ln(max(score, 1))`; `None` if no matched tool. | Frozen `structured` computation on parsed calls/tools (`compute_schema_complexity`, `_schema_score`). | `None` when no predicted call name matches an offered tool. | Recomputed on all `3,134/3,134` non-missing raw rows: `3,134` exact, `0` mismatches, MAE `1.5615389574178972e-16`, max abs error `8.881784197001252e-16`. | `COMPLETE` |
| 17 | `argument_count_ratio` | Over matched calls (name in schema): `len(arguments) / len(parameters.properties)` when property count `> 0` else `0.0`; feature = mean ratio over matched calls; `None` if no matched calls. Arguments string JSON-parsed when needed. | Parsed calls/tools (`compute_argument_count_ratio`). | `None` when no predicted call matches an offered tool. | Recomputed on all `3,134/3,134` non-missing raw rows: `3,134` exact, `0` mismatches, MAE `5.712299384837476e-19`, max abs error `1.1102230246251565e-16`. | `COMPLETE` |
| 18 | `query_tool_cosine` | Matched tools = offered tool dicts for calls whose name matches. If none → `None`. Query text = `question_text(question)` (all message contents joined). Tool texts = `json.dumps(dict(tool), ensure_ascii=False)` per matched tool. Embed query and tool texts with offline normalized MiniLM embeddings; feature = mean cosine `dot(q, t) / (||q|| ||t||)` over tools with non-zero norms; `None` if embedder unavailable or query norm `<= 0`. | Question JSON, offered tools, calls; local `sentence-transformers/all-MiniLM-L6-v2@1110a243fdf4706b3f48f1d95db1a4f5529b4d41` (`MiniLMEmbedder`, `local_files_only=True`). | `None` when no call matches a tool, query has zero norm, or local embedder unavailable; live path blocked by `PARTIAL` status anyway. | Recomputed on **all `3,134/3,134` non-missing rows** (full run, `294.684 s`): **`0` exact matches, `3,134` mismatches, exact rate `0.0`**; MAE `0.11756849045961332`; p95 abs error `0.26150315919141226`; max abs error `0.446000198157381`; `0` missing predictions. | `PARTIAL` |

## 3. Why the two partial features remain partial

- **Original feature-generation source absent.** The repository does not contain
  the exact original feature-generation script/recipe that produced the frozen
  raw-master columns for `arg_grounding_frac` and `query_tool_cosine`.
- **`arg_grounding_frac`:** the eligible-leaf denominator matches the frozen
  convention (`43` no-eligible-value rows all have frozen target `1.0`), but the
  grounding predicate is a heuristic. Best measured agreement is `2,704/3,175`
  exact with `471` mismatches (`MAE 0.060968`, p95 `0.5`, max `1.0`). The
  alternative candidate tested earlier was worse (`2,549/3,175`), so the current
  documented heuristic was retained and explicitly marked `PARTIAL`.
- **`query_tool_cosine`:** independent full-row recomputation using the
  documented formula (`question_text` vs JSON-serialized matched tool, mean
  normalized local MiniLM cosine) matches `0/3,134` frozen values exactly
  (`MAE 0.117568`, p95 `0.261503`, max `0.446000`). This proves the original
  text serialization/pooling recipe differed; the reconstruction is a
  documented approximation only.
- **Fail-closed enforcement (Phase 2 critical rule):** `ProductionInferenceService`
  computes all 18 features for diagnostics, returns the per-feature statuses,
  and blocks frozen `RiskGate` evaluation whenever any feature status is not
  `COMPLETE`. In live extraction this currently returns `BLOCKED` with
  `partial_or_unverified_features_blocked: arg_grounding_frac=PARTIAL,
  query_tool_cosine=PARTIAL; ...`, with `decision`, raw probability, and
  calibrated probability left `None`, no monitoring event, and no execution.
  Approximate feature values are therefore never silently scored by the frozen
  model/calibrator/CRC policy.
- **Frozen model/calibrator/CRC unchanged:** the two partial features are
  approved structural-missing features in the frozen pipeline
  (`schema_complexity`, `argument_count_ratio`, `query_tool_cosine`), but no
  frozen code, config, model, calibrator, threshold, split, or label was changed
  to accommodate the reconstruction.

## 4. Test and artifact evidence

- `scripts/verify_v3_features.py --cosine-limit 0` completed over all 3,975 raw
  rows and wrote `results/v3/feature_verification/feature_verification_summary.json`
  (`results/` remains gitignored).
- Focused pytest run: `tests/test_v3_production_service.py`,
  `tests/test_v3_execution.py`, `tests/test_v3_research_and_features.py`
  → `32 passed`.
- Full-suite and integrated validation counts are recorded in
  `reports/FINAL_V3_EXECUTION_REPORT.md`.

## 5. Status summary

| Status | Count | Features |
|---|---:|---|
| `COMPLETE` | 16 | `prompt_token_len`, `gen_token_len`, `num_available_tools`, `num_pred_calls`, `mean_log_prob`, `min_token_prob`, `mean_entropy`, `max_entropy`, `mean_margin`, `name_mean_log_prob`, `args_mean_log_prob`, `name_in_schema_frac`, `required_coverage`, `unknown_param_frac`, `schema_complexity`, `argument_count_ratio` |
| `PARTIAL` | 2 | `arg_grounding_frac`, `query_tool_cosine` |
| `BLOCKED` | 0 | — |
| `DEFERRED` | 0 | — |
| `FAILED` | 0 | — |
| `NOT_APPLICABLE` | 0 | — |

**Overall exact 18-feature live extraction:** `PARTIAL` (16/18 exact; two
approximations fail closed from the frozen gate). **Exact recovery of the two
partial features:** `BLOCKED` pending the original feature-generation source
or an authorized, independently verified specification.
