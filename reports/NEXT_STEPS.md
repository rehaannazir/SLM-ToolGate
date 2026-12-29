# Phase 2 Next Steps — Exact Actions

**Readiness decision from Phase 1:** `B CONDITIONALLY READY — SPECIFIC CORRECTIONS REQUIRED`

Phase 1 is an audit only: no model was trained, no Platt/isotonic calibration or CRC was implemented, Qwen was not run or changed, original data were not deleted or overwritten, and no manual review results or labels were fabricated. Latest automated tests: exit_code=0; 10 passed in 3.30s (`results/pytest_results.txt`).

## 0. Do not start model training until the Phase 2 entry gate passes

- [ ] Project owner reads `reports/DATASET_AUDIT_REPORT.md` and confirms the readiness decision.
- [ ] Human reviewer completes the 100-row sample in `data/processed/manual_label_audit_100.csv` using `reports/MANUAL_AUDIT_GUIDE.md`; all 15 human columns are currently blank.
- [ ] Resolve the 5 forced priority cases first: `simple_363`, `live_multiple_1014-243-0`, `live_irrelevance_67-2-55`, `live_irrelevance_368-81-29`, `live_irrelevance_386-81-47` (see Section 1).

## 1. Human label adjudication (blocking)

1. **Resolve `simple_363` (AST, simple).** Existing `label_correct=0`/`loss=1` conflicts with the supplied official AST checker (`valid=1`); schema function is `restaurant_search.find_closest` while ground truth key is `find_closest`, and the existing wrapper added `function_name_or_call_count_mismatch` without `ast_error_type`. Decide the authoritative label and record the evidence in a new versioned correction register. Do not edit raw files.
2. **Decide the integrity-guard policy for the 50 AST rows with `label_status=ast_output_integrity_failure`.** These are research-defined `loss=1` labels based on malformed/unparsed output, not official AST checker failures. 15 of 50 partial parsed calls pass the official checker in isolation. Review the 12 guard rows included in the manual sample (4 checker-valid + 8 other). Decide whether the primary target keeps guard rows (currently 33 guard rows are in the 2,465-row candidate) or uses official labels only (2,432 rows; 2,431 after resolving `simple_363`).
3. **Resolve `live_irrelevance_67-2-55` (RELEVANCE).** Raw response has only a fenced JSON example and no `<tool_call>` tag, but the parser produced one call and the row is labelled `loss=1`. Decide whether this is a parser false positive that changes the relevance label, or a parser-contract correction. Keep the row; do not silently drop it.
4. **Review the 2 relevance rows with `relevance_output_incomplete` but `parse_complete=1`:** `live_irrelevance_368-81-29` and `live_irrelevance_386-81-47`. Document whether their missing labels should remain missing or receive a rule-defined label after fixing parser/truncation handling.
5. **Review `live_multiple_1014-243-0`** (uses `parameters` key instead of `arguments`; parser silently accepts) and `live_irrelevance_257-56-0` (stray `</tool_call>`), plus any other disagreement found across the 100-row sample. Escalate ambiguous or high-impact rows to senior adjudication and record `error_category`, evidence quotes, reviewer confidence, and second-reviewer status.
6. **Produce a versioned correction register** (for example `data/processed/label_corrections_v2.csv`) listing every accepted correction with ID, old label, new label, evidence, reviewer, date, and whether the change is automated-safe. Never overwrite `data/raw/` files. Keep unresolved rows explicitly unresolved.
7. **Manual sample reporting:** report exact agreement counts and Wilson 95% CIs from the completed 100-row sample; do not describe sample agreement as 'all labels correct' and do not extrapolate the sample error rate as an official BFCL error rate.

## 2. Freeze leakage-safe feature sets (blocking for modeling claims)

1. Keep the 23 supplied feature columns intact in the audited candidate, but define and version explicit experiment feature sets:
   - **Full supplied set (23):** diagnostic/audit only; contains parser-integrity gates and AST rubric proxies.
   - **Reduced supplied set (18):** excludes `syntax_valid`, `tool_call_attempted`, `malformed_tool_blocks`, `parse_complete`, `hit_max_tokens`; still contains rubric/availability proxies and must not be called deployment-safe.
   - **Pre-generation set (2 in supplied data):** `prompt_token_len`, `num_available_tools`; category metadata only for stratification/grouping, never X. If `schema_complexity` is wanted pre-generation, recompute it from `tools_json` before model output rather than using the output-dependent column, which is missing for zero-call/name-mismatch rows.
   - **Post-generation label-free set:** pre-generation features + token uncertainty/length features (`mean_log_prob`, `min_token_prob`, `mean_entropy`, `max_entropy`, `mean_margin`, `gen_token_len`) with explicit handling of call-span uncertainties; exclude all schema-alignment/rubric proxies and parser-integrity gates from the primary deployable claim.
2. Preserve `NaN` in structural missingness. Do not zero-impute as the only analysis and do not silently drop rows. If imputation is tested, fit inside training/CV folds only and report missingness indicators separately.
3. Run ablation tables for every feature set (full 23, reduced 18, pre-generation, post-generation label-free). Report `syntax_valid==1` candidate results alongside the official-only clean subset and guard-included subset using the same group key.
4. Do not report full-feature or rubric-proxy performance as deployable selective-execution performance; clearly separate diagnostic upper bounds from label-free generalization results.

## 3. Create the grouped split manifest (blocking for valid evaluation/CRC)

1. Use `group_id_near_0.9` from the candidate (`2,329` near-duplicate groups, `128` multi-row groups, `264` rows in multi-row groups, max size `3`); this is a conservative coarsening of the `2,343` exact normalized-question groups (including the `118` exact-duplicate groups). Prefix `group_id` equals `group_id_near_0.9`.
2. Generate a deterministic grouped split (`random_state=42`, target 50% train / 25% validation / 25% test by rows) at whole-group level; allocate groups with approximate stratification by `category_short` and `y_loss` where possible (`StratifiedGroupKFold`/`GroupShuffleSplit`). Verify at minimum: zero `group_id_near_0.9` overlap across splits; report rows, positives, prevalence, and category counts per split; record the exact split assignment manifest.
3. Keep conformal calibration separate from test evaluation: either a dedicated calibration split or cross-conformal folds, with all preprocessing/imputation/feature selection fit only inside training/calibration folds. Fix the split and feature set before looking at test performance.
4. Run the official-only clean subset (2,431 rows after `simple_363` resolution), the official-only 2,432-row candidate, and the guard-included 2,465-row candidate sensitivity analyses using the same split logic and compare; never compare numbers across incompatible label definitions without stating the difference.
5. Do not merge AST and relevance labels. `21` normalized question groups (`51` rows) span `AST|RELEVANCE`; relevance is a separate secondary task and the relevance label is a deterministic function of parser call presence (AUC 0.987 for `num_pred_calls`). Use only pre-generation features for any relevance analysis and state that the presence rule is not an official semantic relevance score.

## 4. Phase 2 modeling and evaluation sequence (only after Sections 1-3 pass)

1. Start with simple, pre-specified baselines (for example logistic regression / shallow tree baselines) on the frozen pre-generation and post-generation label-free feature sets; use grouped CV/validation as specified in the split manifest. Do not use IDs, raw text, ground truth, or label fields as features.
2. Report calibration/ranking diagnostics and subgroup metrics by `category_short` and outcome; report counts and confidence intervals, not only point AUC/accuracy.
3. Only after the split and feature sets are frozen, implement risk-control experiments (for example conformal risk control with a pre-specified loss and risk level) on calibration data and evaluate on untouched test groups. Do not tune the risk-control procedure on test.
4. Add sensitivity analyses for guard rows, semantic quality of relevance label definition, missingness/imputation, and collinearity/reduced feature sets. Keep all results traceable to the split manifest and data version.
5. **EXECUTION (240 rows) and SQL (100 rows)** remain out of scope until a real execution/SQL-equivalence evaluator is supplied. Do not fabricate labels for them. Keep them in the audit master only.
6. **Source provenance:** upstream BFCL source JSON files were not supplied; only prepared source files and pinned revision metadata (`f087fb14f26dd1829604c83abc0ceaec62269fd8`, checker commit `cd9429c`) are available. Document this limitation and obtain upstream source metadata if external reproducibility claims are needed.

## 5. Commands and acceptance checks for Phase 2 entry

```powershell
$env:PYTHONIOENCODING = "utf-8"
cd "C:\Users\User\Desktop\Semester 5\SLM-ToolGate"
& "C:\Users\User\AppData\Local\Programs\Python\Python313\python.exe" src\dataset_audit.py
& "C:\Users\User\AppData\Local\Programs\Python\Python313\python.exe" -m pytest -q
```

- [ ] `reports/DATASET_AUDIT_REPORT.md` and all six required audit reports reviewed.
- [ ] Completed manual audit CSV received; forced priority rows adjudicated; correction register versioned.
- [ ] Feature-set and label-definition decisions signed off (guard policy, `simple_363`, relevance rule).
- [ ] Grouped split manifest generated and validated for zero group overlap; test set untouched.
- [ ] No original files modified; SHA-256 manifest reproduced; pytest suite passes.
- [ ] Phase 2 results labeled as diagnostic vs deployable according to feature set and label source.
