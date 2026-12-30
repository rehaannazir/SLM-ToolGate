# V3 Advancement Baseline Audit

**Audit date:** 2026-12-30  
**Repository:** `SLM-ToolGate` (local Windows workspace)  
**Baseline revision:** `main` at `fad7af7bc45f4e706cb68dbd7a31405ec09ca2bd`  
**Scope:** Stage Zero pre-upgrade verification before V3 implementation. No frozen research artifact,
model, calibrator, threshold, dataset, split, label, or old report was modified.

## 1. V3 status vocabulary

All V3 deliverable and readiness tables use exactly this six-status legend. Statuses stored inside
frozen V1/V2 artifacts (for example Phase 5C `blocked`) are historical records and are not rewritten.

| Status | Meaning |
|---|---|
| `COMPLETE` | Implemented and locally validated against the stated acceptance checks. |
| `PARTIAL` | Substantive implementation exists, but a named subcomponent is blocked, unverified, or awaiting human/external input. |
| `BLOCKED` | Implementation contract exists, but execution cannot proceed because a required resource, authorization, or human input is unavailable. |
| `DEFERRED` | Deliberately not executed in this cycle because a predecessor condition is unmet or the item is outside the local scope. |
| `FAILED` | Executed and did not satisfy its acceptance checks. |
| `NOT_APPLICABLE` | Not relevant to this local research/software deliverable. |

## 2. Repository and Git baseline

- Branch `main`; working tree clean; tracked files: 218.
- `HEAD`: `fad7af7 docs: record verified direct main replacement and remote state`.
- Remotes remain configured from the V2 publication record, but no remote Git/GitHub operation was
  performed for V3. V1 tag `v1.0.0` and V2 tag `v2.0.0` were left untouched.
- External pre-upgrade backup:
  - `C:\Users\User\AppData\Local\Temp\SLM-ToolGate_backup_20261230_v3_pre_upgrade` (directory copy)
  - `C:\Users\User\AppData\Local\Temp\SLM-ToolGate_backup_20261230_v3_pre_upgrade.zip`
    (52,553,886 bytes; SHA-256
    `97c68f38649dd76bac65daead12877a793c154952436b113d29c3175f2c009f0`)
- `.gitignore` excludes `/data/`, `/models/`, `/results/`, local environments, caches, and secrets.
  The source-only publication remains intentional.

## 3. Baseline validation results

| Check | Result | Evidence |
|---|---|---|
| Frozen artifact snapshot | PASS: 119 frozen Phase 1–4 files unchanged | `src/gate/gate_config.py` snapshot verification |
| Repository checks | PASS: 8/8 | `scripts/check_repository.py` |
| Required structure | PASS: 80 required paths present | `scripts/repo_checks.py` |
| Documentation links | PASS: 174 relative links across 25 core docs | `scripts/repo_checks.py` |
| Local secrets | PASS: none detected | `scripts/repo_checks.py` |
| UI architecture boundary | PASS: UI delegates to services; only `inference_service.py` loads `RiskGate.from_artifacts()` | `scripts/repo_checks.py` |
| Config consistency | PASS: YAML mirrors frozen 18-feature gate, `group_crc_alpha_0.05`, alpha 0.05, lambda `0.17501723653727247` | `scripts/repo_checks.py` |
| Artifact manifest | PASS: 301/301 entries verified | `scripts/verify_artifacts.py` |
| Fresh locked-test inference | PASS: 608/608 rows; 0 decision mismatches; 0 probability mismatches; max raw/calibrated diff 0.0 | `scripts/verify_fresh_inference.py` |
| Existing pytest baseline | PASS: all existing tests green (200-test baseline recorded before V3 additions) | `scripts/run_tests.py` |

Frozen hashes verified at Stage Zero:

- Official AST cohort SHA-256: `8c9a838c3c285e4ce99ff858ceb1e52536a172e09a4b4cd3eb0c9c17a0fb86abd`
- Frozen split SHA-256: `787086867b9ff8f9ae34cb68d6a6416472c63e5741cc48bffd3fc5a83ddd25a1`
- LightGBM C SHA-256: `53f178c177df94aae1e47a4bbe087394f058639d492f25e5787d8506930d88b5`
- Platt calibrator SHA-256: `922024cc6138979e9d6c06cc24cdabd288d383ccb0e0860e0d1b11749bd70829`
- Phase 3 CRC results SHA-256: `5768a655df58c834975ff2c0891e0a4d7616d7bfa41777c7e35ff6197e7e2426`

## 4. Local environment and available resources

| Resource | Observed state |
|---|---|
| Python | 3.13.5 at `C:\Users\User\AppData\Local\Programs\Python\Python313\python.exe` |
| Core packages | numpy 2.3.4, pandas 2.3.3, scikit-learn 1.8.0, lightgbm 4.7.0, torch 2.9.1+cpu, transformers 4.57.3, streamlit 1.52.2, plotly 6.5.0, scipy 1.16.3, joblib 1.5.3, sentence-transformers present |
| Optional model packages | huggingface_hub 0.36.0, safetensors 0.7.0, accelerate 1.15.0, psutil 7.1.3, onnxruntime and sqlalchemy present; bitsandbytes absent |
| Hardware | 16 GB RAM, 12 logical CPUs, integrated Intel Iris Xe GPU, no CUDA GPU; ~67 GB free on C:, ~115 GB free on D: |
| Docker | CLI 29.5.3 installed; daemon unavailable (`dockerDesktopLinuxEngine` connection failure) |
| Qwen 2.5 3B Instruct cache | Tokenizer/config only (~11 MB); no model weight blobs. Original inference ran on a `cuda:Tesla T4/torch.float16` environment. |
| Qwen 2.5 1.5B Instruct cache | Tokenizer/config only; no weight blobs. |
| Llama weights | No local Llama model cache identified. |
| Embedding model | `sentence-transformers/all-MiniLM-L6-v2` fully cached; pinned revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41` present but without full SentenceTransformers module files; newer full snapshot also cached. |
| BFCL dataset | Raw master and prepared source files present locally; upstream fresh download/verification not performed. |

## 5. Frozen data and feature baseline

- Primary cohort: `data/processed/phase2_official_ast_v1.csv`, 2,431 rows, 2,296 groups.
- Frozen split: train 1,215 / calibration 608 / locked test 608; grouping key
  `group_id_near_0.9`; zero groups cross partitions.
- Raw master: 3,975 rows, 54 columns.
- Approved structural missingness on the cohort: 6 rows (18 cells total) for `schema_complexity`,
  `argument_count_ratio`, and `query_tool_cosine`; all six have `name_in_schema_frac == 0`,
  `required_coverage == 0`, `unknown_param_frac == 1`, and `y_loss == 1`.
- Raw-master missingness: `schema_complexity`, `argument_count_ratio`, and `query_tool_cosine`
  missing for 841 rows = 800 zero-call rows + 41 rows whose calls match no offered schema.
  `name_mean_log_prob` and `args_mean_log_prob` missing for 795 zero-call rows.
- Existing Phase 5A schema-drift output is a synthetic feature-level experiment. It is not a fresh
  Qwen inference run. Existing Phase 5C cross-model output records a blocked stage.

Exact feature provenance verified during Stage Zero reverse-engineering:

- `schema_complexity`: mean of natural log of schema structural score over predicted calls whose
  name matches an offered tool; missing when no matched call. Score traverses nested properties,
  `items`, and all `required` lists.
- `argument_count_ratio`: mean over matched-name calls of
  `len(arguments) / len(parameters.properties)` (0.0 when the matched schema has no properties);
  missing when no matched call.
- `name_in_schema_frac`, `required_coverage`, `unknown_param_frac`: already implemented exactly in
  `src/phase5_common.py:compute_schema_features` and verified on frozen locked-test rows.
- `arg_grounding_frac`: scalar-leaf denominator excludes `null` and booleans and requires
  non-empty alphanumeric content; grounding uses lexical evidence from the user question and
  matched-tool schema text. Reverse-engineering reached ~85% exact row reproduction with a
  token-canonicalized rule; the remaining edge cases (plurals, date strings, formulas, percent
  values) require a documented extractor contract and validation status rather than an unverified
  exactness claim.
- `query_tool_cosine`: missing exactly when no predicted call matches an offered schema. Pinned
  embedding model and revision are recorded in the raw run manifest, but the original text
  serialization/pooling recipe is not present in the repository; exact reconstruction remains
  under verification and must not be described as verified until it reproduces frozen values.

## 6. Stage Zero blockers and constraints

| ID | Blocker | Impact | V3 handling |
|---|---|---|---|
| B1 | Qwen 2.5 3B weights absent; CPU-only host | Cannot execute genuine Qwen schema-drift re-inference | Implement reproducible runner/adapter; record `BLOCKED` with model/cache evidence |
| B2 | Llama weights/cache absent | Cannot execute genuine cross-model inference | Implement adapter protocol and runner; record `BLOCKED` |
| B3 | No human reviewer labels supplied | Cannot complete human adjudication/agreement | Build templates, registers, agreement tooling; record `BLOCKED` |
| B4 | Docker daemon unavailable | Cannot build/run container locally | Provide Dockerfile/compose/healthcheck; syntax-check; record `BLOCKED` |
| B5 | BFCL/Gorilla licensing and redistribution unresolved | Public redistribution of data/models/results not authorized | Keep `data/`, `models/`, `results/` excluded from source distribution; no remote operations |
| B6 | Original Qwen run used CUDA/T4 float16; V3 host is CPU-only | Even with weights, exact numerical replay would require controlled computation/version checks | Document environment delta; do not fabricate outputs |
| B7 | Test suite can rewrite `results/phase5/schema_drift/schema_drift_summary.json` | Frozen-output drift after full test run | Snapshot/restore exact bytes from approved backup; check `git status` after tests |

## 7. V3 stage plan

| Stage | Workstream | Planned output |
|---|---|---|
| 1 | Stage Zero baseline audit | This report |
| 3 | Repeated grouped split audit (500–1,000 splits) using frozen model/calibrator/group CRC | `src/run_repeated_split_analysis.py`, isolated `results/v3/stage3_repeated_splits/`, `reports/REPEATED_SPLIT_ANALYSIS_REPORT.md` |
| 4 | Qwen schema-drift raw runner and feasibility evidence | `src/run_qwen_schema_drift.py`, isolated results/report with blocker record |
| 5 | Llama cross-model runner and feasibility evidence | `src/run_llama_cross_model.py`, isolated results/report with blocker record |
| 6–7 | Human adjudication infrastructure and review interface | Templates, schema, register service, agreement metrics, Streamlit review workflow |
| 8–9 | Model adapter layer and exact feature extraction | Adapter protocol/local HF adapter/offline deterministic adapter; feature extractor with per-feature verification statuses |
| 10–14 | Production pipeline, safe tool execution, model registry, monitoring, drift | V3 service modules, schemas, configs, tests, audit logs |
| 15–18 | Security, UI upgrades, packaging, Docker, comprehensive tests | Security/config profiles, Streamlit upgrades preserving 7-page navigation, Dockerfile/compose, validation script, new pytest modules |
| 19–22 | Documentation, readiness assessment, final reports, manifest, local Git commit | `RESEARCH_COMPLETION_STATUS.md`, production readiness matrix, `reports/FINAL_V3_EXECUTION_REPORT.md`, updated manifest and index |

## 8. Non-negotiable preservation rules for V3

1. Do not retrain any model or refit any calibrator.
2. Do not change frozen alpha/lambda or CRC selection logic.
3. Do not edit, move, delete, or regenerate frozen datasets, splits, labels, predictions, reports, or
   the 119 frozen Phase 1–4 files.
4. Put all new research outputs in new paths; do not overwrite historical outputs.
5. Never fabricate model outputs, token log-probabilities, human labels, agreement results, Docker
   validation, or licensing permissions.
6. Use the six-status vocabulary above for every V3 status table.
7. No GitHub operations or cloud deployment; local Git commits only.
8. Preserve Python + Streamlit only; no Node/React/Next or new web frameworks.
