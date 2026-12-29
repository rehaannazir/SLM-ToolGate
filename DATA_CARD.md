# Data Card: SLM-ToolGate Benchmark-Derived Dataset

## 1. Summary

The dataset is derived from a Qwen2.5-3B-Instruct run over Berkeley Function Calling Leaderboard (BFCL) V5.2 tasks. It is used to study offline selective execution of predicted tool calls. The primary modeling cohort is the **official AST** cohort (`y_loss = 1` denotes an incorrect tool call under the official AST label policy).

- Primary cohort rows: **2,431** (`phase2_official_ast_v1.csv`)
- Features used by frozen Configuration C: **18** (plus ID/group metadata and label columns in processed files)
- Grouping key: `group_id_near_0.9` (whole near-duplicate groups; zero overlap across splits)
- Partitions: **1,215 train / 608 calibration (validation) / 608 locked test**
- Groups: cohort **2,296**; train **1,145**; calibration **573**; test **578**
- Labels: train 287 failures / 928 non-failures; calibration 158 / 450; test 148 / 460
- Raw master: **3,975 rows x 54 columns** (includes AST, RELEVANCE, EXECUTION, SQL); 3,592 labeled rows and 383 rows with missing labels (not fabricated)

## 2. Source and provenance

- Model run: `Qwen/Qwen2.5-3B-Instruct`, BFCL notebook version `5.2`.
- Dataset revision recorded by the project: `f087fb14f26dd1829604c83abc0ceaec62269fd8`.
- Official AST checker snapshot recorded as commit `cd9429c` under `data/raw/BFCL_ML_Project_V5_2/bfcl_v3_official_checker/`.
- Raw files include CSV/JSON/JSONL/Parquet/XLSX and audit artifacts under `data/raw/BFCL_ML_Project_V5_2/`.
- **Known provenance gap:** upstream BFCL source JSON was not supplied; prepared source files and pinned revision metadata are present. Fresh upstream verification is an outstanding submission issue.

## 3. Licensing and redistribution status

- The project repository does **not** include a verified upstream BFCL/Gorilla license file or written redistribution permission for the raw/prepared benchmark data. The upstream BFCL license/terms were not available for confirmation in this environment.
- Therefore `data/raw/` and any benchmark-derived processed tables containing raw schemas, queries, ground truth, or model outputs should be treated as **potentially restricted third-party benchmark material** until the upstream license/terms are checked.
- Do **not** publicly redistribute the raw or derived benchmark files on a public repository/release without confirming upstream terms. Code and reports can be shared separately, subject to institutional policy.
- No credentials, API keys, private user data, or personal information are included. Tool schemas/benchmark content may still be subject to third-party terms.

## 4. Label policy and known issues

- Primary labels are official AST labels. The frozen primary cohort excludes 33 research-defined integrity-guard rows and the unresolved `simple_363` row.
- Guard sensitivity cohort: 2,464 rows (primary + 33 guard-only rows); guard-only export: 33 rows.
- `simple_363` has a checker-vs-existing-label conflict and was excluded from the primary cohort, not silently relabeled.
- RELEVANCE, EXECUTION, and SQL rows are not merged into the AST target; EXECUTION/SQL labels are unavailable/out of scope.
- A 100-row manual audit file exists, but human adjudication/correction register completion is an outstanding issue; sample agreement is not extrapolated to all labels.

## 5. Features and missingness

Configuration C uses exact 18 features:

`prompt_token_len`, `gen_token_len`, `num_available_tools`, `num_pred_calls`, `mean_log_prob`, `min_token_prob`, `mean_entropy`, `max_entropy`, `mean_margin`, `name_mean_log_prob`, `args_mean_log_prob`, `name_in_schema_frac`, `required_coverage`, `unknown_param_frac`, `arg_grounding_frac`, `schema_complexity`, `argument_count_ratio`, `query_tool_cosine`.

- 42 forbidden predictor names (IDs, metadata, raw text/responses, ground truth, benchmark fields, target/leakage columns) are rejected by feature validation.
- Approved structural missingness: `schema_complexity`, `argument_count_ratio`, `query_tool_cosine`, missing together on 3 train rows and 3 test rows (6 cells each; 18 missing cells total in the cohort). Missing values remain NaN in frozen files and are handled by the frozen pipeline's fitted median imputer; the RiskGate rejects any other missingness.
- Configuration C retains schema-alignment/context features that may act as AST rubric/benchmark proxies; these are not established as deployment-safe. Full 23-feature data is diagnostic-only.

## 6. Splits and grouping

- Grouped split uses `group_id_near_0.9` (near-duplicate normalized-question groups), target ratios 50/25/25, `random_state=42`, and zero group overlap.
- Category composition differs modestly across partitions (overall chi-square p = 0.0410, Cramer's V = 0.0781; calibration-vs-test max absolute SMD 0.2219, total variation 0.0691), with `live_simple` flagged as localized composition shift.
- Frozen split hash: `787086867b9ff8f9ae34cb68d6a6416472c63e5741cc48bffd3fc5a83ddd25a1`.
- Frozen cohort hash: `8c9a838c3c285e4ce9ff858ceb1e52536a172e09a4b4cd3eb0c9c17a0fb86abd`.

## 7. Intended and out-of-scope uses

- **Intended:** offline research on selective tool-call execution, probability calibration, conformal risk control, and diagnostic stress testing under frozen splits/artifacts.
- **Out of scope:** executing tools in production, evaluating EXECUTION/SQL correctness, claiming deployment safety from one test split, claiming conditional failure-rate control from CRC, or using Configuration C as a proven deployment-safe feature set without addressing rubric proxies and exchangeability.
- Phase 5A uses synthetic parameter renaming on frozen test schemas and maps labels with a documented schema-validity evaluator; it is not a new official BFCL annotation.

## 8. Maintenance and frozen status

Frozen Phase 1-4 datasets, splits, models, calibrators, and thresholds are read-only. Any correction must use a new versioned file/study with explicit audit trail; do not overwrite frozen files. Hash verification is implemented in `src/gate/gate_config.py`.
