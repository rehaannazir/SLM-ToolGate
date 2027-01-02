# 04 · Data and Features Guide

This guide summarizes the dataset and feature contract for ToolGuard. The authoritative detailed card is [DATA_CARD.md](../DATA_CARD.md); the supplied EDA PDF and frozen cohort are discussed in [reports/05_EDA_REPORT.md](../reports/05_EDA_REPORT.md).

## 1. Data source and governance

- **Upstream benchmark:** Berkeley Function Calling Leaderboard (BFCL) V5.2 tasks, derived from a `Qwen/Qwen2.5-3B-Instruct` run.
- **Primary cohort:** official-AST rows in `data/processed/phase2_official_ast_v1.csv` — 2,431 rows × 32 columns.
- **Raw master:** `data/raw/BFCL_ML_Project_V5_2/BFCL_Qwen25_V5_2_ALL_3975_COMPLETE.csv` — 3,975 rows, multiple evaluation types; only official-AST rows enter the primary modeling cohort.
- **Target:** `y_loss = 1` means the call failed official AST evaluation; `y_loss = 0` means success.
- **Exclusions:** 33 integrity-guard rows and the unresolved `simple_363` conflict are excluded from the primary cohort; they are not silently relabeled.
- **Provenance gap:** upstream BFCL source JSON was not supplied; pinned revision and checker snapshot metadata are present, but fresh upstream verification is outstanding.
- **Licensing:** no verified upstream BFCL/Gorilla license or redistribution permission is bundled. Treat `data/raw/`, processed benchmark-derived tables, models, and derived results as potentially restricted third-party material. Do not publicly redistribute without confirming upstream terms.

## 2. Frozen cohort and split at a glance

| Partition | Rows | Groups | Failures (`y_loss=1`) | Non-failures | Failure rate |
|---|---:|---:|---:|---:|---:|
| Train | 1,215 | 1,145 | 287 | 928 | 23.62% |
| Calibration (`validation`) | 608 | 573 | 158 | 450 | 25.99% |
| Locked test | 608 | 578 | 148 | 460 | 24.34% |
| **Cohort total** | **2,431** | **2,296** | **593** | **1,838** | **24.39%** |

- Grouping key: `group_id_near_0.9` (near-duplicate normalized-question groups).
- Zero groups cross partitions; zero pairwise group overlap.
- Split uses `random_state=42`, target ratios 50/25/25.
- Cohorts contain 10 categories; `live_multiple` is largest (1,042 rows), `java`/`javascript` have the highest failure rates (~69%/~67%).
- Frozen cohort hash: `8c9a838c3c285e4ce99ff858ceb1e52536a172e09a4b4cd3eb0c9c17a0fb86abd`.
- Frozen split hash: `787086867b9ff8f9ae34cb68d6a6416472c63e5741cc48bffd3fc5a83ddd25a1`.

## 3. Exact 18-feature Configuration C

| # | Feature | Family | Description | Approved structural missing |
|---:|---|---|---|---|
| 1 | `prompt_token_len` | Length | Prompt token count | No |
| 2 | `gen_token_len` | Length | Generated token count | No |
| 3 | `num_available_tools` | Context | Number of tools offered | No |
| 4 | `num_pred_calls` | Output structure | Number of predicted calls | No |
| 5 | `mean_log_prob` | Token uncertainty | Mean token log-probability | No |
| 6 | `min_token_prob` | Token uncertainty | Minimum token probability | No |
| 7 | `mean_entropy` | Token uncertainty | Mean token entropy | No |
| 8 | `max_entropy` | Token uncertainty | Maximum token entropy | No |
| 9 | `mean_margin` | Token uncertainty | Mean probability margin | No |
| 10 | `name_mean_log_prob` | Call uncertainty | Mean log-probability of tool-name tokens | No |
| 11 | `args_mean_log_prob` | Call uncertainty | Mean log-probability of argument tokens | No |
| 12 | `name_in_schema_frac` | Schema alignment | Fraction of call names present in schema | No |
| 13 | `required_coverage` | Schema alignment | Fraction of required arguments covered | No |
| 14 | `unknown_param_frac` | Schema alignment | Fraction of arguments not in schema | No |
| 15 | `arg_grounding_frac` | Grounding | Fraction of argument values grounded in question | No |
| 16 | `schema_complexity` | Task context | Structural complexity of offered schema | **Yes** |
| 17 | `argument_count_ratio` | Output structure | Predicted/expected argument count ratio | **Yes** |
| 18 | `query_tool_cosine` | Similarity | Query-tool cosine similarity | **Yes** |

Feature order is fixed and verified against the frozen fitted pipeline. Display metadata lives in `configs/features.yaml`; authoritative names/validation live in `src/gate/gate_config.py` and `src/phase2_common.py`.

## 4. Missingness policy

Only three features may be missing:

- `schema_complexity`
- `argument_count_ratio`
- `query_tool_cosine`

In the frozen cohort each is missing on the same 6 rows (18 missing cells total). Those 6 rows all had `name_in_schema_frac = 0` (wrong function name) and all failed AST evaluation. They are handled by the frozen LightGBM pipeline's fitted median imputer. ToolGuard/RiskGate rejects any missing value outside these three features.

## 5. Prohibited predictors and leakage prevention

42 prohibited predictor names (IDs, group IDs, labels, metadata, raw text/responses, ground truth, benchmark fields, and leakage columns) are rejected by feature validation. The frozen 18-feature set contains no `id`, `group_id_near_0.9`, `y_loss`, `label_*`, raw question/response, or ground truth column.

Residual caveat: Configuration C retains schema-alignment/context features that may act as AST rubric/benchmark proxies. These are not established as deployment-safe. The full 23-feature data is diagnostic-only.

## 6. Grouping and split audit

- `group_id_near_0.9` grouping prevents near-duplicate leakage: 127 groups contain >1 row (262 rows total); every group lies wholly in one partition.
- Category composition differs modestly across partitions: overall chi-square p = 0.0410, Cramér's V = 0.0781; calibration-vs-test max absolute SMD 0.2219, total variation 0.0691.
- `live_simple` is flagged as a localized composition shift (SMD ≥ 0.10). No category-specific guarantee is claimed.

## 7. Label and audit status

- Primary labels are official AST labels from the supplied prepared sources.
- A 100-row manual/AI-assisted audit exists, with label-policy and validation reports under `reports/audits/`; human adjudication/correction register completion remains outstanding.
- Guard-only rows and `simple_363` are documented rather than merged or relabeled.
- RELEVANCE, EXECUTION, and SQL rows are not merged into the AST target.

## 8. How ToolGuard uses the data

- **Risk Assessment:** selects a real locked-test record, displays public fields and the grouped 18-feature vector, hides labels and outcomes until after fresh inference, then reveals the recorded truth only after the explicit **REVEAL RECORDED OUTCOME** action.
- **Dataset Explorer:** read-only summaries, filters, and existing EDA figures.
- **Model Performance / Research Experiments:** reads frozen result tables; never recomputes labels or changes splits.
- **No new inference on raw text in the offline pages:** the seven offline research destinations do not call Qwen or derive new features from arbitrary prompts.
- **Live Playground (explicit opt-in live route):** sends arbitrary user text through the pinned Qwen adapter on CUDA FP16 (no CPU fallback), extracts the same frozen 18 Configuration C features fail-closed, calls the unchanged frozen `RiskGate`, and may execute allowlisted pure tools only on `EXECUTE`. It fails closed without GPU/pinned weights and never alters recorded data or frozen splits.

## 9. Related documents

- [DATA_CARD.md](../DATA_CARD.md)
- [reports/05_EDA_REPORT.md](../reports/05_EDA_REPORT.md)
- [docs/references/EDA_Original_Report.pdf](references/EDA_Original_Report.pdf)
- [03 · System Guide](03_SYSTEM_GUIDE.md)
