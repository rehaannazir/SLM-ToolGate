# Phase 5 Experiment A: Schema-Drift Stress Test

**Scope:** Paired exploratory stress test reusing the frozen 608 locked-test rows, 578 near-duplicate groups. This is a **synthetic feature-level schema-drift diagnostic**, not a new Qwen inference run.

## 1. Inference feasibility decision

- Checked model: Qwen/Qwen2.5-3B-Instruct revision aa8e72537993ba99e69dfaafa59ed015b17504d1
- CUDA available: False (torch 2.9.1+cpu)
- Local Qwen weight files found: 0
- Decision: `synthetic_feature_level_diagnostic_only`
- Blockers: no CUDA/GPU available (CPU-only torch); frozen Qwen2.5-3B-Instruct local cache contains tokenizer/config only; no model weight files are present

Because actual re-inference was not feasible in this environment, the experiment **does not fabricate token-level or log-probability features**. The 14 token/uncertainty/context features are carried over unchanged from the frozen original Qwen inference. Only the schema-key-matching features `required_coverage` and `unknown_param_frac` are recomputed deterministically against the transformed schema using the original parsed calls; `name_in_schema_frac` was verified unchanged because tool names were not renamed.

## 2. Deterministic parameter-rename drift

- Seed: `20261230`; target fraction: `0.20`.
- Eligible unique parameter identifiers in test schemas: **997**; selected: **199** (0.1996).
- Selection: sorted unique parameter names, seeded shuffle, first round(20%) selected; deterministic naming `__drift_<rank:04d>__<old>`.
- Collision prevention: all target names checked against every original identifier and previously generated target; nested `properties` keys and `required` entries are recursively renamed with duplicate-key checks. Collision check passed: **true**.
- Rows whose predicted call touched a renamed parameter: **275** / 608.
- Recomputed feature changes: `required_coverage` changed on **203** rows; `unknown_param_frac` changed on **275** rows; any recomputed schema feature changed on **275** rows.
- Mapping table: `results/phase5/schema_drift/parameter_rename_mapping.csv` (all 997 identifiers with selected flag and new name).

## 3. Deterministic label mapping / evaluator

Rule: `y_drift = 1` if the original frozen label is 1; otherwise `y_drift = 1` if the original parsed call is schema-inconsistent under the transformed schema (call name absent, malformed arguments, unknown argument key, or missing required key), else 0. The mapping is monotone: original failures remain failures. This is a deterministic schema-validity label mapping, not a new official BFCL checker run.

- Original label 0 -> drift 1: **198**; original 0 -> drift 0: **262**; original 1 -> drift 1: **148**; original 1 -> drift 0: **0**.
- Schema-mismatch rows under drifted schema: **282**.

## 4. Frozen-policy results

The frozen LightGBM C -> Platt -> group-CRC gate (`alpha = 0.05`, frozen `lambda = 0.17501723653727247`) and the all-execute baseline are applied without retraining, refitting, or threshold tuning. Baseline gate probabilities/decisions reproduce the frozen Phase 4 locked-test predictions with zero mismatches.

| Scenario | n rows | n groups | Executed | Coverage | Executed failures | Joint risk | Conditional rate | Group mean bounded loss | Evaluation corrected bound |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Frozen gate — original features/labels | 608 | 578 | 350 | 0.5757 | 24 | 0.039474 | 0.0686 | 0.041522 | 0.043178 |
| Frozen gate — drifted schema features/drift-mapped labels | 608 | 578 | 235 | 0.3865 | 37 | 0.060855 | 0.1574 | 0.060554 | 0.062176 |
| All-execute baseline — original labels | 608 | 578 | 608 | 1.0000 | 148 | 0.243421 | 0.2434 | 0.252595 | 0.253886 |
| All-execute baseline — drift-mapped labels | 608 | 578 | 608 | 1.0000 | 346 | 0.569079 | 0.5691 | 0.579585 | 0.580311 |

**Change from baseline to drift:** coverage 0.5757 -> 0.3865; executed failures 24 -> 37; joint risk 0.039474 -> 0.060855; conditional rate 0.0686 -> 0.1574; group mean bounded loss 0.041522 -> 0.060554.

The evaluation corrected bound is a diagnostic finite-sample estimator applied to evaluation groups, not a new guarantee. Conditional failure rate among executed calls remains separate and is **not** controlled by the CRC joint/group bound.

## 5. Caveats and non-claims

- This is a feature-level paired stress test on reused locked-test rows; it is not an end-to-end Qwen re-inference under new schema prompts.
- Token/log-probability features were not regenerated and were not fabricated; carrying them over is an optimistic simplification relative to real schema drift.
- The drift label mapping encodes schema-invalidity from one deterministic evaluator; it is not an official BFCL AST checker result.
- The frozen gate was not tuned; drift degradation is descriptive and cannot establish a distribution-free guarantee under deployment drift.
- Phase 1-4 artifacts were hash-verified unchanged before and after this experiment.

## 6. Artifacts

- `results/phase5/schema_drift/parameter_rename_mapping.csv` / `.json`
- `results/phase5/schema_drift/transformed_schemas_test.jsonl`
- `results/phase5/schema_drift/schema_drift_test_rows.csv`
- `results/phase5/schema_drift/schema_drift_predictions.csv`
- `results/phase5/schema_drift/schema_drift_metrics.csv`
- `results/phase5/schema_drift/schema_drift_summary.json`
