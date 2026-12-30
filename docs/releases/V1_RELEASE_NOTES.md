# SLM-ToolGate V1 — Research Foundation

**Tag:** `v1.0.0`  
**Release focus:** Frozen Phase 1–5 research foundation and the first
ToolGuard application.

## What this release contains

- Reproducible research artifacts and code for selective tool execution in
  small language model agents: dataset preparation/audit, grouped splits,
  Phase 2 model comparison, Phase 3 calibration and group conformal risk
  control, Phase 4 locked-test evaluation, Weeks 7–8 replay/comparison, and
  Phase 5 exploratory diagnostics.
- Frozen primary policy: `LightGBM Configuration C` → `Platt` →
  `group_crc_alpha_0.05` with `alpha = 0.05`,
  `lambda = 0.17501723653727247`; **execute iff calibrated
  `p_fail <= lambda`**.
- First ToolGuard Streamlit application and service layer wrapping the frozen
  `RiskGate` implementation, with label-safe risk assessment, verified presets,
  frozen Phase 4 comparison, and diagnostics.
- Documentation, notebooks, tests, artifact manifest (253 entries), and
  validation reports.

## Headline research evidence (descriptive, frozen)

- Official AST cohort: 2,431 rows / 2,296 near-duplicate groups across 10
  categories; 593 failures (24.39%).
- Group-disjoint split: 1,215 train / 608 calibration / 608 locked test.
- Calibrated locked-test metrics: Brier 0.1071, ECE 0.0499, AP 0.7723,
  ROC-AUC 0.8790.
- Frozen policy on locked test: 350/608 executed (coverage 0.5757), 24 executed
  failures, empirical joint risk 0.0395, group mean bounded loss 0.0415,
  conditional failure rate 0.0686. All-execute baseline: 148/608 failures,
  joint risk 0.2434.
- Offline replay: 608/608 records reproduced with zero decision mismatches.

## Validation at this release

- 186 tests passed.
- All 7 repository checks passed.
- 253/253 artifact manifest entries verified.
- 608/608 fresh inference records reproduced with zero decision/probability
  mismatches.
- 119 frozen Phase 1–4 files unchanged.

## Scope and limitations

- This is a local, CPU-only, offline research project. ToolGuard performs
  inference on recorded benchmark feature vectors.
- ToolGuard does **not** generate new Qwen responses for arbitrary prompts and
  does **not** execute external tools.
- Locked-test results are descriptive for one frozen split; they do not prove a
  distribution-free deployment guarantee. Group CRC controls expected bounded
  joint/group-level loss under exchangeability, not the conditional failure rate
  among executed calls.
- Phase 5A is synthetic feature-level schema drift only; Phase 5C is blocked
  with zero Llama predictions; the Phase 3 repeated-split audit remains
  deferred.
- `data/`, `models/`, and `results/` are excluded from this repository pending
  verified BFCL/Gorilla licensing and provenance. A source-only checkout is not
  fully runnable without authorized artifact provisioning; see
  [`docs/ARTIFACTS_AND_DATA_SETUP.md`](../ARTIFACTS_AND_DATA_SETUP.md).
- Original code, documentation, and figures are MIT-licensed; third-party
  benchmark-derived material and third-party literature are not relicensed.
