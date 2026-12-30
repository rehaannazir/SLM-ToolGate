# SLM-ToolGate V1.0.0 — Research Foundation

**Tag:** `v1.0.0` → `bc5c9c1` (`bc5c9c16f7808bcfe73b635e3f5c89f0fcbce585`)  
**Role:** Frozen research foundation plus the first ToolGuard application.  
**Companion:** [`VERSION_HISTORY.md`](../../VERSION_HISTORY.md) ·
[`CHANGELOG.md`](../../CHANGELOG.md) ·
[`V2_OVERVIEW.md`](../version-2/V2_OVERVIEW.md)

## 1. What V1 includes

V1 is the validated foundation snapshot of the project. It contains the frozen
Phase 1–5 research outputs and implementation, together with the first
end-to-end ToolGuard Streamlit application, service layer, configuration layer,
documentation, notebooks, tests, artifact manifest, and validation reports.

The research question is **selective tool execution for small language model
agents**: given a predicted tool call, decide whether to execute it or abstain
when failure risk is too high. The project uses a frozen offline policy:

```text
recorded locked-test feature vector (18 exact features)
    → LightGBM Configuration C raw failure score
    → Platt scaling calibrated p_fail
    → compare p_fail against frozen CRC threshold
    → EXECUTE if p_fail <= λ, otherwise ABSTAIN
```

**Frozen primary policy:** `group_crc_alpha_0.05`, `alpha = 0.05`,
`lambda = 0.17501723653727247`, loss unit `near_duplicate_groups`, grouping key
`group_id_near_0.9`; **execute iff calibrated `p_fail <= lambda`**.

## 2. Frozen research evidence

| Component | Frozen V1 fact |
|---|---|
| Primary cohort | Official AST cohort: 2,431 rows, 2,296 near-duplicate groups, 10 categories, 593 failures (24.39%) |
| Group-disjoint split | 1,215 train / 608 calibration / 608 locked test; zero group overlap |
| Feature configuration | Configuration C, 18 features in fixed order; 3 approved structural-missing features handled by the frozen median imputer |
| Model selection | LightGBM C selected on training grouped CV: mean AP 0.6857 (modest edge over Random Forest C 0.6821 and Logistic Regression C 0.6700; no superiority claim) |
| Calibration | Platt scaling selected on training OOF predictions: CV Brier 0.1243, ECE 0.0187; frozen |
| CRC threshold | `alpha = 0.05`, `lambda = 0.17501723653727247`, corrected calibration bound 0.049652 |
| Locked-test probability metrics | Calibrated Brier 0.1071, ECE 0.0499, AP 0.7723, ROC-AUC 0.8790 |
| Locked-test policy result | 350/608 executed (coverage 0.5757), 24 executed failures, joint risk 0.0395, group mean bounded loss 0.0415, conditional failure rate 0.0686 (not controlled by CRC) |
| Offline replay | 608 records, 0 decision mismatches with frozen Phase 4 |

Frozen hashes verified at V1 and preserved afterward:

- Official AST cohort: `8c9a838c3c285e4ce99ff858ceb1e52536a172e09a4b4cd3eb0c9c17a0fb86abd`
- Frozen split: `787086867b9ff8f9ae34cb68d6a6416472c63e5741cc48bffd3fc5a83ddd25a1`
- LightGBM C model: `53f178c177df94aae1e47a4bbe087394f058639d492f25e5787d8506930d88b5`
- Platt calibrator: `922024cc6138979e9d6c06cc24cdabd288d383ccb0e0860e0d1b11749bd70829`
- Phase 3 manifest: `22cfe7b4af588e14ed60a4465a861eb9f177b11a34ec77f94bb26c3d420d69fb`
- Phase 4 manifest: `bb2fe211685fc664b4ec5ca4cf4efbc73d25d2d206a989e159172a0481416876`
- Phase 3 CRC results: `5768a655df58c834975ff2c0891e0a4d7616d7bfa41777c7e35ff6197e7e2426`

All **119 frozen Phase 1–4 files** were verified unchanged. Data, model, and
result artifacts remain excluded from Git pending verified upstream
redistribution permission.

## 3. V1 ToolGuard application

V1 introduced the first read-only Streamlit ToolGuard UI and backing services
over the frozen `src/gate/` implementation. Its app was a single large file
(`app.py`, about 1,800 lines) supported by flat service modules including
`paths.py`, `config.py`, `data.py`, `model.py`, `metrics.py`, and `integrity.py`.

Initial pages covered overview, live risk assessment, model performance,
dataset exploration, method explanation, research experiments, and system
information. Risk Assessment called the real `RiskGate` on recorded features,
hid labels before inference, and compared against frozen Phase 4 predictions.

## 4. V1 validation snapshot

| Check | V1 result |
|---|---|
| Full pytest suite | 186 passed (158 existing research tests + 28 ToolGuard tests) |
| Repository checks | 7/7 passed including docs links, no secrets, config consistency, frozen integrity, manifest |
| Artifact manifest | 253/253 entries verified (SHA-256 + byte size) |
| Fresh inference | 608/608 locked-test records, 0 decision mismatches, 0 probability mismatches |
| Frozen integrity | 119 Phase 1–4 files unchanged |
| Streamlit smoke test | Passed headless health/HTTP check |

Detailed V1 evidence is preserved in
[`reports/FINAL_EXECUTION_REPORT.md`](../../reports/FINAL_EXECUTION_REPORT.md),
[`reports/RESTRUCTURING_CHANGELOG.md`](../../reports/RESTRUCTURING_CHANGELOG.md),
and [`reports/FINAL_PROJECT_REPORT.md`](../../reports/FINAL_PROJECT_REPORT.md).

## 5. Why V2 followed

V1 proved the frozen research and real inference path but left a monolithic app,
flat service modules, informal navigation, and limited visual/browser QA. V2
refines engineering and application quality without changing the research:
modular packages, thin router, exact seven destinations, dark design system,
label-safe explicit reveal, real diagnostics, browser QA, and screenshots. See
[`V2_OVERVIEW.md`](../version-2/V2_OVERVIEW.md).

## 6. Limitations carried into V2

- Single locked-test split is descriptive; exchangeability is not proved.
- CRC does not control conditional failure rate among executed calls.
- Phase 5A is synthetic feature-level schema drift only, not live Qwen
  re-inference; Phase 5C is blocked with zero Llama predictions.
- Phase 3 repeated-split audit, upstream BFCL provenance/licensing, and human
  label adjudication remain outstanding.
- ToolGuard does not generate new Qwen responses or execute external tools.
