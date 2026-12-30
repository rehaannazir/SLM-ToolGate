# V3 Data and Model Provenance

**Date:** 2026-12-30  
**Frozen policy:** `LightGBM Configuration C` -> frozen `Platt` calibrator ->
`group_crc_alpha_0.05`, `alpha = 0.05`,
`lambda = 0.17501723653727247`, loss unit `near_duplicate_groups`.  
**Status vocabulary:** `COMPLETE`, `PARTIAL`, `BLOCKED`, `DEFERRED`, `FAILED`, `NOT_APPLICABLE`.

## 1. Dataset provenance and frozen inputs

| Item | Value |
|---|---|
| Benchmark origin | BFCL V5.2 / Gorilla (`gorilla-llm/Berkeley-Function-Calling-Leaderboard`, recorded revision `f087fb14f26dd1829604c83abc0ceaec62269fd8`) run with `Qwen/Qwen2.5-3B-Instruct` |
| Raw master (excluded from Git) | `data/raw/BFCL_ML_Project_V5_2/BFCL_Qwen25_V5_2_ALL_3975_COMPLETE.csv` |
| Raw master rows / SHA-256 | `3,975` / `46d460291bf7ed0a655a535ff453d88126003ecfe25add6e6764134b96969483` |
| Official AST cohort | `data/processed/phase2_official_ast_v1.csv`; 2,431 rows / 2,296 near-duplicate groups / 10 categories / 593 failures (24.39%); SHA-256 `8c9a838c3c285e4ce99ff858ceb1e52536a172e09a4b4cd3eb0c9c17a0fb86abd` |
| Frozen split | 1,215 train / 608 calibration / 608 locked test, group-disjoint; SHA-256 `787086867b9ff8f9ae34cb68d6a6416472c63e5741cc48bffd3fc5a83ddd25a1` |
| Frozen feature-generation notebook (external source) | `C:\Users\User\Downloads\BFCL_Qwen25_V5_2_COMPLETE_3975_T4.ipynb`; `130,471` bytes; SHA-256 `e8779db36452ad76038f06ba80ac0eac5526495727d2ac177fac50f9407fe68c`; recovered 2026-12-30, exact logic implemented in `src/slm_toolgate/features/extractor.py` |
| Frozen feature order | 18 Configuration C features; all 18 extraction statuses `COMPLETE` |
| Raw grounding/cosine coverage | `arg_grounding_frac` present `3,175/3,975`; `query_tool_cosine` present `3,134/3,975` |

## 2. Frozen model, calibrator, thresholds, and configs

Registered read-only in `artifacts/model_registry/registry.json`
(`slm-toolgate-v2-frozen-primary`, version `2.0.0`):

| Role | Path | Size (bytes) | SHA-256 |
|---|---|---:|---|
| Model | `models/lightgbm/C_lightgbm.joblib` | 96,879 | `53f178c177df94aae1e47a4bbe087394f058639d492f25e5787d8506930d88b5` |
| Calibrator | `models/phase3/selected_calibrator.joblib` | 1,033 | `922024cc6138979e9d6c06cc24cdabd288d383ccb0e0860e0d1b11749bd70829` |
| CRC thresholds | `results/phase3/crc_threshold_results.csv` | 5,650 | `5768a655df58c834975ff2c0891e0a4d7616d7bfa41777c7e35ff6197e7e2426` |
| Feature config | `configs/features.yaml` | 2,611 | `a97848d675c75fd7f5c98136af370d14cb9696b7881e07196add5ed591c71081` |
| Model config | `configs/model.yaml` | 1,471 | `351fc8cb1a8f247240a73ebd5e9ccf320332589ab5fbede70f34b0aa54c7aeb7` |
| CRC config | `configs/crc.yaml` | 1,820 | `b579f64b26c1a8a7814b90c72d610e5b689d2e1ef1904b3403024e158e9bbba7` |

Other pinned references:

- Phase 3 manifest SHA-256: `22cfe7b4af588e14ed60a4465a861eb9f177b11a34ec77f94bb26c3d420d69fb`
- Phase 4 manifest SHA-256: `bb2fe211685fc664b4ec5ca4cf4efbc73d25d2d206a989e159172a0481416876`
- Qwen target: `Qwen/Qwen2.5-3B-Instruct` revision `aa8e72537993ba99e69dfaafa59ed015b17504d1`
- Offline embedder: `sentence-transformers/all-MiniLM-L6-v2` revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`

## 3. Preservation evidence

- Frozen Phase 1–4 snapshot: `119/119` files verified unchanged (`0` modified,
  `0` missing).
- Raw dataset inventory: `47/47` frozen files verified unchanged.
- Fresh locked-test replay: `608` records, `0` decision mismatches, `0`
  probability mismatches (tolerance `1e-6`).
- No model retraining, calibrator refit, CRC alpha/lambda change, split/label
  change, or frozen output rewrite occurred.
- Pre-sprint clean baseline: commit
  `575d001fbf2782ceb24ea47f5643133d26cf763e`; external backup
  `C:\Users\User\AppData\Local\Temp\SLM-ToolGate_backup_20261230_qwen_final_pre.zip`
  (`52,783,590` bytes, SHA-256 `8a1e398d4a0f192d30bfb0413bb3c0687d578f80d33984402942e8d47f9cc1a8`).
- `data/`, `models/`, and `results/` remain gitignored and excluded from Git
  and packaging.

## 4. Licensing and redistribution

- Original project code, documentation, and original figures: MIT License.
- BFCL/Gorilla benchmark-derived data, model artifacts, and derived results:
  **not relicensed**; upstream license terms and redistribution permission were
  not verifiable in this environment.
- Supplied reference PDF (`docs/references/EDA_Original_Report.pdf`) is
  third-party material whose redistribution terms remain unresolved.
- No public redistribution was performed.

| Provenance / governance item | Status |
|---|---|
| Frozen artifact hashes and dataset inventory verified | `COMPLETE` |
| Recovered exact feature-definition provenance implemented and verified | `COMPLETE` |
| Public redistribution / licensing clearance for BFCL/Gorilla and reference PDF | `BLOCKED` |
| Model/dataset provenance fresh upstream re-verification | `BLOCKED` (upstream source JSON not supplied; pinned checker snapshot metadata only) |
