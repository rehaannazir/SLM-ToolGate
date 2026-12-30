# V3 Model Registry Verification

**Date:** 2026-12-30  
**Registry:** `artifacts/model_registry/registry.json`  
**Status:** `COMPLETE` (local immutable registry verified)  
**Status vocabulary:** `COMPLETE`, `PARTIAL`, `BLOCKED`, `DEFERRED`, `FAILED`, `NOT_APPLICABLE`.

## 1. Verified registry contents

- Registry version: `1.0`
- Entries: `1`
- Release ID: `slm-toolgate-v2-frozen-primary`
- Version: `2.0.0`
- Policy: `group_crc_alpha_0.05`
- `alpha = 0.05`, `lambda = 0.17501723653727247`
- `immutable = true`
- Created at UTC: `2026-12-30T11:28:05Z`

### Registered artifacts

| Role | Path | Size (bytes) | SHA-256 | Matches frozen config |
|---|---|---:|---|---|
| `model` | `models/lightgbm/C_lightgbm.joblib` | 96,879 | `53f178c177df94aae1e47a4bbe087394f058639d492f25e5787d8506930d88b5` | `true` |
| `calibrator` | `models/phase3/selected_calibrator.joblib` | 1,033 | `922024cc6138979e9d6c06cc24cdabd288d383ccb0e0860e0d1b11749bd70829` | `true` |
| `crc_thresholds` | `results/phase3/crc_threshold_results.csv` | 5,650 | `5768a655df58c834975ff2c0891e0a4d7616d7bfa41777c7e35ff6197e7e2426` | `true` |
| `feature_config` | `configs/features.yaml` | 2,611 | `a97848d675c75fd7f5c98136af370d14cb9696b7881e07196add5ed591c71081` | `true` |
| `model_config` | `configs/model.yaml` | 1,471 | `351fc8cb1a8f247240a73ebd5e9ccf320332589ab5fbede70f34b0aa54c7aeb7` | `true` |
| `crc_config` | `configs/crc.yaml` | 1,820 | `b579f64b26c1a8a7814b90c72d610e5b689d2e1ef1904b3403024e158e9bbba7` | `true` |

### Feature schema and status metadata

- Configuration: `C`; feature count `18`; feature names exactly the frozen
  `FEATURE_NAMES` order.
- Approved missing features: `schema_complexity`, `argument_count_ratio`,
  `query_tool_cosine`.
- `extraction_status`: all 18 features now record `COMPLETE` (updated from the
  stale `PARTIAL` entries for `arg_grounding_frac` and `query_tool_cosine`).
- `model_adapter_status`: `BLOCKED_QWEN_WEIGHTS_MISSING_LOCALLY` (honest:
  local Qwen weight files are absent; no live Qwen execution claimed).
- Notes record single-model `Qwen/Qwen2.5-3B-Instruct` scope, no retraining /
  refit / threshold change, all 18 definitions `COMPLETE`, live Qwen schema
  drift blocked by absent local weights, and Llama work deferred for this
  release.

## 2. Verification results

- `python scripts/build_v3_registry.py --verify-only`:
  - `ok = true`
  - `entries_verified = 1`
  - `entries_total = 1`
  - `failures = []`
- Verification recomputes SHA-256 of every registered artifact and checks frozen
  expected hashes (`EXPECTED_MODEL_SHA256`, `EXPECTED_CALIBRATOR_SHA256`) where
  recorded.
- `tests/test_v3_operations.py` verifies:
  - duplicate append-only registration is rejected;
  - explicitly allowed identical re-registration is idempotent and does not
    create a second entry;
  - changed-record re-registration is rejected;
  - hash tampering is detected;
  - registry metadata includes all 18 feature names and the honest
    `BLOCKED`-prefixed adapter status.

## 3. Preservation

No model, calibrator, threshold, config, or frozen artifact was modified by
registry update or verification. The registry contains only metadata and
SHA-256 references; source-only distribution continues to exclude `data/`,
`models/`, and `results/`.

**Model registry status:** `COMPLETE` for local frozen release registration and
verification; live Qwen adapter status remains `BLOCKED_QWEN_WEIGHTS_MISSING_LOCALLY`.
