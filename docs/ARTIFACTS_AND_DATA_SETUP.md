# Artifacts and Data Setup

**Status:** Source-only GitHub checkout is **not fully runnable** for ToolGuard,
fresh inference, or the frozen research tests until authorized local artifacts
are provisioned. This is intentional because `data/`, `models/`, and `results/`
are excluded from Git for licensing and provenance caution.

## 1. What is excluded from Git

The current local snapshot (2027-01-02) contains 237 deterministic excluded files
under `data/`, `models/`, and `results/` (171,739,802 bytes; approximately
163.78 MiB), in addition to local caches, the external backup archive, and the
host-specific `schema_drift_summary.json`. They are listed in full with paths,
sizes, and SHA-256 values in
[`EXCLUDED_ARTIFACTS_INVENTORY.csv`](EXCLUDED_ARTIFACTS_INVENTORY.csv).

| Directory | Excluded files | Size | Contents |
|---|---:|---:|---|
| `data/` | 74 | 144,371,787 bytes | Raw BFCL-derived Qwen run files, audit/interim/processed cohorts, splits, and derived tables |
| `models/` | 13 | 18,265,112 bytes | Frozen LightGBM, Random Forest, Logistic Regression, and Phase 3 calibrator joblib artifacts |
| `results/` | 150 | 9,102,903 bytes | Frozen Phase 2–5 outputs, manifests, replays, comparison tables, figures data, validation outputs, `results/v3/`, and local `results/live_demo/` evidence/bundles |
| **Total** | **237** | **171,739,802 bytes** | All excluded from Git pending verified upstream permission |

The inventory includes every deterministic file under those directories,
including the archived local live-demo evidence and bundle archives. Python
caches (`__pycache__`, `*.pyc`) and the non-deterministic
`results/phase5/schema_drift/schema_drift_summary.json` are intentionally omitted
from the inventory because their bytes are host/test-run dependent (that summary
is also excluded from `artifacts/manifest.json`).

Also excluded from Git: Python caches, virtual environments, editor/OS files,
local logs/temp files, `.env`/secret files, all `*.zip` archives, and local
backup archives. None of those excluded caches or secrets are required to run
the app, and the archived `results/live_demo/live_demo_bundle.zip` and
`presentation_bundle.zip` must not be overwritten.

## 2. Key required paths and SHA-256 values

These are the core artifacts required for ToolGuard and the full validation
suite. All other excluded files and their hashes are in the inventory CSV.

| Expected path | Bytes | SHA-256 |
|---|---:|---|
| `data/processed/phase2_official_ast_v1.csv` | 812,558 | `8c9a838c3c285e4ce99ff858ceb1e52536a172e09a4b4cd3eb0c9c17a0fb86abd` |
| `data/processed/phase2_official_ast_split_v1.csv` | 105,059 | `787086867b9ff8f9ae34cb68d6a6416472c63e5741cc48bffd3fc5a83ddd25a1` |
| `data/raw/BFCL_ML_Project_V5_2/BFCL_Qwen25_V5_2_ALL_3975_COMPLETE.csv` | 13,455,279 | `46d460291bf7ed0a655a535ff453d88126003ecfe25add6e6764134b96969483` |
| `models/lightgbm/C_lightgbm.joblib` | 96,879 | `53f178c177df94aae1e47a4bbe087394f058639d492f25e5787d8506930d88b5` |
| `models/phase3/selected_calibrator.joblib` | 1,033 | `922024cc6138979e9d6c06cc24cdabd288d383ccb0e0860e0d1b11749bd70829` |
| `results/phase3/crc_threshold_results.csv` | 5,650 | `5768a655df58c834975ff2c0891e0a4d7616d7bfa41777c7e35ff6197e7e2426` |
| `results/phase3/manifest.json` | 8,470 | `22cfe7b4af588e14ed60a4465a861eb9f177b11a34ec77f94bb26c3d420d69fb` |
| `results/phase4/test_manifest.json` | 10,163 | `bb2fe211685fc664b4ec5ca4cf4efbc73d25d2d206a989e159172a0481416876` |
| `results/phase4/test_evaluation_predictions.csv` | 116,439 | `c4eba81fa65f8c950e1e981acac13725f4d252f94185fa024200fd6469f99a3c` |
| `results/phase4/test_selective_execution_metrics.csv` | 1,245 | `60ee6b86336428087ae452ad8ac80428941580ed7f36748b9919fef8daa611b7` |
| `results/gate/offline_replay_results.csv` | 80,422 | `d78f9de65a9a5231c4e67f0a4c48aa07bc47fc6daeb79238d7301a32641b3ac6` |
| `results/phase5/schema_drift/schema_drift_metrics.csv` | 3,182 | `69702bee8479d7f64f34ebe8cad2c25d82b68bde330e8b6db53bc8ec24e1e736` |
| `results/phase5/window_recalibration/window_recalibration_summary.csv` | 6,516 | `aa3241d98878d86cf5d0a14cb1eb2abf1e804fe6ae41f4790ef34dc7464ace3e` |
| `results/phase5/cross_model/cross_model_feasibility.json` | 3,921 | `478a5a13c1df4217cd4f5a913454c0032a6563e90a32833597ad262807b95b91` |

The authoritative frozen snapshot is defined in `src/gate/gate_config.py`: 119
Phase 1–4 files verified by `verify_all_frozen_artifacts()`. Deterministic
artifact-manifest checks cover these plus tracked reports/docs/code; the
host-specific `results/phase5/schema_drift/schema_drift_summary.json` is
intentionally excluded from the manifest and may change `disk_free_gb` when the
frozen schema-drift test runs.

## 3. Provisioning method

These artifacts are **not** publicly downloadable from this repository and must
not be force-added. Authorized provisioning options, in order of preference:

1. Restore an authorized copy of the original research workspace (or the
   maintainer's withheld artifact bundle) while preserving relative paths.
2. Restore from the institutional/archive copy approved for this project.
3. For upstream BFCL-derived raw inputs, obtain them directly under the
   upstream BFCL/Gorilla terms only after confirming license/provenance;
   then reproduce the frozen derived files exactly and verify hashes. Do not
   regenerate or regenerate-overwrite frozen files silently — any new run must
   be written separately and compared byte-for-byte before use.

Do not commit restored artifacts to this repository (`data/`, `models/`, and
`results/` are intentionally ignored). Do not redistribute them via GitHub
releases, issues, or pull requests without verified upstream permission.

## 4. Setup steps after cloning

```powershell
# 1. Clone and enter the source repository
git clone https://github.com/rehaannazir/SLM-ToolGate.git
cd SLM-ToolGate

# 2. Install dependencies
$env:PYTHONIOENCODING = "utf-8"
python -m pip install -r requirements.txt
```

3. Copy or restore the authorized `data/`, `models/`, and `results/` directories
   into the repository root, preserving paths such as
   `data/processed/phase2_official_ast_v1.csv` and
   `models/lightgbm/C_lightgbm.joblib`.
4. Verify every excluded file against
   [`EXCLUDED_ARTIFACTS_INVENTORY.csv`](EXCLUDED_ARTIFACTS_INVENTORY.csv), then
   run the built-in integrity checks:

```powershell
python scripts/verify_artifacts.py
python scripts/verify_fresh_inference.py
python scripts/check_repository.py
```

5. Launch ToolGuard (requires provisioned frozen data/model/results):

```powershell
streamlit run app.py
```

6. Run the full suite if desired:

```powershell
python scripts/run_tests.py
python scripts/smoke_test_streamlit.py
python scripts/run_notebooks.py
```

`scripts/run_notebooks.py` executes offline notebooks 01/02 by default;
notebooks 03/04 require CUDA and pinned weights and are opted into only with
`--include-live` in a provisioned GPU runtime.

### Verify inventory hashes before running

```powershell
@'
import csv, hashlib, pathlib, sys
rows = list(csv.DictReader(pathlib.Path("docs/EXCLUDED_ARTIFACTS_INVENTORY.csv").open(encoding="utf-8")))
missing = mismatched = 0
for row in rows:
    path = pathlib.Path(row["path"])
    if not path.exists():
        print("MISSING", path); missing += 1; continue
    if path.stat().st_size != int(row["size_bytes"]) or hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]:
        print("MISMATCH", path); mismatched += 1
print(f"checked={len(rows)} missing={missing} mismatched={mismatched}")
sys.exit(1 if missing or mismatched else 0)
'@ | python -
```

Expected output for the current snapshot: `checked=237 missing=0 mismatched=0`.

## 5. What works without excluded artifacts

| Command/workflow | Source-only checkout |
|---|---|
| `python scripts/check_repository.py --skip-artifact-checks` | Runs lightweight structure, links, config, secret, architecture checks |
| `pytest tests/test_toolguard_repository_static.py` | Static docs/config/repository tests pass; artifact-dependent tests skip/fail explicitly if selected |
| `python scripts/verify_artifacts.py` | **Fails** with missing manifest entries — expected and not disguised as success |
| `python scripts/verify_fresh_inference.py` | **Fails** without frozen data/model/results |
| `python scripts/run_tests.py` | Full research/artifact-dependent suite cannot be claimed; many tests require local artifacts |
| `streamlit run app.py` | App starts only far enough to report missing artifacts; offline pages are unavailable and Live Playground fails closed because frozen gate inputs/pinned weights are absent |
| GitHub Actions workflow | Runs lightweight checks and explicitly reports artifact-dependent checks as **not run** when artifacts are absent |

## 6. Licensing and provenance caution

- Original project code, documentation, and original figures are released under
  the MIT [`LICENSE`](../LICENSE).
- Third-party benchmark-derived data, model artifacts, and derived result tables
  are **not relicensed** and are **not cleared for public redistribution**.
- Upstream BFCL source JSON/checker provenance was not supplied; licensing
  terms and human label adjudication remain unresolved.
- `docs/references/EDA_Original_Report.pdf` was supplied externally for the
  project and is not covered by the MIT license for original project material.
  Confirm its terms before making the repository public.
- See [`DATA_CARD.md`](../DATA_CARD.md),
  [`docs/04_DATA_AND_FEATURES.md`](04_DATA_AND_FEATURES.md), and
  [`reports/GITHUB_RELEASE_AUDIT.md`](../reports/GITHUB_RELEASE_AUDIT.md).
