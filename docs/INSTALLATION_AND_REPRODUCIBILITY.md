# Installation and Reproducibility

**Project:** SLM-ToolGate / ToolGuard
**Scope:** complete local installation, artifact provisioning, deterministic
verification, notebook/bundle reproduction, and optional GPU live routes.
**Last updated:** 2027-01-02

Related documents: [Installation Guide](01_INSTALLATION_GUIDE.md) ·
[Artifacts and Data Setup](ARTIFACTS_AND_DATA_SETUP.md) ·
[Reproducibility and Testing](05_REPRODUCIBILITY_AND_TESTING.md) ·
[REPRODUCIBILITY.md](../REPRODUCIBILITY.md) ·
[Live Playground Guide](LIVE_PLAYGROUND_GUIDE.md)

## 1. Two installation modes

| Mode | Needs | What runs |
|---|---|---|
| **Offline frozen mode** (default) | Python 3.11–3.13 + pinned deps + authorized local `data/`, `models/`, `results/` | Offline ToolGuard destinations, frozen research verification, 608-row fresh inference, full test suite, notebooks 01/02 |
| **GPU live mode** (optional) | CUDA GPU (>= 10 GB VRAM, >= 12 GB free disk), network only for pinned model download, Colab or compatible environment | Live Playground Route A (Streamlit server owns Qwen) or notebook Route B (kernel owns Qwen), never both in one runtime |

The online model download is only for the pinned snapshots:
`Qwen/Qwen2.5-3B-Instruct` revision
`aa8e72537993ba99e69dfaafa59ed015b17504d1` and
`sentence-transformers/all-MiniLM-L6-v2` revision
`1110a243fdf4706b3f48f1d95db1a4f5529b4d41`. Model weights are never added to
the repository or source bundle.

## 2. Source-only checkout vs authorized workspace

`data/`, `models/`, `results/`, and `*.zip` are ignored by `.gitignore` for
licensing/provenance caution. A fresh clone therefore contains source, docs,
reports, configs, tests, and metadata but **not** the frozen benchmark-derived
artifacts or model files. Provision them from an authorized copy as described
in [Artifacts and Data Setup](ARTIFACTS_AND_DATA_SETUP.md); never force-add them
to Git.

Verify the excluded inventory after provisioning:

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

The inventory deliberately omits the host-specific
`results/phase5/schema_drift/schema_drift_summary.json` because its
`disk_free_gb` field changes with the host/test run; that file is also excluded
from `artifacts/manifest.json`.

## 3. Install dependencies

```powershell
$env:PYTHONIOENCODING = "utf-8"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Pinned key versions: pandas 2.3.3, NumPy 2.3.4, scikit-learn 1.8.0, LightGBM
4.7.0, joblib 1.5.3, matplotlib 3.10.8, SciPy 1.16.3, Streamlit 1.52.2, Plotly
6.5.0, PyYAML 6.0.3, pytest 9.1.0, requests 2.32.5, nbformat 5.10.4, nbclient
0.10.2, nbconvert 7.16.6. Optional: PyMuPDF 1.26.7 for re-extracting text from
the preserved EDA PDF (pre-extracted text is already shipped).

For the GPU live route, the Colab notebooks install pinned runtime deps while
leaving Colab's CUDA PyTorch intact (`transformers>=4.45,<5`, `accelerate>=1.6`,
`huggingface_hub>=0.30`, `safetensors>=0.4` plus pinned project deps). Local
validation history used CPU-only `torch 2.9.1+cpu`.

## 4. Verify frozen artifacts and inferred values

```powershell
python scripts\verify_artifacts.py
python scripts\verify_fresh_inference.py
python scripts\check_repository.py
python scripts\validate_project.py
```

Expected checks:

- `verify_artifacts.py`: every entry in `artifacts/manifest.json` matches
  SHA-256 and byte size.
- `verify_fresh_inference.py`: all 608 locked-test IDs match frozen Phase 4
  with 0 decision mismatches and 0 probability mismatches (tolerance `1e-6`;
  current outputs match exactly).
- `check_repository.py`: 8/8 checks (required structure, no forbidden
  frameworks, documentation links, no local secrets, UI architecture boundary,
  config consistency, frozen artifact integrity, artifact manifest).
- `validate_project.py`: 11/11 checks (compile, imports, repo checks, registry,
  Stage 3 repeated splits, adjudication infrastructure, feature extractor,
  runtime profiles, Docker asset syntax with build status, fresh 608-row
  inference, packaging metadata). Docker reports
  `SYNTAX_VALIDATED_BUILD_UNVERIFIED` on hosts without a reachable daemon.

Frozen gate constants and hashes:

- LightGBM Configuration C:
  `53f178c177df94aae1e47a4bbe087394f058639d492f25e5787d8506930d88b5`
- Platt selected calibrator:
  `922024cc6138979e9d6c06cc24cdabd288d383ccb0e0860e0d1b11749bd70829`
- CRC results:
  `5768a655df58c834975ff2c0891e0a4d7616d7bfa41777c7e35ff6197e7e2426`
- Policy `group_crc_alpha_0.05`, alpha `0.05`, lambda
  `0.17501723653727247`, 18 features, 119 frozen Phase 1–4 files.

## 5. Launch ToolGuard (offline destinations)

```powershell
streamlit run app.py
```

Open `http://localhost:8501`. First-run check:

1. Overview loads without an error banner.
2. Sidebar shows eight destinations grouped under Workspace, Research, System.
3. Risk Assessment -> preset `java_10` -> **RUN RISK ASSESSMENT** shows raw
   `0.150114`, calibrated `0.067227`, lambda `0.175017`, `EXECUTE`, fresh/frozen
   match, and hidden ground truth until **REVEAL RECORDED OUTCOME**.
4. System Diagnostics -> integrity PASSED; optional **VERIFY COMPLETE LOCKED
   TEST** shows 0 mismatches across 608 rows.

The Live Playground destination will show `GPU UNAVAILABLE` /
`LIVE INFERENCE BLOCKED` on a CPU-only host; that is expected fail-closed
behavior.

## 6. Full test and QA suite

```powershell
python scripts\run_tests.py
python scripts\smoke_test_streamlit.py
python -m compileall -q app.py src\slm_toolgate scripts tests
```

At the V4 release candidate, the full suite has **294 passing tests** (research
phase tests, ToolGuard app/service/architecture/static tests, V3 operational
tests, and live/Playground deterministic integration tests). Notebook 01 is
shipped with stored outputs; notebook 02 also has stored outputs. Notebook check:

```powershell
python - <<'PY'
from pathlib import Path
import nbformat
for path in sorted(Path("notebooks").glob("*.ipynb")):
    nb = nbformat.read(path, as_version=4)
    errors = [o for c in nb.cells if c.cell_type == "code" for o in c.get("outputs", []) if o.get("output_type") == "error"]
    assert not errors, f"{path} has stored error outputs"
    print("OK", path, len(nb.cells), "cells")
PY
```

### Offline notebook execution

```powershell
python scripts\run_notebooks.py
```

By default this re-executes only `notebooks/01_toolguard_walkthrough.ipynb` and
`notebooks/02_evaluation_evidence_review.ipynb` in temporary copies with
`nbclient`. Notebooks 03 and 04 require CUDA and pinned weights; run them in a
GPU runtime, not on the CPU offline host (`--include-live` includes them when a
GPU environment is available).

## 7. Deterministic reproducibility protocol

- **Seeds:** frozen Phase 2/3 split and CV seeds as recorded in
  `REPRODUCIBILITY.md`; Phase 5A seed `20261230`; Phase 5B seed formula
  `20261230 + 10000*k + 2*repeat + stream`.
- **Frozen model/calibrator:** LightGBM C and Platt calibrator are loaded
  as-is; no runtime or refit code exists in ToolGuard.
- **Frozen inference:** repeated fresh inference for the same recorded vector is
  deterministic (identical raw/calibrated probabilities and decision; latency
  varies).
- **Frozen integrity:** `src/gate/gate_config.py` verifies the 119-file Phase
  1–4 snapshot; `artifacts/manifest.json` verifies deliverable files.
- **Manifest rebuild:** only after intentional tracked-file edits:

```powershell
python scripts\build_artifact_manifest.py
python scripts\verify_artifacts.py
```

Never rebuild to hide a frozen artifact mismatch.

- **Existing research commands (preserved, frozen):**

```powershell
python -m pytest -q
python src\run_project_pipeline.py
python src\run_phase5_pipeline.py
```

ToolGuard validation does not require rerunning Phase 5 generation; it reads
frozen outputs. The Stage 3 repeated-split audit runs separately via
`python src\run_repeated_split_analysis.py` and writes only under
`results/v3/stage3_repeated_splits/`.

## 8. Live GPU reproducibility (optional)

### 8.1 Build a fresh source bundle locally

```powershell
python scripts\build_live_demo_bundle.py --output results\live_demo\release_bundle.zip
```

The builder verifies `verify_gate_frozen_inputs()` before writing and records
per-file SHA-256/size in `LIVE_DEMO_BUNDLE_MANIFEST.json`. It includes source,
configs, live scripts, notebook 04, live docs, and only the minimal frozen
processed artifacts required by the frozen gate; it contains no Qwen/MiniLM
weights and no raw benchmark bundle. The archived
`results/live_demo/live_demo_bundle.zip` and prior
`results/live_demo/presentation_bundle.zip` remain untouched; always upload the
newest bundle for a new session.

### 8.2 Route A — Live Playground Streamlit server

Run notebook 04 sections 1–5 in a GPU runtime, then its launcher cell (or run
`scripts/launch_live_playground_colab.py`) to start the loopback-only server on
`127.0.0.1:8501` with proxy-compatible flags. The Streamlit process maintains
one cached runtime and loads pinned Qwen only after **LOAD PINNED QWEN MODEL**.
Run `scripts/diagnose_live_playground.py --server-mode inspect` for layered
runtime/server diagnostics. Browser Colab port-proxy iframe rendering and live
Playground inference are not verified by local checks; observe them in the GPU
runtime before demonstrating them.

### 8.3 Route B — notebook kernel live demo

Run notebook 04 sections 7–10 in a separate GPU runtime (do not run Route A and
Route B in same runtime). It runs scenario A live, scenario B manual security
test, and scenario C live abstain or explicitly labelled frozen replay, writing
evidence under `results/live_demo/`. The archived T4 evidence in
`results/live_demo/` is from this Route B path (notebook request
`live-demo-A-797c3fe80d`).

### 8.4 Honest verification boundary

- Local CPU checks and deterministic fake-tensor tests do **not** prove live
  Qwen inference.
- Archived T4 evidence proves the notebook/kernel live path on 2026-12-31.
- Server-side Playground checks prove health, HTML shell, static assets, launcher
  flags, and a loopback WebSocket handshake with proxy-style mismatched `Origin`;
  they do not prove browser iframe rendering or live GPU Playground execution.
- Docker image build remains unverified on this host; only asset syntax was
  validated.

## 9. CI behavior

`.github/workflows/python-tests.yml` runs CPU-only with no secrets or live
Qwen/Llama inference. When authorized `data/`, `models/`, `results/` are absent
from the checkout, it runs lightweight structural/config/docs/static checks and
the static ToolGuard tests, validates notebook JSON/syntax, and explicitly
prints a NOT RUN notice for artifact-dependent tests, manifest, fresh
inference, and Streamlit smoke. It never claims those checks passed without the
artifacts.
