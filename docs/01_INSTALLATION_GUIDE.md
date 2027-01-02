# 01 · Installation Guide

This guide walks a beginner through running **ToolGuard** and the validation scripts locally on Windows, macOS, or Linux. The seven offline research destinations and all verification scripts are CPU-only and offline; they require no API keys, no GPU, and no remote Git or cloud services.

> **V4 release-candidate note (2027-01-02).** The local Streamlit workflow below now includes eight destinations: the seven offline research pages plus the explicit opt-in **Live Playground** route. Live Playground requires a compatible CUDA GPU (>= 10 GB VRAM), pinned local `Qwen/Qwen2.5-3B-Instruct` weights, and explicit model-load confirmation; it fails closed on CPU-only hosts and has no CPU fallback. The default runtime profile remains `local_demo` (no API key, no network, execution disabled in shipped profiles). See [`LIVE_PLAYGROUND_GUIDE.md`](LIVE_PLAYGROUND_GUIDE.md) and [`INSTALLATION_AND_REPRODUCIBILITY.md`](INSTALLATION_AND_REPRODUCIBILITY.md). Docker image build remains unverified on this workstation because no Docker daemon is available.

## 1. Prerequisites

| Requirement | Recommendation |
|---|---|
| Python | 3.11–3.13; project validated locally with Python 3.13 |
| Operating system | Tested on Windows PowerShell; Python commands are portable |
| Disk | Enough space for the source tree plus authorized excluded artifacts (~164 MiB excluded locally); optional GPU live mode needs >= 12 GB free disk |
| Browser | Any modern browser for the Streamlit UI |
| Network | Not required at runtime after dependencies are installed |

The following local frozen artifacts must already exist in the project directory (they are delivered with the authorized local workspace):

- `data/processed/phase2_official_ast_v1.csv`
- `data/processed/phase2_official_ast_split_v1.csv`
- `data/raw/BFCL_ML_Project_V5_2/BFCL_Qwen25_V5_2_ALL_3975_COMPLETE.csv`
- `models/lightgbm/C_lightgbm.joblib`
- `models/phase3/selected_calibrator.joblib`
- `results/phase3/crc_threshold_results.csv`
- frozen Phase 2/3/4 manifests and results referenced by `src/gate/gate_config.py`

> **Do not** download or regenerate these files from scratch for this deliverable. ToolGuard verifies their SHA-256 hashes and fails loudly if they are missing or changed. For the full excluded-artifact inventory, expected hashes, and authorized provisioning steps, see [Artifacts and Data Setup](ARTIFACTS_AND_DATA_SETUP.md).

## 2. Open the project directory

PowerShell example:

```powershell
cd "path\to\SLM-ToolGate"
$env:PYTHONIOENCODING = "utf-8"
```

macOS/Linux example:

```bash
cd "/path/to/SLM-ToolGate"
export PYTHONIOENCODING=utf-8
```

## 3. Optional virtual environment

Using a virtual environment is recommended but not required if the current Python environment already has the dependencies.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

macOS/Linux activation:

```bash
source .venv/bin/activate
```

## 4. Install Python dependencies

```powershell
python -m pip install -r requirements.txt
```

Key pinned packages include NumPy, pandas, scikit-learn, LightGBM, joblib, matplotlib, scipy, Streamlit, PyYAML, pytest, requests, and notebook execution libraries (`nbformat`, `nbclient`, `nbconvert`).

Optional: `PyMuPDF` is only needed if you want to re-extract text from the preserved EDA PDF. The repository already includes `docs/references/EDA_Extracted_Text.txt`, so installation of PyMuPDF is not required to run ToolGuard.

## 5. Verify the installation

Run the fast environment/configuration checks first:

```powershell
python scripts\check_repository.py
python scripts\verify_artifacts.py
python scripts\verify_fresh_inference.py
```

Expected behavior:

- `check_repository.py` checks required structure, forbidden frameworks, docs links, config consistency, frozen integrity, and artifact manifest.
- `verify_artifacts.py` verifies every entry in `artifacts/manifest.json` against SHA-256 and byte size.
- `verify_fresh_inference.py` runs fresh inference on all 608 locked-test records and expects **0 decision mismatches** and **0 probability mismatches**.

## 6. Launch ToolGuard

```powershell
streamlit run app.py
```

If the `streamlit` command is not on your PATH:

```powershell
python -m streamlit run app.py
```

Streamlit prints a local URL, normally `http://localhost:8501`. Open it in your browser. To stop the server, press `Ctrl+C` in the terminal.

## 7. First successful run checklist

1. The app opens on **Overview** without an error banner.
2. The sidebar shows all eight ToolGuard destinations: Overview, Live Playground, Risk Assessment, Model Performance, Dataset Explorer, Methodology, Research Experiments, System Diagnostics. On a CPU-only host, Live Playground must show `GPU UNAVAILABLE` / `LIVE INFERENCE BLOCKED` and never load a CPU fallback model.
3. Go to **Risk Assessment** and click the verified preset `Load EXECUTE · java_10`.
4. The selected record is `java_10`; its label is **not** visible yet (`Ground truth hidden until inference`).
5. Click **RUN RISK ASSESSMENT**. You should see:
   - raw probability ≈ `0.150114`
   - calibrated `p_fail` ≈ `0.067227`
   - frozen threshold `λ = 0.175017`
   - decision **EXECUTE**
   - integrity verified and fresh/frozen comparison matched.
   - The ground truth remains hidden until you click **REVEAL RECORDED OUTCOME**; only then is `y_loss = 0` (success) displayed.
6. Go to **System Diagnostics** and confirm frozen integrity checks report `PASSED`. Optionally click **VERIFY COMPLETE LOCKED TEST** and confirm 0 mismatches across 608 rows.

## 8. Optional validation commands

```powershell
python scripts\run_tests.py
python -m compileall -q app.py src\slm_toolgate scripts
python scripts\smoke_test_streamlit.py
python scripts\run_notebooks.py
```

`scripts/run_notebooks.py` executes only the offline notebooks 01/02 by
default. Notebooks 03/04 require a CUDA GPU with pinned weights and are included
only with `--include-live` in a suitable GPU runtime. See
[05 · Reproducibility and Testing](05_REPRODUCIBILITY_AND_TESTING.md) and
[Installation and Reproducibility](INSTALLATION_AND_REPRODUCIBILITY.md) for
details and expected runtimes.

## 9. Data/licensing caution

The `data/`, `models/`, and `results/` directories are intentionally ignored by default in Git because benchmark-derived material may be restricted. Do not publish them remotely without checking upstream BFCL/Gorilla licensing and institutional policy. See [DATA_CARD.md](../DATA_CARD.md), [Artifacts and Data Setup](ARTIFACTS_AND_DATA_SETUP.md), and [04 · Data and Features](04_DATA_AND_FEATURES.md).

## 10. Next steps

- Learn every page in [02 · ToolGuard User Guide](02_TOOLGUARD_USER_GUIDE.md).
- Understand the method in [03 · System Guide](03_SYSTEM_GUIDE.md).
- If something fails, check [07 · Troubleshooting and FAQ](07_TROUBLESHOOTING_AND_FAQ.md).
