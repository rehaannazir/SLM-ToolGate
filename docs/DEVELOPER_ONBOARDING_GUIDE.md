# Developer Onboarding Guide

**Audience:** new contributors, maintainers, and reviewers working on
SLM-ToolGate / ToolGuard.
**Last updated:** 2027-01-02

Related documents: [Project Architecture](PROJECT_ARCHITECTURE.md) ·
[File Reference](FILE_REFERENCE.md) ·
[Installation and Reproducibility](INSTALLATION_AND_REPRODUCIBILITY.md) ·
[Reproducibility and Testing](05_REPRODUCIBILITY_AND_TESTING.md)

## 1. First 30 minutes

1. Read the [README](../README.md) for the project scope, frozen policy, and
   known limitations.
2. Read [Project Architecture](PROJECT_ARCHITECTURE.md) for the module boundaries
   and the frozen invariants.
3. If you need frozen benchmark/model/result artifacts, read
   [Artifacts and Data Setup](ARTIFACTS_AND_DATA_SETUP.md) and confirm you are
   authorized to use them. Do **not** add them to Git.
4. Set up the environment and verify the baseline:

```powershell
$env:PYTHONIOENCODING = "utf-8"
python -m pip install -r requirements.txt
python scripts/check_repository.py
python scripts/verify_artifacts.py
python scripts/verify_fresh_inference.py
python scripts/run_tests.py
```

If the authorized artifacts are absent, run the honest lightweight path:

```powershell
python scripts/check_repository.py --skip-artifact-checks
python -m pytest -q tests/test_toolguard_repository_static.py
```

## 2. Required environment

- Python **3.11–3.13** (validated on Windows with Python 3.13).
- Dependencies pinned in `requirements.txt` and `pyproject.toml`
  (`streamlit==1.52.2`, `lightgbm==4.7.0`, `pandas==2.3.3`, `numpy==2.3.4`,
  `scikit-learn==1.8.0`, etc.).
- `PYTHONIOENCODING=utf-8` on Windows to avoid console encoding artifacts when
  reading documentation or JSON.
- Offline work needs no GPU, API key, or network after installation.
- Live Qwen work needs a CUDA GPU with at least 10 GB VRAM, at least 12 GB free
  disk for pinned weights, and explicit access to the pinned model snapshots.
  The local workstation in this repository's validation history is CPU-only;
  live GPU execution is performed in Colab.

## 3. Where to start reading code

| If you want to change… | Start here |
|---|---|
| Page routing / navigation | `app.py`, `src/slm_toolgate/ui/navigation.py`, `ui/pages/__init__.py` |
| An offline page | `src/slm_toolgate/ui/pages/<page>.py` + its service modules |
| Frozen decision logic | `src/gate/risk_gate.py`, `src/gate/gate_config.py` (do not fork it) |
| Frozen-vector inference | `src/slm_toolgate/services/inference_service.py` |
| Live Playground orchestration | `src/slm_toolgate/services/live_playground.py`, `stage_events.py` |
| Live Playground UI | `src/slm_toolgate/ui/pages/live_playground.py`, `ui/cache.py` |
| Qwen adapter / parser | `src/slm_toolgate/adapters/local_hf.py`, `parsing.py`, `base.py` |
| Feature extraction | `src/slm_toolgate/features/extractor.py`, `embeddings.py` |
| Production pipeline | `src/slm_toolgate/services/production_inference.py` |
| Execution / audit | `src/slm_toolgate/execution/executor.py`, `worker.py`, `audit.py` |
| Monitoring / drift / registry / security | corresponding package under `src/slm_toolgate/` |
| Live demo CLI / notebook | `src/slm_toolgate/services/live_demo.py`, `scripts/run_live_demo.py`, `notebooks/04_...ipynb` |
| Colab launcher / diagnostics | `scripts/launch_live_playground_colab.py`, `scripts/diagnose_live_playground.py` |
| Validation / manifest | `scripts/repo_checks.py`, `scripts/check_repository.py`, `scripts/validate_project.py`, `scripts/build_artifact_manifest.py` |

## 4. Development rules that protect the release

### Hard frozen boundaries

- **Never** retrain, refit, re-split, relabel, regenerate, or overwrite frozen
  LightGBM Configuration C, the Platt calibrator, CRC policy/threshold, labels,
  splits, Phase 1–4 outputs, the 608 locked-test predictions, original metrics,
  V1/V2/V3 history artifacts, feature definitions, datasets, decision logic, or
  model/calibrator/CRC hashes.
- **Never** edit `src/gate/gate_config.py` hashes or the frozen snapshot to make
  a check pass. If a check fails, investigate and restore the artifact.
- `configs/*.yaml` may describe metadata for display, but frozen constants are
  checked against `src/gate/gate_config.py`; update both only if a genuine,
  approved metadata change is required, never to alter policy behavior.
- Do not force-add `data/`, `models/`, `results/`, or `*.zip`; they stay local
  and excluded for licensing caution.
- Do not place credentials, tokens, `.env`, or `.streamlit/secrets.toml` in the
  repository.
- Preserve `results/live_demo/` evidence and the archived
  `results/live_demo/live_demo_bundle.zip`. Build any new source bundle to a
  separate output path (for example `results/live_demo/release_bundle.zip`).

### Architecture rules

- UI imports presentation/service modules only. Never import `gate`, `joblib`,
  or `lightgbm` in `app.py` or `src/slm_toolgate/ui/`. Only
  `services/inference_service.py` may call `RiskGate.from_artifacts()`.
- Do not duplicate model/calibrator/threshold logic. Route all decisions through
  `RiskGate.evaluate()` (or `ProductionInferenceService`, which delegates to it).
- Keep `app.py` a thin router.
- Live feature extraction must stay fail-closed: all 18 statuses must be
  `COMPLETE` before scoring; approximate or partial features are never silently
  scored.
- Keep test adapters clearly flagged (`test_adapter=True` / labels) so their
  output is never presented as live Qwen inference.

## 5. Common commands

```powershell
$env:PYTHONIOENCODING = "utf-8"

# Full test suite (294 tests at the V4 release candidate)
python -m pytest -q

# Focused live / Playground tests
python -m pytest -q tests/test_live_playground.py tests/test_live_qwen_integration.py

# Repository checks (structure, links, secrets, boundary, config, frozen hash, manifest)
python scripts/check_repository.py

# Package/import/runtime/packaging validation (11 checks)
python scripts/validate_project.py

# Artifact manifest + fresh 608-row inference
python scripts/verify_artifacts.py
python scripts/verify_fresh_inference.py

# Streamlit server health smoke test
python scripts/smoke_test_streamlit.py

# Offline notebooks only (01, 02) in temporary copies
python scripts/run_notebooks.py

# Compile check
python -m compileall -q app.py src/slm_toolgate scripts tests
```

`scripts/run_notebooks.py` executes only the offline notebooks by default;
notebooks 03/04 require a CUDA GPU and pinned weights and should be run in a GPU
runtime (use `--include-live` only there). See
[Installation and Reproducibility](INSTALLATION_AND_REPRODUCIBILITY.md).

## 6. Adding or changing a page

1. Create/update `src/slm_toolgate/ui/pages/<page>.py` with a `render()` function
   that delegates data access to a service or cached read-only loader.
2. Register it in `src/slm_toolgate/ui/pages/__init__.py` and
   `src/slm_toolgate/ui/navigation.py`; add it to `REQUIRED_PATHS` in
   `scripts/repo_checks.py` if it is part of the required structure.
3. Add/extend tests in `tests/` and update relevant docs (`docs/02_TOOLGUARD_USER_GUIDE.md`,
   index, README if needed).
4. Rebuild the deterministic manifest only after intentional tracked edits:
   `python scripts/build_artifact_manifest.py`.
5. Run the full QA list. Never edit frozen hashes to hide a mismatch.

## 7. Editing documentation safely

- Use UTF-8-aware tools; PowerShell's default console encoding can mangle
  punctuation. Use `read`/`edit`/`write` tools or set
  `$env:PYTHONIOENCODING = "utf-8"`.
- Keep relative Markdown links valid; `scripts/check_repository.py` checks them.
- Do not overclaim: distinguish local/offline checks, deterministic test-adapter
  tests, server-side checks, archived notebook GPU evidence, and unverified
  browser/Playground live GPU behavior.
- Avoid labeling a frozen replay or manual security test as live Qwen output.

## 8. Working with notebooks and bundles

- Offline notebooks 01/02 are executed with `python scripts/run_notebooks.py`.
- Notebook 03 is a runtime preflight only; it does not call RiskGate or execute
  tools.
- Notebook 04 contains two mutually exclusive GPU routes: Route A Section 6
  (Streamlit server owns Qwen) and Route B Sections 7–10 (notebook kernel owns
  Qwen). Do not run both in one runtime.
- Build a fresh source bundle with
  `python scripts/build_live_demo_bundle.py --output <new-path>.zip`; it
  verifies frozen gate inputs and records per-file hashes in
  `LIVE_DEMO_BUNDLE_MANIFEST.json`. Do not overwrite archived evidence zips.
- When changing bundle contents, consider whether notebook cell 6's bundle
  validation list and manifest comparison need updating.

## 9. Debugging playbook

| Symptom | What to check |
|---|---|
| Missing artifact errors | Confirm authorized `data/`, `models/`, `results/` paths; run `verify_artifacts.py` |
| Frozen hash mismatch | Do not edit hashes; restore artifact; run `check_repository.py` |
| Streamlit won't start | `python -m streamlit run app.py`; check port and dependencies |
| Live Playground says GPU unavailable | CPU-only host or no CUDA; use GPU runtime with pinned weights |
| Live Playground stuck on loading | Run `scripts/diagnose_live_playground.py --server-mode inspect`; check launcher flags and browser proxy WebSocket status (local checks do not verify browser render) |
| Notebook bundle stale | Re-upload the newest bundle and rerun bundle cell; it auto-re-extracts stale trees |
| Live notebook route blocked | Confirm CUDA, pinned Qwen weights, pinned MiniLM cache; check preflight status |
| Example QA report drift | Read `docs/RELEASE_AND_VERSIONING.md` for current validation gates and the release proposal for exact command output; V1–V3 reports are historical and intentionally not rewritten |

## 10. Pull request and release gate

Before proposing a release:

1. All tests pass (`pytest -q`), repository checks pass (`check_repository.py`),
   and integrated validation passes (`validate_project.py`).
2. `verify_artifacts.py` matches after an intentional manifest rebuild; all 119
   frozen files are unchanged; 608-row fresh inference has 0 mismatches.
3. Documentation links and indexes are updated; new docs are registered in
   `docs/00_DOCUMENTATION_INDEX.md`.
4. Secret scan, diff check, notebook JSON/syntax, bundle/manifest consistency,
   and Streamlit smoke/startup checks are clean.
5. Owner approval is required before any staging, commit, tag creation, push,
   GitHub release, or visibility change. Do not run git write operations
   pre-approval.

See [Release and Versioning](RELEASE_AND_VERSIONING.md) for the formal release
sequence and tag policy.
