# Project Architecture

**Project:** SLM-ToolGate / ToolGuard
**Scope:** source layout, module boundaries, data/evidence flow, and the frozen
invariants that new code must preserve.
**Last updated:** 2027-01-02

Related documents: [System Guide](03_SYSTEM_GUIDE.md) ·
[Developer Onboarding Guide](DEVELOPER_ONBOARDING_GUIDE.md) ·
[File Reference](FILE_REFERENCE.md) ·
[Installation and Reproducibility](INSTALLATION_AND_REPRODUCIBILITY.md) ·
[Release and Versioning](RELEASE_AND_VERSIONING.md)

## 1. System at a glance

SLM-ToolGate has three cooperating layers:

1. **Frozen research pipeline (Phase 1–5).** Original scripts under `src/` and
   frozen artifacts under `data/`, `models/`, and `results/` produce the
   benchmark-derived cohort, grouped splits, model/calibration comparisons,
   group-CRC threshold, locked-test evaluation, and exploratory diagnostics.
   These artifacts are read-only inputs to the application; nothing in the
   application or release tooling retrains, refits, re-splits, relabels, or
   rewrites them.
2. **Operational ML layer (V3).** Python packages under `src/slm_toolgate/`
   implement exact 18-feature extraction, local-only Qwen generation adapter,
   parser/span helpers, controlled allowlisted execution with a fresh worker
   subprocess, append-only model registry, monitoring, drift detection,
   security profiles/guards, adjudication infrastructure, and a production
   inference service.
3. **ToolGuard presentation layer.** A thin `app.py` Streamlit router plus
   `ui/` modules renders eight destinations: seven offline research destinations
   and the explicit opt-in **Live Playground** live route.

The single source of truth for an `EXECUTE`/`ABSTAIN` decision is the frozen
`src/gate/risk_gate.py` `RiskGate`, which loads the frozen LightGBM
Configuration C pipeline, frozen Platt calibrator, and frozen group-CRC
threshold table from `results/phase3/crc_threshold_results.csv`.

## 2. Frozen policy and invariants

| Item | Frozen value |
|---|---|
| Model | LightGBM Configuration C, 18 features |
| Model SHA-256 | `53f178c177df94aae1e47a4bbe087394f058639d492f25e5787d8506930d88b5` |
| Calibrator | Platt (`models/phase3/selected_calibrator.joblib`) |
| Calibrator SHA-256 | `922024cc6138979e9d6c06cc24cdabd288d383ccb0e0860e0d1b11749bd70829` |
| CRC results SHA-256 | `5768a655df58c834975ff2c0891e0a4d7616d7bfa41777c7e35ff6197e7e2426` |
| Policy | `group_crc_alpha_0.05` |
| Alpha | `0.05` |
| Lambda | `0.17501723653727247` |
| Loss unit | `near_duplicate_groups` |
| Decision rule | Execute iff calibrated `p_fail <= lambda`; otherwise `ABSTAIN` |
| Frozen Phase 1–4 snapshot | 119 files verified by `src/gate/gate_config.py` |
| Pinned live model | `Qwen/Qwen2.5-3B-Instruct` revision `aa8e72537993ba99e69dfaafa59ed015b17504d1`, FP16 CUDA, no CPU fallback |
| Pinned embedder | `sentence-transformers/all-MiniLM-L6-v2` revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`, local files only |

Architectural invariants:

- UI modules never import `gate`, `joblib`, or `lightgbm`, and never load
  `.joblib` artifacts directly. `scripts/repo_checks.py` enforces this.
- Only `src/slm_toolgate/services/inference_service.py` calls
  `RiskGate.from_artifacts()`; `production_inference.py` obtains the gate via
  `get_risk_gate()`.
- Live extraction is fail-closed: `ProductionInferenceService` requires all 18
  features to have status `COMPLETE` before calling `RiskGate.evaluate()`.
  Precomputed frozen-vector replay remains exact for all 608 locked-test rows.
- `configs/*.yaml` mirror frozen gate constants for display/tooling and are
  checked at runtime by `slm_toolgate.config.validate_config_consistency()`.
- One process owns one pinned Qwen instance. Route A (Streamlit Live
  Playground) and Route B (notebook kernel `adapter.load()`) are mutually
  exclusive in the same GPU runtime.

## 3. Repository layout

```text
app.py                          Thin Streamlit router and page dispatch
configs/                        project/model/features/crc/runtime_profiles YAML
src/gate/                       Frozen RiskGate implementation and gate_config hashes
src/slm_toolgate/               Application, service, operational ML, and UI packages
src/*.py                        Frozen Phase 1–5 research and V3 runner scripts
scripts/                        Validation, manifest, bundle, diagnostics, launch, ops helpers
tests/                          Unit/integration/static test modules
notebooks/                      Offline review notebooks + GPU preflight/live demo notebooks
artifacts/                      Deterministic artifact manifest + immutable model registry
adjudication/                   Blank human-review template, register, rubric, label dir
docs/                           Guides, index, version/release notes, references, screenshots
reports/                        Frozen research reports + V2/V3/V4 audit and verification reports
data/, models/, results/        Authorized local artifacts (ignored by Git; licensing caution)
```

Detailed per-file descriptions are in [FILE_REFERENCE.md](FILE_REFERENCE.md).

## 4. Offline ToolGuard flow

```text
app.py
  -> ui/theme.py (CSS) + ui/navigation.py (8 destinations, sidebar policy)
  -> ui/pages/<destination>.py
       -> ui/cache.py (cached config/data/metrics/figures and single Playground runtime)
       -> ui/state.py (label-safe inference/reveal transitions)
       -> ui/components/* (layout, features, figures, result)
       -> services/*
            dataset_service.py     frozen summaries and verified presets
            evaluation_service.py  frozen metric tables and JSON reports
            integrity_service.py   frozen gate verification + manifest verification
            system_service.py      availability, dependencies, docs catalog
            inference_service.py   exact 18-feature vector -> RiskGate.evaluate()
            live_playground.py     Streamlit-independent live orchestration
       -> data/data_repository.py  read-only data access + redaction + explicit reveal
       -> config/settings.py       YAML settings + consistency validation
       -> analytics/*              chart transforms and shared Plotly styling
```

**Label-safe Risk Assessment:** `get_public_record()` removes labels and ground
truth. `run_fresh_inference()` delegates to `RiskGate.evaluate()` and compares
against the frozen Phase 4 row. `reveal_ground_truth()` is reached only through
`ui/state.py` after explicit reveal, and switching records clears both
inference and revealed outcome.

## 5. Live routes and verification boundaries

### Route A — Streamlit Live Playground

```text
arbitrary user text
  -> ui/pages/live_playground.py (banner, explicit LOAD, query form, six tabs)
  -> ui/cache.py (single cached PlaygroundRuntime)
  -> services/live_playground.py (pipeline stages, stage events, evidence dict)
  -> adapters/local_hf.py (pinned Qwen FP16 CUDA, local_files_only)
  -> adapters/parsing.py (strict <tool_call> parser + malformed diagnostics)
  -> features/extractor.py + features/embeddings.py (exact 18 features, fail-closed statuses)
  -> services/production_inference.py (feature status gate -> frozen RiskGate)
  -> execution/executor.py + worker.py (allowlisted pure handlers, only on EXECUTE)
  -> monitoring/monitoring.py + execution/audit.py (JSONL monitoring and audit)
```

The page fails closed when CUDA or pinned weights are unavailable. Local tests
and diagnostics cover the server-side pipeline, UI wiring, test-adapter paths,
health, HTML shell, static assets, launcher flags, and a loopback WebSocket
handshake with a proxy-style mismatched `Origin`. The browser Colab port-proxy
iframe render and live GPU Playground inference path are not independently
verified in this workspace. The archived T4 evidence is for the notebook/kernel
route (Route B), not proof that the Playground page executed live inference.

### Route B — Notebook kernel live demo

`notebooks/03_SLM-ToolGate_Qwen25_3B_Runtime_Preflight.ipynb` verifies pinned
model load and one generation only. `notebooks/04_SLM-ToolGate_Live_Qwen_Demo.ipynb`
runs the full pipeline in one GPU kernel via `services/live_demo.py`, with
scenario A live, scenario B manual security test (not Qwen), and scenario C
either a live abstain or an explicitly labelled frozen replay. The archived
`results/live_demo/` evidence comes from this Route B T4 run.

`scripts/launch_live_playground_colab.py` starts the loopback-only Streamlit
server for Route A; `scripts/diagnose_live_playground.py` performs layered
server/runtime checks; `scripts/run_live_demo.py` exposes the notebook/CLI
pipeline with an honest `--status-only` probe.

## 6. V3 operational modules

| Module | Role | Default posture |
|---|---|---|
| `features/` | Exact 18-feature extraction, MiniLM embedding backend, per-feature statuses | All 18 definitions `COMPLETE`; fail-closed gate preserved |
| `adapters/` | Local-only Qwen Transformers adapter, base contracts, V5.2 parser/span helpers | No downloads by default; refuses missing weights or CUDA |
| `adjudication/` | Review schemas, validation, Cohen kappa, Krippendorff alpha | Blank template only; no labels invented |
| `execution/` | Allowlist-only controlled executor, worker subprocess, audit log | Shipped profiles disable execution; not an OS sandbox |
| `registry/` | Hash-verified append-only frozen model registry | One frozen model entry |
| `monitoring/` | Privacy-preserving prediction event store and alerts | No raw prompt/schema/response storage |
| `drift/` | PSI, KS, missing-rate delta, schema-signature drift | Heuristic monitoring aids only |
| `security/` | Runtime profiles, request limits, API key, rate limiting | `local_demo` default, offline |
| `services/production_inference.py` | Extraction + status gate + frozen RiskGate + monitoring + optional execution | Blocks any non-`COMPLETE` feature |
| `services/v3_service.py` | Read-only summaries for V3 status in UI | Read-only |

## 7. Research pipeline (frozen, not rerun by ToolGuard)

- **Phase 1–2:** dataset audits, integrity/leakage checks, grouped near-duplicate
  cohort and split creation, LightGBM/Random Forest/Logistic Regression
  comparisons.
- **Phase 3:** probability calibration selection (raw/Platt/isotonic) and
  group-level conformal risk control threshold selection on the calibration
  partition.
- **Phase 4:** locked-test descriptive evaluation (608 rows) and manifests.
- **Phase 5:** synthetic feature-level schema drift (5A), window recalibration
  diagnostics (5B), and historical blocked cross-model check (5C).
- **V3 isolated research:** 1,000-split repeated-split audit under
  `results/v3/stage3_repeated_splits/`, plus Stage 4 `BLOCKED` and Stage 5
  `DEFERRED` status records with zero predictions.

The frozen Phase 1–4 snapshot is verified by `verify_all_frozen_artifacts()`; the
119 file count and hashes must never be edited to accommodate a change.

## 8. Data and artifact boundary

- `data/`, `models/`, `results/`, and `*.zip` are intentionally ignored by
  `.gitignore` because benchmark-derived material is not cleared for public
  redistribution.
- `artifacts/manifest.json` is a deterministic SHA-256/size manifest covering
  frozen artifacts, supported outputs, reports, app code, configs, docs,
  notebooks, scripts, tests, and repository metadata. The host-specific
  `results/phase5/schema_drift/schema_drift_summary.json` is intentionally
  excluded because its `disk_free_gb` field changes with the host/test run.
- `artifacts/model_registry/registry.json` is append-only and hash-verified.
- Original code, documentation, and original figures are MIT-licensed;
  third-party benchmark-derived data, model artifacts, and derived result files
  are not relicensed. `docs/references/EDA_Original_Report.pdf` was supplied
  externally and its terms still require owner confirmation.

## 9. Non-goals and claim boundaries

- The offline destinations do not generate Qwen responses or execute tools.
- The Live Playground is an explicit opt-in route requiring CUDA and pinned
  weights; it is not a per-call safety guarantee and its process isolation is
  not a full OS/container sandbox.
- No deployment guarantee is claimed from one frozen locked-test split; group
  CRC does not control the conditional failure rate among executed calls.
- No production certification, Docker image build claim, or browser Colab
  verification is made unless separately executed and recorded.
