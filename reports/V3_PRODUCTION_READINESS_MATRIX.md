# V3 Production Readiness Matrix

**Assessment date:** 2026-12-30  
**Scope:** Local Windows workstation, CPU-only, Python 3.13.5.  
**Status vocabulary:** `COMPLETE`, `PARTIAL`, `BLOCKED`, `DEFERRED`, `FAILED`,
`NOT_APPLICABLE` (defined in
[`ADVANCEMENT_BASELINE_AUDIT.md`](ADVANCEMENT_BASELINE_AUDIT.md)).

## Overall classification

**Classification: local operational reference system; live Qwen tool-gate
system NOT verified; not cleared for production deployment.**

The three classifications are kept distinct:

| Classification | Result |
|---|---|
| **ACADEMIC RESEARCH PROJECT COMPLETE** | **YES (`COMPLETE`)** for in-scope deliverables: frozen V1/V2 Phase 1–5 corpus preserved; Stage 3 repeated-split audit `COMPLETE`; exact 18-feature extractor verified all `COMPLETE`; operational V3 implementation and verification completed. Live Stage 4 Qwen run `BLOCKED` and real human adjudication `BLOCKED` are external-resource dependencies; Stage 5 Llama is `DEFERRED` by single-model scope. Zero fabricated outputs. |
| **LIVE QWEN TOOL-GATE SYSTEM VERIFIED** | **NO (`BLOCKED`)**: no local Qwen weights, CPU-only host, 0 live Qwen predictions. Synthetic-trace pipeline tests are not live Qwen evidence. |
| **PRODUCTION READY** | **NO**: local controls pass, but live Qwen execution, human adjudication, Docker runtime, load testing, and licensing gates remain open. |

The frozen research pipeline, exact 18-feature extraction, fail-closed live
integration, security guardrails, process-isolated allowlisted execution,
monitoring, registry, tests, and documentation are implemented and locally
validated. Production clearance is withheld because the following remain
blocked or unverified: real human adjudication labels, live local Qwen
generation (missing weights/GPU), Docker image build (daemon unavailable),
sustained traffic/load testing, and benchmark licensing/provenance for public
redistribution. See [`V3_FINAL_GAP_AUDIT.md`](V3_FINAL_GAP_AUDIT.md) and the
verification reports under `reports/v3/` for evidence.

## Capability matrix

| Capability | Status | Evidence | Remaining gate / blocker |
|---|---|---|---|
| Frozen model, calibrator, and CRC policy preserved | `COMPLETE` | `src/gate/gate_config.py` frozen snapshot; 119/119 frozen files verified; 608/608 locked-test predictions reproduced exactly with 0 decision/probability mismatches. | None. |
| Reproducible validation and packaging metadata | `COMPLETE` | `pyproject.toml` 3.0.0; `scripts/validate_project.py`, `scripts/check_repository.py`, `scripts/verify_artifacts.py`, `scripts/verify_fresh_inference.py`; full pytest and wheel clean-install results in `reports/FINAL_COMPLETION_AUDIT.md`. | None. |
| Stage 3 repeated-split sensitivity audit | `COMPLETE` | 1,000 group-disjoint splits; `results/v3/stage3_repeated_splits/`; `reports/REPEATED_SPLIT_ANALYSIS_REPORT.md`. | Descriptive research only; not a new deployment guarantee. |
| Exact 18-feature extraction | `COMPLETE` | All 18/18 `COMPLETE`. Recovered exact V5.2 notebook formulas for `arg_grounding_frac` (`3,175/3,175` present exact, 0 missing-pattern mismatches) and `query_tool_cosine` (`3,134/3,134` within `1e-6`, MAE `8.05e-8`, max abs error `5.30e-7`, 0 missing-pattern mismatches); structural counts `3,975/3,975` exact; schema alignment `3,175/3,175` exact; `schema_complexity`/`argument_count_ratio` `3,134/3,134` within `1e-12`; recorded replay `71,550` checks, 0 mismatches. See `reports/v3/COMPLETE_FEATURE_VERIFICATION.md`. | Token aggregates verified by contract tests and coverage because raw master stores aggregates only (trace-absent). |
| Live Qwen schema-drift inference | `BLOCKED` | `results/v3/stage4_qwen_schema_drift/status.json`: `BLOCKED`, 0 predictions, `experiment_executed=false`; runner and local-only adapter implemented and unit-tested. See `reports/v3/QWEN_SCHEMA_DRIFT_RESULTS.md`. | Qwen weights absent locally (tokenizer/config only, 0 bytes), CPU-only host; requires authorized weights and controlled runtime. |
| Live Llama cross-model inference | `DEFERRED` | `results/v3/stage5_llama_cross_model/status.json`: `DEFERRED`, 0 predictions; exact decision `DEFERRED — Single-model research scope selected for this release.` See `reports/v3/STAGE5_LLAMA_CROSS_MODEL.md`. | Out of scope for single-model Qwen release; no implementation/download/run. |
| Human adjudication results | `BLOCKED` | `reports/v3/ADJUDICATION_STATUS.md`: 0 labels, 0 reviewers, 0 items; `Krippendorff alpha = None`, pairwise kappa `{}`. See `reports/v3/HUMAN_ADJUDICATION_COMPLETION.md`. | Real independent reviewers must label the 40-item pilot; no labels may be invented. |
| Adjudication infrastructure and review interface | `COMPLETE` | `src/slm_toolgate/adjudication/`, `adjudication/`, agreement CLI, Streamlit **V3 — Adjudication review** tab; validation/agreement/UI tested. | Operational use depends on human reviewer participation. |
| Production inference service | `COMPLETE` (local integration; live Qwen path blocked) | `src/slm_toolgate/services/production_inference.py`; precomputed replay and fully traced live path tested. Any non-`COMPLETE` extraction status fails closed before scoring (`partial_or_unverified_features_blocked`) with no decision/probability, no monitoring event, no execution. See `reports/v3/END_TO_END_PIPELINE_VERIFICATION.md`. | Live Qwen generation requires model weights/runtime; no sustained production traffic validation. |
| Controlled tool execution | `COMPLETE` (disabled by default) | `src/slm_toolgate/execution/`; allowlist-only pure handlers, `EXECUTE` gating, schema validation, recursive `max_string_length` enforcement, timeout/error handling, redacted JSONL audit; tested. | Only local pure handlers; no external side-effecting tools; execution disabled in all shipped profiles pending explicit authorization. |
| Execution timeout isolation | `COMPLETE` (process isolation) | Each allowed call runs in a fresh killable subprocess via `src/slm_toolgate/execution/worker.py` with minimal child environment, temp cwd, killable timeout, bounded output (`max_output_bytes`), fail-closed rejection of non-importable handlers, audit `isolation=process`. | Residual boundary: not an OS/container namespace sandbox; stronger sandboxing required before any side-effecting/external tool is authorized. |
| Runtime security profiles and input guards | `COMPLETE` | `configs/runtime_profiles.yaml`, `src/slm_toolgate/security/`; API-key auth, rate limits, payload depth/size/string limits, log sanitization; tested. See `reports/v3/SECURITY_CONFIGURATION_AUDIT.md`. | Production secrets management and external identity integration are outside local scope. |
| Immutable model registry | `COMPLETE` | `artifacts/model_registry/registry.json`; 1/1 frozen release entry verified (`ok=true`); all-18 `COMPLETE` feature metadata; `model_adapter_status=BLOCKED_QWEN_WEIGHTS_MISSING_LOCALLY`; append-only/idempotent registration and tamper detection tested. See `reports/v3/MODEL_REGISTRY_VERIFICATION.md`. | New releases require explicit new registry entries and governance approval. |
| Monitoring and alerting | `COMPLETE` (local) | `src/slm_toolgate/monitoring/`; privacy-preserving JSONL store, summaries, alert thresholds; blocked requests produce no event; tested. See `reports/v3/MONITORING_AND_DRIFT_VERIFICATION.md`. | Production aggregation/retention/alert routing `DEFERRED`. |
| Drift detection | `COMPLETE` (local heuristic) | `src/slm_toolgate/drift/`; PSI, KS, missing-rate delta, schema-signature drift; tested. | Heuristic monitoring aids without ground-truth labels; thresholds require operational calibration. |
| Streamlit ToolGuard UI | `COMPLETE` | Seven-page navigation unchanged; V3 research completion, adjudication review, and operations tabs; AppTest and server smoke tests pass. See `reports/v3/TOOLGUARD_UI_VERIFICATION.md`. | UI remains local/read-only for recorded vectors; not a multi-user hosted service. |
| Docker container packaging | `PARTIAL` | `Dockerfile`, `docker-compose.yml`, `.dockerignore`, `scripts/healthcheck.py`; syntax/structure validated; non-root, read-only, dropped capabilities, loopback-only port. See `reports/v3/PACKAGING_AND_DEPLOYMENT_VERIFICATION.md`. | Local Docker daemon unavailable; image build and container runtime unverified. |
| Public redistribution / licensing | `BLOCKED` | `DATA_CARD.md`, `docs/ARTIFACTS_AND_DATA_SETUP.md`; `data/`, `models/`, `results/` excluded from Git; source-only repository. See `reports/v3/DATA_AND_MODEL_PROVENANCE.md`. | BFCL/Gorilla provenance and reference-PDF redistribution terms unresolved. |
| Cloud deployment / hosted scaling | `NOT_APPLICABLE` | Explicit local-development scope; no cloud/GitHub operations. | Out of scope for this deliverable. |
| Sustained production traffic / load validation | `DEFERRED` | No production traffic environment in this local cycle. | Requires a designated deployment environment and authorization. |
| Benchmark fairness/licensing review of model deployment | `BLOCKED` | Data governance documented; benchmark proxies remain a known feature risk. | Requires governance/legal review and additional validation before any deployment claim. |

## Production gates

| Gate | Status | Requirement |
|---|---|---|
| G1 Frozen policy integrity | `COMPLETE` | Verified by frozen snapshot (119/119) and exact 608-row replay. |
| G2 Extractor verification | `COMPLETE` | All 18/18 features `COMPLETE` with exact notebook-provenance verification; fail-closed all-`COMPLETE` gate remains enforced. |
| G3 Real model execution | `BLOCKED` | Provide authorized local Qwen weights and runtime; run Stage 4 without fabricating outputs. Stage 5 Llama deferred by scope. |
| G4 Human adjudication | `BLOCKED` | Obtain independent reviewer labels and compute agreement. |
| G5 Container build/run | `PARTIAL` | Build and run image on a host with a reachable Docker daemon; verify healthcheck and read-only mounts. |
| G6 Licensing/redistribution | `BLOCKED` | Complete BFCL/Gorilla and reference-PDF licensing review. |
| G7 Operational monitoring/drift | `COMPLETE` (local) | Configure production thresholds, retention, and alert routing in a deployment environment. |
| G8 Controlled execution authorization | `COMPLETE` (implementation) | Explicitly authorize any allowlisted handler and enable execution in a reviewed profile; default remains disabled. |

## Readiness statement

This is an honest **local operational reference implementation**, not a
production-certified deployment. The frozen research evidence is unchanged and
reproducible, and V3 adds integrated operational infrastructure with explicit
blockers rather than simulated results. Do not describe this build as
production-cleared, as a new CRC guarantee, as live Qwen benchmark evidence, or
as human-adjudicated.
