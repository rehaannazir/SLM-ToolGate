# V3 Production Readiness Matrix

**Assessment date:** 2026-12-30  
**Scope:** Local Windows workstation, CPU-only, Python 3.13.5.  
**Status vocabulary:** `COMPLETE`, `PARTIAL`, `BLOCKED`, `DEFERRED`, `FAILED`,
`NOT_APPLICABLE` (defined in
[`ADVANCEMENT_BASELINE_AUDIT.md`](ADVANCEMENT_BASELINE_AUDIT.md)).

## Overall classification

**Classification: `PARTIAL` — locally validated operational reference system;
not cleared for production deployment.**

The frozen research pipeline, local inference integration, security guardrails,
monitoring, registry, controlled-execution boundary, tests, and documentation
are implemented and locally validated. Production clearance is withheld because
the following remain blocked or unverified: real human adjudication labels,
live local Qwen/Llama generation (missing weights/GPU), Docker image build
(daemon unavailable), and benchmark licensing/provenance for public
redistribution. The service has not been load-tested under sustained live
traffic or deployed to a production environment.

## Capability matrix

| Capability | Status | Evidence | Remaining gate / blocker |
|---|---|---|---|
| Frozen model, calibrator, and CRC policy preserved | `COMPLETE` | `src/gate/gate_config.py` frozen snapshot; 119/119 frozen files verified; 608/608 locked-test predictions reproduced exactly with 0 decision/probability mismatches. | None. |
| Reproducible validation and packaging metadata | `COMPLETE` | `pyproject.toml` 3.0.0; `scripts/validate_project.py`, `scripts/check_repository.py`, `scripts/verify_artifacts.py`, `scripts/verify_fresh_inference.py`; full pytest and wheel clean-install results in `reports/FINAL_V3_EXECUTION_REPORT.md`. | None. |
| Stage 3 repeated-split sensitivity audit | `COMPLETE` | 1,000 group-disjoint splits; `results/v3/stage3_repeated_splits/`; `reports/REPEATED_SPLIT_ANALYSIS_REPORT.md`. | Descriptive research only; not a new deployment guarantee. |
| Exact 18-feature extraction | `PARTIAL` | 16/18 `COMPLETE`; `schema_complexity` and `argument_count_ratio` exact on 3,134/3,134 non-missing raw rows; `arg_grounding_frac` and `query_tool_cosine` documented `PARTIAL` reconstructions. | Original feature-generation source not present; exact row-level reproduction not claimed for the two partial features. |
| Live Qwen schema-drift inference | `BLOCKED` | `results/v3/stage4_qwen_schema_drift/status.json`; 0 predictions generated; runner and local-only adapter implemented. | Qwen weights absent locally (tokenizer/config only), CPU-only host; would need authorized weights and controlled runtime. |
| Live Llama cross-model inference | `BLOCKED` | `results/v3/stage5_llama_cross_model/status.json`; 0 predictions generated. | No Llama weights; no optimized runtime (`vllm`/`llama_cpp`/`bitsandbytes`); CPU-only host. |
| Human adjudication results | `BLOCKED` | `reports/v3/ADJUDICATION_STATUS.md`: 0 labels, 0 reviewers, 0 items. | Real independent reviewers must label the 40-item pilot; no labels may be invented. |
| Adjudication infrastructure and review interface | `COMPLETE` | `src/slm_toolgate/adjudication/`, `adjudication/`, agreement CLI, Streamlit **V3 – Adjudication review** tab; validation/agreement/UI tested. | Operational use depends on human reviewer participation. |
| Production inference service | `COMPLETE` (local) | `src/slm_toolgate/services/production_inference.py`; precomputed replay and annotated-trace integration tested; missing token statistics return explicit `BLOCKED`. | Live generation path requires model weights/runtime; no sustained production traffic validation. |
| Controlled tool execution | `COMPLETE` (disabled by default) | `src/slm_toolgate/execution/`; allowlist-only pure handlers, `EXECUTE` gating, schema validation, timeout/error handling, redacted JSONL audit; tested. | Only local pure handlers; no external side-effecting tools; execution disabled in all shipped profiles pending explicit authorization. |
| Runtime security profiles and input guards | `COMPLETE` | `configs/runtime_profiles.yaml`, `src/slm_toolgate/security/`; API-key auth, rate limits, payload depth/size/string limits, log sanitization; tested. | Production secrets management and external identity integration are outside local scope. |
| Immutable model registry | `COMPLETE` | `artifacts/model_registry/registry.json`; 1/1 frozen release entry verified; append-only/idempotent registration and tamper detection tested. | New releases require explicit new registry entries and governance approval. |
| Monitoring and alerting | `COMPLETE` | `src/slm_toolgate/monitoring/`; privacy-preserving JSONL store, summaries, alert thresholds; tested. | Local file store only; production aggregation/retention is out of scope. |
| Drift detection | `COMPLETE` | `src/slm_toolgate/drift/`; PSI, KS, missing-rate delta, schema-signature drift; tested. | Heuristic monitoring aids without ground-truth labels; thresholds require operational calibration before production use. |
| Streamlit ToolGuard UI | `COMPLETE` | Seven-page navigation unchanged; V3 research, adjudication, and operations tabs; AppTest and server smoke tests pass. | UI remains local/read-only for recorded vectors; not a multi-user hosted service. |
| Docker container packaging | `PARTIAL` | `Dockerfile`, `docker-compose.yml`, `.dockerignore`, `scripts/healthcheck.py`; syntax/structure validated; non-root, read-only, dropped capabilities, loopback-only port. | Local Docker daemon unavailable; image build and container runtime unverified. |
| Public redistribution / licensing | `BLOCKED` | `DATA_CARD.md`, `docs/ARTIFACTS_AND_DATA_SETUP.md`; `data/`, `models/`, `results/` excluded from Git; source-only repository. | BFCL/Gorilla provenance and reference-PDF redistribution terms unresolved. |
| Cloud deployment / hosted scaling | `NOT_APPLICABLE` | Explicit local-development scope; no cloud/GitHub operations. | Out of scope for this deliverable. |
| Sustained production traffic / load validation | `DEFERRED` | No production traffic environment in this local cycle. | Requires a designated deployment environment and authorization. |
| Benchmark fairness/licensing review of model deployment | `BLOCKED` | Data governance documented; benchmark proxies remain a known feature risk. | Requires governance/legal review and additional validation before any deployment claim. |

## Production gates

| Gate | Status | Requirement |
|---|---|---|
| G1 Frozen policy integrity | `COMPLETE` | Verified by frozen snapshot and exact 608-row replay. |
| G2 Extractor verification | `PARTIAL` | Resolve or explicitly accept the two `PARTIAL` features with documented risk review. |
| G3 Real model execution | `BLOCKED` | Provide authorized local Qwen/Llama weights and runtime; run Stage 4/5 without fabricating outputs. |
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
production-cleared, as a new CRC guarantee, as live Qwen/Llama benchmark
evidence, or as human-adjudicated.
