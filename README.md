# SLM-ToolGate

This repository studies **selective tool execution for small language model agents**: a frozen LightGBM Configuration C classifier estimates call-failure risk, a frozen Platt calibrator maps scores to calibrated failure probabilities, and a frozen group-level conformal risk control (CRC) threshold makes an offline `EXECUTE` / `ABSTAIN` decision.

**Frozen primary policy:** model `LightGBM C` -> frozen `Platt` -> group-level CRC on `group_id_near_0.9` groups, `alpha = 0.05`, `lambda = 0.17501723653727247`; execute iff `p_fail <= lambda`. The threshold, model, calibrator, dataset, split, and Phase 1-4 artifacts are frozen and verified by SHA-256.

> **Scope and non-claims.** Grouped CV, calibration-partition CRC, locked-test evaluation, Weeks 7-8 replay/comparison, and Phase 5 exploratory diagnostics are distinct evidence scopes. A single frozen locked test split and the Phase 5 diagnostics do not prove a distribution-free deployment guarantee. CRC controls bounded joint/group-level execution-failure loss under exchangeability assumptions; it does **not** control the conditional failure rate among executed calls.

## Key results (descriptive frozen evidence)

- Dataset: 2,431 official-AST rows / 2,296 near-duplicate groups; split 1,215 train / 608 calibration / 608 locked test with zero group overlap.
- Training grouped CV selected LightGBM C (mean AP 0.6857) and Platt scaling (Brier 0.1243, ECE 0.0187).
- Locked test (single split, descriptive): calibration Brier 0.1071, ECE 0.0499, AP 0.7723, ROC-AUC 0.8790.
- Frozen primary policy on locked test: 350/608 executed (coverage 0.5757), 24 executed failures, empirical joint risk 0.0395, group mean bounded loss 0.0415, conditional failure rate 0.0686.
- All-execute baseline: 608 executed, 148 failures, joint risk 0.2434.
- Weeks 7-8 offline replay: 608 records, 0 decision mismatches with Phase 4.
- Phase 5A synthetic schema drift (seed `20261230`, 20% parameter rename): coverage fell to 0.3865, joint risk rose to 0.0609, group loss rose to 0.0606 (feature-level diagnostic, not actual Qwen re-inference). Token/log-probability features were not fabricated.
- Phase 5B window recalibration at k = 50/100/200/400 (250 deterministic windows each, seed base `20261230`): finite-sample variability was large at small k; no conditional-rate control or new guarantee is claimed.
- Phase 5C optional Llama check: blocked (no local Llama weights/runtime/GPU, no reachable Ollama service exposing Llama); no cross-model results were generated.

## Repository layout

| Path | Purpose |
|---|---|
| `data/raw/` | Supplied benchmark-derived source data; treat as restricted upstream benchmark material (see `DATA_CARD.md`). Do not publish or redistribute without verifying upstream terms. |
| `data/processed/` | Frozen Phase 1-2 cohorts, split manifest, audit tables. Read-only for modeling. |
| `models/` | Frozen LightGBM/calibration artifacts. Never retrained in Phase 3-5. |
| `results/phase2/`, `results/phase3/`, `results/phase4/` | Frozen modeling/calibration/CRC/test outputs. |
| `results/gate/`, `results/comparison/` | Weeks 7-8 offline RiskGate replay and comparative outputs. |
| `results/phase5/` | Phase 5 schema-drift, window-recalibration, optional cross-model, and comparison outputs. |
| `src/` | Phases 1-4 scripts, `src/gate/`, Weeks 7-8 runners, and Phase 5 scripts. |
| `reports/` | Audit, phase, and final reports; figures. |
| `tests/` | Full pytest suite covering frozen artifacts and Phase 5 invariants. |

## Quick start

```powershell
$env:PYTHONIOENCODING = "utf-8"
python -m pytest -q
python src/run_project_pipeline.py
python src/run_phase5_pipeline.py
```

`run_phase5_pipeline.py` verifies frozen artifacts before and after, runs Experiments A/B/C and comparison/final-report generation, and preserves all prior artifacts. For individual scripts and deterministic seeds see `REPRODUCIBILITY.md`.

## Documentation map

- `reports/FINAL_PROJECT_REPORT.md` - final 18-section report.
- `reports/FINAL_PRESENTATION_OUTLINE.md` - 12-section presentation outline.
- `reports/phase5/PHASE5_READINESS_REPORT.md` - preflight and roadmap audit (including the deferred Phase 3 repeated-split requirement).
- `reports/phase5/SCHEMA_DRIFT_REPORT.md`, `WINDOW_RECALIBRATION_REPORT.md`, `CROSS_MODEL_REPORT.md` - Phase 5 experiment reports.
- `reports/phase5/PHASE5_EXECUTION_SUMMARY.md` - final Phase 5 A-K execution summary and outstanding issues.
- `DATA_CARD.md` - dataset composition, labels, splits, and licensing/redistribution status.
- `REPRODUCIBILITY.md` - commands, pinned environment, hashes, and deterministic behavior.
- `requirements.txt` - Python dependencies.

## Security and sensitive material

No credentials, API keys, private user data, or secrets are required or stored by the project. Scripts are offline; the optional cross-model check only probes a local Ollama endpoint if `OLLAMA_API_BASE` is configured and does not transmit benchmark content. Do not commit environment files or keys.
