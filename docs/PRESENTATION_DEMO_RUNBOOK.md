# Presentation Demo Runbook

**Scope:** operating the live `Qwen/Qwen2.5-3B-Instruct` SLM-ToolGate demo
honestly in a GPU runtime using notebook Route B, while preserving the seven
offline Streamlit destinations and the separate explicit opt-in Live Playground
Route A.
**Last updated:** 2027-01-02

Related documents: [Live Qwen Integration](LIVE_QWEN_INTEGRATION.md) ·
[Live Playground Guide](LIVE_PLAYGROUND_GUIDE.md) ·
[Live Playground Presentation Runbook](LIVE_PLAYGROUND_PRESENTATION_RUNBOOK.md) ·
[Known Limitations](KNOWN_LIMITATIONS.md) · [Presentation Guide](06_PRESENTATION_GUIDE.md)

## 1. What is verified locally vs what ran on the GPU

| Item | Status (2026-12-31) |
|---|---|
| CPU-only local host (`torch 2.9.1+cpu`, CUDA unavailable) | confirmed |
| Pinned Qwen weights in local HF cache | absent (tokenizer/config only) |
| Pinned MiniLM cache | present locally |
| Frozen RiskGate artifacts/integrity | present; verified by tests and checks |
| Adapter/parser/trace/feature/gate/execution tests with deterministic fake model tensors | executed locally; **not** live Qwen inference |
| Local readiness probe `scripts/run_live_demo.py --status-only` | `BLOCKED`, `live_inference_executed=false`, `end_to_end_live_status=NOT_EXECUTED` |
| Actual live Qwen inference + end-to-end run on VS Code Colab Tesla T4 (notebook/kernel Route B) | **COMPLETE** (`status=COMPLETE`, `live_inference_executed=true`, `end_to_end_live_status=EXECUTED`); evidence archived in `results/live_demo/` |
| Live Playground browser/GPU route (Route A) | Server-side UI/launcher/diagnostic checks pass locally with deterministic test adapters; browser Colab iframe rendering and live GPU Playground inference not independently verified here |
| Archived live-run evidence archive SHA-256 | `957e6243edc1c656ed1fa75ad180f592da91c242a4a96b81f16563dd91751451` |

Never open the presentation by claiming the local CPU host ran Qwen. Say:
“The integration and tests are complete locally; the live Qwen run executed on
the Colab Tesla T4 GPU and its evidence is archived under `results/live_demo/`.
We can rerun it live in this notebook/demo.”

## 2. Pre-presentation preparation (do once)

### 2.1 Build the source + frozen-artifact bundle locally

From the repository root on the workstation:

```powershell
$env:PYTHONIOENCODING = "utf-8"
& "C:\Users\User\AppData\Local\Programs\Python\Python313\python.exe" scripts/build_live_demo_bundle.py --output results/live_demo/presentation_bundle.zip
```

Expected output: `results/live_demo/presentation_bundle.zip`. The older `results/live_demo/live_demo_bundle.zip` is archived and must not be overwritten. The builder:

- verifies `verify_gate_frozen_inputs()` before writing;
- includes source, configs, scripts, notebook/docs, and only the minimal frozen
  processed artifacts needed by the frozen RiskGate input-hash check and frozen
  replay (`data/processed/phase2_official_ast_v1.csv`, split, split metadata,
  fold assignments, feature lists, frozen LightGBM C model, frozen Platt
  calibrator + metadata, CRC threshold results);
- records SHA-256/size for every entry in `LIVE_DEMO_BUNDLE_MANIFEST.json`;
- sets content flags confirming **no Qwen weights**, **no MiniLM weights**, and
  **no raw upstream benchmark bundle**.

### 2.2 Open the Colab notebook

**Browser Colab:** open `notebooks/04_SLM-ToolGate_Live_Qwen_Demo.ipynb` in
Google Colab and select **Runtime → Change runtime type → GPU** (T4 target,
≥10 GB VRAM).

**VS Code Google Colab extension (verified path):** open the repository folder
in VS Code, open the notebook, and connect a GPU Colab runtime. Upload the
freshly built bundle by right-clicking `results/live_demo/presentation_bundle.zip`
in the Explorer and choosing **Upload to Colab** (the extension copies it under
`/content/`). Do not use the command palette for upload and do not rely on
`google.colab.files.upload()` there: cell 3 detects a pre-placed zip and only
falls back to the picker (with a 45-second timeout) when no zip is found.

Allow enough free disk (≥12 GB) for:
- pinned Qwen snapshot at `/content/qwen25_3b_pinned` (~6 GB);
- pinned MiniLM snapshot in HF cache (~100 MB);
- extracted source/frozen bundle and dependencies.

The notebook will stop before downloads if CUDA is unavailable and refuses to
continue if GPU memory is below the configured threshold. Do not substitute a
different model, a quantized checkpoint, or a CPU fallback.

### 2.3 Run the notebook cells in order

| Cell | Action | Stop condition |
|---|---|---|
| 1 | `nvidia-smi`, Python/PyTorch/CUDA/VRAM check | Stop if CUDA unavailable or VRAM < 10 GB |
| 2 | Install pinned runtime dependencies without replacing CUDA PyTorch; verify loaded + on-disk versions | Stop and restart on any loaded-version mismatch (see recovery notes) |
| 3 | Load `presentation_bundle.zip` (pre-placed `/content/presentation_bundle.zip` or upload picker); extract to `/content/SLM-ToolGate`; verify manifest hashes | Use Explorer **Upload to Colab** in VS Code Colab or drag the zip into Files in browser Colab; stop on any hash mismatch or failed content-flag assertion |
| 4 | Download pinned Qwen revision `aa8e72537993ba99e69dfaafa59ed015b17504d1` and pinned MiniLM revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41` | Stop if commit SHA mismatch or disk/VRAM insufficient |
| 5 | `environment_status(local_model_path=MODEL_DIR)` and write `preflight_status.json` | Must print `"status": "READY"` |
| 6 | `adapter.load()` and initialize `ProductionInferenceService(verify_integrity=True)` | Must print integrity OK; confirm 18 frozen features, alpha 0.05, lambda 0.17501723653727247 |
| 7 | Optional interactive single query | Set `RUN_INTERACTIVE=True` only when demonstrating a custom query |
| 8 | Run scenarios A, B, and C via `run_all_live_demo` | Prints summary; inspect before claiming success |
| 9 | Zip evidence to `slm_toolgate_live_demo_evidence.zip` and emit base64 / download | Set `SLM_EMIT_EVIDENCE_BASE64=1` in VS Code Colab, save the notebook, decode the marked base64 block locally, and verify the printed SHA-256; browser Colab defaults to `files.download` |

All cells share one GPU kernel process: the loaded FP16 Qwen model stays in GPU
memory for every live scenario; feature extraction uses the pinned MiniLM
embedder; the frozen RiskGate and controlled executor run in the same kernel.

**Recovery notes:** If cell 2 reports a loaded-vs-on-disk package mismatch
(verified case: the preloaded kernel had `numpy 2.4.6` and `matplotlib 3.10.0`
while disk had the pinned `2.3.4` and `3.10.8`), click **Restart** in the VS
Code notebook toolbar (or run **Notebook: Restart Kernel**; browser Colab:
**Runtime → Restart session**) and run all cells again from cell 1. The GPU
runtime, installed packages, and uploaded bundle remain. In VS Code Colab,
`google.colab.files.upload()` does not work; upload the latest
`results/live_demo/presentation_bundle.zip` via Explorer right-click **Upload to
Colab** and re-run cell 3 (it accepts `/content/presentation_bundle.zip` and
nested `results/live_demo/` bundle paths). In browser Colab, drag
the zip into the Files sidebar at `/content/presentation_bundle.zip` and re-run
cell 3. If manifest hashes mismatch, delete `/content/SLM-ToolGate`, re-upload
the freshly built bundle, and re-run cell 3. No GPU restart or model re-download
is needed for any upload fix.

**Verified T4 run snapshot (2026-12-31, request `live-demo-A-797c3fe80d`):**
Qwen generated the valid `add_numbers(a=17, b=25)` call (247 prompt tokens, 27
generated tokens, `token_stat_source=logits`, EOS, no retry); all 18 features
were `COMPLETE`; frozen RiskGate returned `EXECUTE` with calibrated probability
`0.020987570801029313 <= 0.17501723653727247`; controlled execution returned
`{"sum": 42.0}`. Scenario B rejected the manual unknown tool and invalid
arguments with nothing executed; scenario C was the frozen `java_14` replay
(`ABSTAIN`, calibrated probability `0.34691238768081273` > lambda) and was
labelled `FROZEN BENCHMARK REPLAY — NOT LIVE QWEN INFERENCE`. Monitoring has 2
events and audit has 5 events. Evidence archive SHA-256:
`957e6243edc1c656ed1fa75ad180f592da91c242a4a96b81f16563dd91751451`.

## 3. Live stage script (≈6–8 minutes)

### 3.1 Framing (30 seconds)

Explain the pipeline as implemented, not as a mock:

```text
natural-language query
  → Qwen/Qwen2.5-3B-Instruct (pinned revision, FP16 CUDA, greedy, seed 42)
  → V5.2 parser (strict malformed handling)
  → exact 18 frozen Configuration C features, all COMPLETE
  → frozen RiskGate (LightGBM C → Platt → group CRC α=0.05, λ=0.17501723653727247)
  → EXECUTE or ABSTAIN
  → controlled executor allowlist (only EXECUTE can execute; process isolation)
  → monitoring + JSONL audit evidence
```

Emphasize: no retraining, no calibrator refit, no threshold change, no feature
fabrication, no forced decision.

### 3.2 Scenario A — valid live call (2–3 minutes)

1. Show cell 8 running scenario A: `add_numbers(a=17, b=25)`.
2. Open `results/live_demo/scenario_A_valid_execution.json`.
3. Point out:
   - real generated `raw_response`, generated token IDs, token steps;
   - `retry_count`, `ended_with_eos`, `tool_call_diagnostics`;
   - parsed call `{"name": "add_numbers", "arguments": {"a": 17, "b": 25}}`;
   - all 18 `extraction_status` values are `COMPLETE`;
   - frozen gate `decision`, `raw_probability`, `calibrated_probability`,
     `lambda_value`, `policy`;
   - `execution` status and audit events.

**Honest success criterion:** If the frozen RiskGate returns `EXECUTE` and the
executor status is `EXECUTED`, show output `{"sum": 42.0}` and note the worker
process. If the frozen gate returns `ABSTAIN`, say so plainly: the model call and
gate were live, and the system correctly refused execution. Do not relabel an
ABSTAIN as a successful execution.

### 3.3 Scenario B — manual negative security test (2 minutes)

1. Scenario B is **not** a Qwen call. State explicitly:
   `SECURITY TEST — NOT LIVE QWEN INFERENCE`.
2. Show `scenario_B_unknown_tool_rejection.json`:
   - `mode="manual_security_test"`, `live_qwen_inference=false`,
     `security_test=true`;
   - `parser_checks.malformed_arguments` shows malformed argument JSON is
     rejected with no parsed call and incremented malformed diagnostics;
   - `rejection_checks.unknown_tool_rejected=true` with error
     `tool_not_in_allowlist` for the manually supplied `unregistered_lookup`
     call, and `invalid_arguments_rejected=true` for a manually supplied
     `add_numbers` call missing required argument `b`;
   - `anything_executed=false`.
3. Explain that the manual `EXECUTE` field in `decision_input` is a synthetic
   test input used only to reach the executor allowlist/validation boundary; it
   is not produced by Qwen or the frozen RiskGate. The audit log records the
   actual rejection request/result events and no `execution_call` event for
   rejected calls.

The takeaway is that parsing and controlled execution are fail-closed and never
execute unknown tools or invalid arguments.

### 3.4 Scenario C — live abstention or clearly labelled frozen replay (2 minutes)

Check `run_summary.json` → `scenario_c.mode`:

- **`live_qwen_inference_abstain`**: A live scenario above produced
  `COMPLETE` + `ABSTAIN`. Show that evidence; banner is
  `LIVE QWEN INFERENCE — FROZEN RISKGATE ABSTAIN`.
- **`frozen_benchmark_replay`**: No live scenario abstained. Scenario C replays
  frozen locked-test record `java_14` through the unchanged frozen RiskGate.
  **Display and say the required label:**
  `FROZEN BENCHMARK REPLAY — NOT LIVE QWEN INFERENCE`.
  Explain it reuses frozen Phase 4 feature values and invokes no generation and
  no live tool call.

Never describe the frozen replay as live Qwen output.

### 3.5 Evidence and audit close-out (1 minute)

Show that `results/live_demo/` contains:
- `runtime_info.json`
- `qwen_smoke_test.json`
- `live_inference_evidence.json`
- `feature_validation.json` (all 18 rows, extraction statuses, bounds checks)
- `riskgate_decision.json` (raw/calibrated probability, alpha, lambda, policy, reason)
- `execution_audit.json` (execution summaries + actual audit events)
- `scenario_A_valid_execution.json`
- `scenario_B_unknown_tool_rejection.json` (`SECURITY TEST — NOT LIVE QWEN INFERENCE`)
- `scenario_C_abstain.json` (live ABSTAIN or `FROZEN BENCHMARK REPLAY — NOT LIVE QWEN INFERENCE`)
- `run_summary.json`
- `status.json`
- `monitoring_events.jsonl` (only `COMPLETE` decisions recorded)
- `audit.jsonl` (append-only request/result/call events; `isolation: "process"`)

Mention that controlled execution uses the existing allowlisted pure handlers in
a fresh worker subprocess with time/output limits; describe it as **process
isolation**, not an OS sandbox.

## 4. Local commands useful during Q&A

```powershell
# Honest local readiness probe (no generation; writes BLOCKED status on CPU host)
& "C:\Users\User\AppData\Local\Programs\Python\Python313\python.exe" scripts/run_live_demo.py --status-only

# Focused integration tests (deterministic fake model/tokenizer; not live Qwen)
& "C:\Users\User\AppData\Local\Programs\Python\Python313\python.exe" -m pytest tests/test_live_qwen_integration.py -q

# Broader V3 tests
& "C:\Users\User\AppData\Local\Programs\Python\Python313\python.exe" -m pytest tests/test_v3_production_service.py tests/test_v3_research_and_features.py tests/test_v3_operations.py tests/test_v3_execution.py -q

# Repository/artifact checks
& "C:\Users\User\AppData\Local\Programs\Python\Python313\python.exe" scripts/check_repository.py
```

On a local CUDA host with pinned weights already present (no network downloads):

```powershell
& "C:\Users\User\AppData\Local\Programs\Python\Python313\python.exe" scripts/run_live_demo.py --model-path <pinned-qwen-local-dir>
```

## 5. Q&A guardrails

| Likely question | Honest answer |
|---|---|
| “Did Qwen really run on the CPU workstation?” | No. The local host is CPU-only with no Qwen weights; local tests use deterministic fake tensors. The archived live evidence comes from a real VS Code Colab Tesla T4 run (`results/live_demo/status.json`: `COMPLETE` / `EXECUTED`). |
| “Did you retrain or change thresholds?” | No. Frozen LightGBM C, Platt calibrator, splits, labels, and CRC policy (`alpha=0.05`, `lambda=0.17501723653727247`) are unchanged and hash-verified. |
| “Why did scenario A not execute?” | The frozen RiskGate returned `ABSTAIN` for that generated request. The system records the actual decision and blocks execution; forcing `EXECUTE` is prohibited. |
| “Is scenario C live?” | Only if `mode == "live_qwen_inference_abstain"`. If `mode == "frozen_benchmark_replay"`, it is explicitly labelled `FROZEN BENCHMARK REPLAY — NOT LIVE QWEN INFERENCE`. |
| “Was scenario B a Qwen call?” | No. Scenario B is a manual negative security test explicitly labelled `SECURITY TEST — NOT LIVE QWEN INFERENCE`; it tests parser strictness and the controlled-execution allowlist/argument validation directly, with no model generation, features, or RiskGate score. |
| “Can the executor run arbitrary code?” | No. Only allowlisted top-level pure handlers are launched, in a separate worker process with bounded timeout/output; this is process isolation, not a full OS sandbox. |
| “Does the Streamlit app now call Qwen?” | The seven offline Streamlit pages remain offline and never call Qwen or execute tools. The eighth destination, **Live Playground**, is an explicit opt-in live route over the pinned Qwen adapter using the same production services; it requires CUDA and pinned weights, fails closed on CPU-only hosts, and requires explicit model loading. It is mutually exclusive with notebook Route B in one GPU runtime, and browser/GPU Playground execution was not independently verified in this workspace; the archived T4 evidence is Route B notebook-only. |
