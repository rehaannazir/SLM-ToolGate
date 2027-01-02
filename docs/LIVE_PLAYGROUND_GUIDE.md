# Live Playground Guide

**Scope:** the interactive **Live Playground** destination in the ToolGuard
Streamlit application. It runs arbitrary user text through the real pinned
local Qwen model, strict parser, fail-closed 18-feature extractor, frozen
LightGBM C / Platt / group-CRC RiskGate, controlled executor, monitoring store,
and JSONL audit log.

**Important verification boundary:** the integration, UI wiring, deterministic
test-adapter paths, diagnostic script, and local fail-closed checks are
implemented and tested. Local server checks prove health, the Streamlit HTML
shell, static assets, launcher proxy flags, and a loopback WebSocket handshake
with a proxy-style mismatched `Origin`. They do **not** prove that a browser
Colab port-proxy iframe rendered the page. The Streamlit Live Playground
browser render and live GPU inference path have not yet been verified
end-to-end in a browser Colab session from this workspace. The earlier T4
notebook run (`live-demo-A-797c3fe80d`) is evidence for the notebook/kernel
live path only, not proof that the Streamlit Playground page executed live
inference on the GPU. Run the launcher route in
[Live Playground Presentation Runbook](LIVE_PLAYGROUND_PRESENTATION_RUNBOOK.md)
on a GPU runtime before demonstrating live GPU behavior.

Related documents: [Live Playground Presentation Runbook](LIVE_PLAYGROUND_PRESENTATION_RUNBOOK.md),
[Live Qwen Integration](LIVE_QWEN_INTEGRATION.md),
[Presentation Demo Runbook](PRESENTATION_DEMO_RUNBOOK.md),
[Known Limitations](KNOWN_LIMITATIONS.md).

## 1. What the Live Playground is

The Playground is a presentation shell over existing production components. It
does not implement a second inference stack, a second model, a second executor,
a React frontend, or a hard-coded scenario flow.

```text
arbitrary user text
  -> real LocalHFAdapter.generate() on pinned Qwen/Qwen2.5-3B-Instruct
     revision aa8e72537993ba99e69dfaafa59ed015b17504d1
     CUDA / torch.float16 / device_map="auto" / local_files_only=True
  -> V5.2 parser (strict <tool_call> handling, malformed diagnostics)
  -> ProductionInferenceService.analyze_generation_result()
  -> fail-closed 18-feature extractor (MiniLM for query_tool_cosine,
     pinned sentence-transformers/all-MiniLM-L6-v2 revision
     1110a243fdf4706b3f48f1d95db1a4f5529b4d41)
  -> frozen RiskGate (LightGBM C + StablePlattCalibrator + group CRC,
     alpha = 0.05, lambda = 0.17501723653727247, policy group_crc_alpha_0.05)
  -> EXECUTE iff calibrated p_fail <= lambda, otherwise ABSTAIN
  -> ToolGuard policy / allowlist / argument validation
  -> ControlledExecutor worker subprocess (only after EXECUTE)
  -> MonitoringStore JSONL + JsonlAuditLog JSONL
```

No model, calibrator, threshold, split, label, or frozen result is refitted or
modified. The 18-feature schema is the frozen Configuration C schema. The
model output, CRC decision, ToolGuard rejection, and worker result remain
separate concepts in the UI's final report.

## 2. Runtime requirements and fail-closed behavior

| Requirement | Detail |
|---|---|
| Python | Project Python environment (`Python 3.11-3.13`; this workspace uses `Python 3.13.18`). |
| UI | Pinned `streamlit==1.52.2` with existing `requirements.txt` dependencies (`plotly==6.5.0`, frozen model stack, etc.). |
| Qwen runtime | `torch` with CUDA, compatible GPU (compute capability major >= 7 and >= 10 GB VRAM target), pinned local Qwen snapshot, `float16`, no quantization, no CPU fallback. |
| Qwen weights | `Qwen/Qwen2.5-3B-Instruct`, revision `aa8e72537993ba99e69dfaafa59ed015b17504d1`, local snapshot directory via `SLM_TOOLGATE_QWEN_MODEL_DIR` or `/content/qwen25_3b_pinned`. |
| Embedding cache | Pinned `sentence-transformers/all-MiniLM-L6-v2`, revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`, cached locally. |
| Frozen artifacts | LightGBM C, selected Platt calibrator, CRC threshold results, processed cohort/split and the gate input hashes must be present and valid. |
| GPU isolation | Only one Qwen instance should exist in GPU memory. The Streamlit server process owns its own Qwen instance; do not also load Qwen in the notebook kernel. |

The runtime banner is derived from real checks, not from page load:

| Status | Meaning |
|---|---|
| `SYSTEM READY` | Pinned Qwen is loaded FP16 on CUDA, pinned MiniLM and frozen gate checks passed, and explicit Playground execution is enabled. |
| `MODEL LOADING` | Explicit load action is in progress. |
| `GPU UNAVAILABLE` | CUDA unavailable or GPU incompatible; also displays `LIVE INFERENCE BLOCKED — CUDA UNAVAILABLE` and the real error. No CPU fallback. |
| `MODEL NOT LOADED` | Runtime resources passed checks, but the pinned Qwen model has not been loaded yet (or resources/weights are missing). |
| `EXECUTION DISABLED` | Pinned Qwen is loaded and the frozen gate is ready, but explicit allowlisted tool execution is turned off. |
| `SYSTEM ERROR` | Missing/broken torch/transformers/frozen gate, load error, or unexpected runtime exception. |

The Playground page starts with **MODEL NOT LOADED** on a healthy GPU. The model
is loaded only after the user clicks **LOAD PINNED QWEN MODEL**. Loading is
fail-closed: an unavailable GPU, missing weights, revision mismatch, or load
exception reports the real error and never substitutes CPU, a smaller model, or
a quantized checkpoint.

## 3. Single model instance per Streamlit server

`src/slm_toolgate/ui/cache.py` exposes:

- `cached_live_playground_runtime()` - `st.cache_resource` single
  `PlaygroundRuntime` per Streamlit server process, holding one pinned local
  Qwen adapter and one `ProductionInferenceService`.
- `cached_live_playground_metadata()` - read-only frozen gate, registry, and
  policy metadata for the UI.
- `cached_live_playground_probe()` - short-TTL honest environment probe; never
  loads Qwen weights or generates text.

Navigating between the eight destinations or rerunning Streamlit does not create
a second runtime. The MiniLM backbone is also process-cached in the existing
embedding module (`lru_cache`, keyed by model id/revision/local-files-only).
The Playground never imports a Qwen object from another process or notebook.

## 4. Launching the Playground

### 4.1 Local workstation (offline research pages work; Playground blocks on CPU)

From the repository root:

```powershell
$env:PYTHONIOENCODING = "utf-8"
& 'C:\Users\User\AppData\Local\Programs\Python\Python313\python.exe' -m streamlit run app.py
```

Open the printed local URL (normally `http://localhost:8501`). Select **Live
Playground** in the sidebar. On the CPU-only workstation the banner shows
`GPU UNAVAILABLE` / `LIVE INFERENCE BLOCKED — CUDA UNAVAILABLE` and the run
input is disabled; the other seven research destinations remain read-only and
offline. No CPU fallback is attempted.

### 4.2 GPU runtime / Colab route (Streamlit owns Qwen)

The bundle includes `scripts/launch_live_playground_colab.py`. Build and upload
the bundle as described in the runbook, then in the Colab GPU runtime after
the bundle/preflight sections run:

```python
import subprocess, sys
from pathlib import Path

REPO_DIR = Path("/content/SLM-ToolGate")
MODEL_DIR = Path("/content/qwen25_3b_pinned")
completed = subprocess.run(
    [
        sys.executable,
        str(REPO_DIR / "scripts" / "launch_live_playground_colab.py"),
        "--model-path", str(MODEL_DIR),
        "--port", "8501",
    ],
    cwd=str(REPO_DIR),
    capture_output=True,
    text=True,
    timeout=180,
)
print(completed.stdout)
print(completed.stderr)
```

The launcher:

1. Verifies project files, pinned Streamlit 1.52.2, CUDA/GPU compatibility,
   pinned local Qwen weights, pinned MiniLM cache, frozen gate integrity, and
   free GPU VRAM.
2. Refuses to start if free VRAM is below 9 GB (for example if the notebook
   kernel already loaded Qwen); it does not create a second Qwen instance.
3. If the requested port is held by a verified stale SLM-ToolGate Streamlit
   process (for example an older extraction without proxy flags), stops only
   that verified project process and relaunches with the current command.
   Unknown processes are never killed; the launcher refuses with
   `phase="port_in_use"`.
4. Starts `streamlit run app.py` bound to `127.0.0.1:8501` only with
   `--server.enableCORS false`, `--server.enableXsrfProtection false`, and
   `--server.enableWebsocketCompression false`, writing
   `results/playground/streamlit_server.log`, `streamlit_server.pid`, and
   `launcher_status.json` (including the exact command, proxy flags, and
   `replaced_stale_server` when applicable).
5. Polls the real Streamlit health endpoint `/_stcore/health` and reports the
   server PID, status, and log path.
6. Never loads Qwen in the launcher or notebook kernel. The Streamlit process
   loads its own Qwen only after the user clicks **LOAD PINNED QWEN MODEL**.
   The click shows a visible `st.status` loading panel; failures are shown as
   `MODEL LOAD FAILED` plus the real error, with no CPU fallback. Reruns reuse
   the single cached server runtime and do not reload the model.

Useful commands:

```bash
# Readiness checks only (no server start, no Qwen load)
python /content/SLM-ToolGate/scripts/launch_live_playground_colab.py --status-only --model-path /content/qwen25_3b_pinned

# Launch server
python /content/SLM-ToolGate/scripts/launch_live_playground_colab.py --model-path /content/qwen25_3b_pinned --port 8501

# Stop previously launched server
python /content/SLM-ToolGate/scripts/launch_live_playground_colab.py --stop

# Reproducible layered diagnostics (local/static, runtime, loopback server, browser NOT_VERIFIED)
python /content/SLM-ToolGate/scripts/diagnose_live_playground.py --server-mode inspect
```

The diagnostic script writes
`results/playground/playground_diagnostics.json` and reports staged checks:
backend health; root shell/static assets/host-config; loopback WebSocket
handshake with a proxy-style `Origin` (`101` + subprotocol `streamlit`);
browser Colab proxy WebSocket; Playground rendered in browser; pinned Qwen
loaded; live inference executed. Only the first three are runtime-checkable
from inside the VM; the browser stages stay `NOT_VERIFIED` until inspected in
Chrome DevTools and observed in the iframe.

Do **not** run the notebook's `adapter.load()` and scenario cells in the same
runtime as the Streamlit route. If Qwen was already loaded in the notebook
kernel, restart the Colab runtime and run the preflight + Playground route
again.

### 4.3 Browser Colab port proxy / VS Code Colab

In browser Colab, the notebook route cell uses the built-in proxy:

```python
from google.colab import output
output.serve_kernel_port_as_iframe(8501, height=1200)
```

This proxies `127.0.0.1:8501` through the Colab output frame; it does not
expose a public URL or use an external tunnel. No `ngrok`, Cloudflare tunnel,
or public exposure is part of this project. If the inline frame is not rendered
in VS Code Colab, open the same notebook in browser Colab with the same GPU
runtime and bundle and run section 6's launcher cell there. Any public sharing
requires separate review.

The launcher binds Streamlit only to loopback but passes
`--server.enableCORS false`, `--server.enableXsrfProtection false`, and
`--server.enableWebsocketCompression false`. The Colab port proxy terminates
TLS and rewrites `Host`/`Origin`; with Streamlit's defaults the browser can load
the HTML shell but the `/_stcore/stream` WebSocket handshake is rejected with
HTTP 403, leaving the page on the loading skeleton forever. These transport
flags are scoped to the single-user loopback server behind the authenticated
Colab proxy; they do not expose the port.

A second retry trap is fixed in the notebook's section 3 bundle code cell: if
`/content/SLM-ToolGate` already exists from an earlier bundle, the cell compares
its `LIVE_DEMO_BUNDLE_MANIFEST.json` against the newest valid uploaded bundle
ZIP and re-extracts when stale instead of silently reusing old launcher/app
code. The launcher similarly replaces only a verified stale project Streamlit
server on the requested port.

## 5. Screens and tabs

The page has a page header, runtime banner, explicit execution toggle, model
load / refresh / reset controls, and six tabs:

1. **Live Inference** - arbitrary user query text area, offered allowlisted
   tool schemas, **RUN LIVE INFERENCE** button, final report summary, request
   ID, fresh calibration/decision/execution summary, and session history/counts.
2. **Pipeline Inspector** - ordered stage timeline with genuine statuses,
   timestamps, and measured durations; per-stage details; monotonic stage event
   stream; pinned Qwen generation inspector (exact query, raw response, parsed
   calls, token counts, finish reason, EOS/limit flags, retry count, token-stat
   source, token trace summary, duration); parser diagnostics and schema checks.
3. **Risk Analysis** - full 18-feature table with values, extraction statuses,
   completeness, bounds, range checks and missing/imputed notes; LightGBM raw
   probability and registry metadata; Platt raw-to-calibrated probability and
   artifact hashes; separate alpha vs lambda; calibrated probability; gauge;
   explanation that CRC is not a per-call safety guarantee.
4. **Execution & Security** - ToolGuard authorization, registered tools,
   allowlist, per-call argument schema validation, policy limits, worker
   configuration, final status, isolated worker details (handler, arguments,
   duration, return code, output, error, timeout), and final report
   distinction. Process isolation is explicitly described as **not** a full OS
   sandbox; generated Python/shell is never executed.
5. **Audit & Monitoring** - actual monitoring and audit JSONL events read back
   for the latest request, event counts/checks, non-expected-event warnings, and
   expandable JSONL lines.
6. **Recorded Scenarios** - separate manual Scenario B security test and frozen
   Scenario C benchmark replay, with their own labels, buttons, evidence JSON,
   and dedicated output files. They never consume Qwen generation and never
   overwrite live run records or session history.

### 5.1 Pipeline stages and status vocabulary

The ordered stages are:

1. Input & request validation
2. Qwen generation
3. Response parsing & schema validation
4. Feature extraction
5. LightGBM prediction
6. Platt calibration
7. Group-CRC RiskGate decision
8. ToolGuard policy & arguments
9. Worker execution
10. Monitoring & audit

Statuses are `PENDING`, `RUNNING`, `COMPLETED`, `PASSED`, `REJECTED`,
`ABSTAINED`, `SKIPPED`, `FAILED`, `BLOCKED`. Downstream stages stop on failure
or blocking; later stages are never marked successful after an earlier failure.
When an upstream stage fails or a decision is ABSTAIN, later unneeded stages are
reported as `SKIPPED` with an explicit reason.

The frozen `RiskGate.evaluate(feature_vector)` call is atomic: LightGBM raw
probability, Platt calibration, and CRC decision are derived from the same real
frozen call. The LightGBM stage carries the measured gate-call duration; Platt
and CRC are honestly marked as derived from that same call
(`duration_ms=0.0`, shared gate elapsed time in detail) rather than pretending
to be separate model invocations. No decision is recalculated or altered.

### 5.2 ToolGuard allowlist and policy

The Playground's explicit execution policy is built from
`default_execution_policy()` and the actual safe-tool registry:

- Allowed tools: `add_numbers`, `echo_text`, `risk_band` (verified against
  the built-in safe tool registry and schemas).
- `require_execute_decision=True`; only an EXECUTE decision can launch a worker.
- `max_calls=4`, timeout `10 s`, argument limits, and output limit enforced by
  `ControlledExecutor`.
- Shipped runtime profile YAML files remain execution-disabled; the Playground
  checkbox is an explicit per-session opt-in and does not modify the YAML
  profiles.
- The worker runs allowlisted top-level pure handlers in a fresh killable
  subprocess. This is process isolation, not a full OS sandbox; no arbitrary
  code execution exists.

### 5.3 Session history

History is stored in `st.session_state` from actual completed run records. It
records time, request ID, bounded query preview, tool names, raw/calibrated
probabilities, decision, execution status/reason, mode, and counts. The Live
Inference tab shows total session live runs, EXECUTE count, ABSTAIN count,
ToolGuard rejections, and failed executions. A normal ABSTAIN is not counted as
a ToolGuard rejection; rejection counts are for policy/allowlist/argument
rejections. Full query text is not persisted to monitoring JSONL; history keeps
only a bounded preview.

### 5.4 Recorded Scenarios (separate from live output)

- **Scenario B - Manual security test**:
  `SECURITY TEST — NOT LIVE QWEN INFERENCE`. It manually supplies malformed
  arguments, an unregistered tool, and invalid arguments to prove rejection.
  No Qwen generation, feature extraction, or RiskGate evaluation occurs. The
  synthetic manual EXECUTE input only reaches the executor boundary. Events go
  to `results/playground/recorded_scenarios/scenario_b_audit.jsonl` and
  `scenario_B_security_test.json`.
- **Scenario C - Frozen benchmark replay**:
  `FROZEN BENCHMARK REPLAY — NOT LIVE QWEN INFERENCE`. It replays the frozen
  locked-test feature vector for `java_14` through the unchanged frozen
  RiskGate (expected ABSTAIN), using a dedicated monitoring store and never
  overwriting live records. Output:
  `recorded_scenarios/scenario_C_frozen_replay.json` and
  `scenario_c_monitoring.jsonl`.

## 6. Output files and privacy

Default Playground output directory: `results/playground/` (override with
`SLM_TOOLGATE_PLAYGROUND_DIR`), excluded by `.gitignore` along with other
`results/` files.

| File | Contents |
|---|---|
| `monitoring_events.jsonl` | Real monitoring events for Playground requests (decision/probability metadata, timing, feature hash; no raw prompt/response written by Playground monitoring metadata). |
| `audit.jsonl` | Real append-only controlled-executor audit events for Playground requests (request/result events with existing sensitive-key redaction). |
| `recorded_scenarios/scenario_B_security_test.json` | Manual Scenario B evidence, labelled not live. |
| `recorded_scenarios/scenario_b_audit.jsonl` | Dedicated Scenario B audit log. |
| `recorded_scenarios/scenario_C_frozen_replay.json` | Frozen Scenario C evidence, labelled not live. |
| `recorded_scenarios/scenario_c_monitoring.jsonl` | Dedicated Scenario C monitoring store. |
| `launcher_status.json`, `streamlit_server.log`, `streamlit_server.pid` | T4 launcher status/log/PID (when launched through the helper). |

Existing archived T4 notebook evidence under `results/live_demo/` is preserved
and is not overwritten by the Playground route.

## 7. Tests and checks

Playground tests use only explicitly labelled deterministic test adapters and
isolated temporary output directories; they never write fake production audit
evidence or alter frozen outputs. Run from the repository root:

```powershell
$env:PYTHONIOENCODING = "utf-8"
$py = 'C:\Users\User\AppData\Local\Programs\Python\Python313\python.exe'

# Focused tests (paths may include the Playground test module and live integration tests)
& $py -m pytest -q tests/test_live_playground.py tests/test_live_qwen_integration.py

# Full suite
& $py -m pytest -q

# Repository, frozen, and build validation
& $py scripts/check_repository.py
& $py scripts/validate_project.py
```

The Playground test suite covers page import/rendering, navigation
registration, resource caching, query submission with a deterministic test
adapter, stage-event ordering, 18-feature completeness display, LightGBM/Platt
/CRC presentation, EXECUTE/ABSTAIN paths, ToolGuard rejection, worker
failure/timeout display, audit event display, no-tool-call handling, missing
GPU/model statuses, absence of fabricated/default success indicators, launcher
proxy flags and process-stop safety, stale bundle re-extraction logic, visible
loading/error behavior with single-load reruns, and a real spawned-server
diagnostic run that verifies health/root/static/WebSocket while keeping browser
verification explicitly `NOT_VERIFIED`.

## 8. Limitations and honest claims

- The Streamlit Playground browser render and live GPU inference have not been
  verified end-to-end in a browser Colab session from this workspace; the local
  workstation is CPU-only (`torch 2.9.1+cpu`, CUDA unavailable, no Qwen
  weights).
- The diagnostic script can prove server-side health/root/static assets and a
  loopback WebSocket handshake with a proxy-style `Origin`. It cannot inspect
  the user's browser or the Colab port-proxy iframe, so browser rendering,
  WebSocket connectivity through the actual proxy, model load, and live
  inference remain `NOT_VERIFIED` until observed in browser Colab.
- The existing notebook T4 evidence is prior evidence for the notebook path;
  do not present it as proof that the new Streamlit Playground ran live.
- Process isolation is not a full OS sandbox. Only allowlisted pure tools are
  registered and exposed; no arbitrary code execution.
- CRC controls expected group-level loss under stated exchangeability
  assumptions; it is not a per-call safety guarantee.
- T4 GPU memory is finite (~14.6 GB); never run two Qwen instances (notebook
  kernel plus Streamlit server) at the same time.
- If the browser Colab proxy itself blocks or strips the WebSocket after all
  server-side diagnostics pass, no public tunnel is allowed; use notebook
  Route B in a clean runtime and report the browser limitation honestly.
