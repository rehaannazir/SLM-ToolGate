# Live Playground Presentation Runbook

**Purpose:** operate and demonstrate the **Live Playground** destination
honestly on a GPU runtime, distinguishing live Qwen inference, frozen benchmark
replay, and the manual security test.

**Last updated:** 2027-01-02

**Verification boundary:** the Playground code, tests, launcher, diagnostic
script, and deterministic test-adapter paths are implemented locally. The
actual Streamlit Playground **browser Colab port-proxy iframe render** and live
GPU path have **not** been verified end-to-end in a browser Colab session from
this workspace. Local checks prove the server-side layers (health, root shell,
static assets, launcher flags, and a loopback WebSocket handshake using a
proxy-style mismatched `Origin`). They do **not** prove that a user's browser
Colab proxy rendered the page. The prior T4 notebook run
(`live-demo-A-797c3fe80d`, evidence under `results/live_demo/`) proves the
notebook live path only. State this honestly until the Streamlit route below
has been executed and the browser iframe visibly renders.

Related documents: [Live Playground Guide](LIVE_PLAYGROUND_GUIDE.md),
[Live Qwen Integration](LIVE_QWEN_INTEGRATION.md),
[Presentation Demo Runbook](PRESENTATION_DEMO_RUNBOOK.md),
[Known Limitations](KNOWN_LIMITATIONS.md).

## 1. Pre-demo preparation (do once locally)

From the repository root on the workstation:

```powershell
$env:PYTHONIOENCODING = "utf-8"
$py = 'C:\Users\User\AppData\Local\Programs\Python\Python313\python.exe'

# Confirm frozen inputs and local checks (Playground also covered)
& $py scripts/check_repository.py
& $py scripts/validate_project.py

# Run focused Playground / live integration tests
& $py -m pytest -q tests/test_live_playground.py tests/test_live_qwen_integration.py

# Rebuild the source + frozen-artifact bundle after Playground changes
& $py scripts/build_live_demo_bundle.py --output results\live_demo\presentation_bundle.zip
```

Use a fresh bundle filename for presentation if you want to preserve the prior
archived evidence zip; do not delete or overwrite `results/live_demo/` evidence
from the earlier verified T4 run. The bundle contains source, configs,
`scripts/launch_live_playground_colab.py`,
`scripts/diagnose_live_playground.py`, notebook 04, new Playground docs, and
only the minimal frozen processed artifacts. It contains no Qwen or MiniLM
weights and no raw upstream benchmark bundle.

Record the printed bundle size and SHA-256 for the presentation archive. The
archived `results/live_demo/live_demo_bundle.zip` is the older notebook-only
bundle and must stay unchanged; always upload `presentation_bundle.zip`.

## 2. GPU runtime preparation (browser Colab or VS Code Colab)

1. Open `notebooks/04_SLM-ToolGate_Live_Qwen_Demo.ipynb` in a Colab GPU runtime
   (Tesla T4 target, >= 10 GB VRAM, >= 12 GB free disk). For Route A, use
   **browser Colab** because the built-in port-proxy iframe does not render in
   VS Code Colab.
2. Run **section 1 first code cell** (GPU check). Stop if CUDA is unavailable or
   VRAM < 10 GB.
3. Run **section 2 second code cell** (pinned dependencies). It keeps CUDA
   PyTorch intact, installs pinned Streamlit 1.52.2 and Plotly 6.5.0, and
   verifies the pins in a fresh child Python interpreter (the same way the
   Playground server starts), so Colab-preloaded kernel modules cannot cause a
   false version mismatch.
4. Run **section 3 bundle code cell** (section 3 is the code cell right after
   the "Load the SLM-ToolGate source bundle" markdown). Place the freshly built
   `results/live_demo/presentation_bundle.zip` at
   `/content/presentation_bundle.zip`. The cell rejects old bundles that lack
   the Playground/diagnostic files, auto-detects the fresh bundle, compares its
   manifest against any existing `/content/SLM-ToolGate` extraction, and
   **auto-re-extracts when the existing extraction is STALE**. This fixes the
   retry trap where an older verified `/content/SLM-ToolGate` kept running
   after a newer bundle was uploaded. In VS Code Colab, use Explorer right-click
   **Upload to Colab**; do not rely on `google.colab.files.upload()` there.
   Wait for `PROJECT READY` and `Manifest verified`. Expected lines include
   `Newest valid bundle ZIP: ... SHA-256: ...`,
   `Existing extraction ... is STALE ... will be replaced`, and
   `Bundle extracted successfully.`
5. Run **section 4 pinned-model download code cell** to download the pinned Qwen
   snapshot to `/content/qwen25_3b_pinned` and the pinned MiniLM snapshot into
   the HF cache, then **section 5 readiness code cell** to verify readiness
   (`status == "READY"`). These cells do **not** load Qwen into the notebook
   kernel.

## 3. Two mutually exclusive GPU routes

### Route A - Live Playground Streamlit app (recommended for interactive demo)

Run **section 6 route code cell** in notebook 04 (the code cell after section
6's markdown), immediately after the section 5 readiness cell. It uses the
launcher, runs the diagnostic script, calls the Colab port-proxy iframe, and
does **not** run `adapter.load()` in the notebook kernel.

What the launcher does (all real checks):

- project files / frozen artifacts present;
- pinned Streamlit 1.52.2 installed;
- CUDA available and GPU compatible (`major >= 7`, >= 10 GB VRAM target);
- pinned Qwen weights present and pinned MiniLM cached;
- frozen gate integrity verified;
- free GPU VRAM >= 9 GB (refuses to start if another Qwen instance may already
  be loaded in the kernels/runtime);
- if port 8501 is occupied by a verified stale SLM-ToolGate Streamlit process
  (for example from an earlier extraction without proxy flags), stops only
  that verified project process and relaunches with the current flags; unknown
  processes are never killed;
- starts `streamlit run app.py` on `127.0.0.1:8501` only, with
  `--server.enableCORS false`, `--server.enableXsrfProtection false`, and
  `--server.enableWebsocketCompression false` so the authenticated Colab port
  proxy's rewritten `Host`/`Origin` websocket handshake is accepted;
- waits for real `/_stcore/health` and writes
  `/content/SLM-ToolGate/results/playground/launcher_status.json` (including
  the exact command, proxy flags, and `replaced_stale_server` when applicable)
  plus `streamlit_server.log` / `streamlit_server.pid`;
- never loads Qwen itself.

The notebook route code cell then runs the reproducible diagnostic script
`scripts/diagnose_live_playground.py --server-mode inspect --json-out
results/playground/playground_diagnostics.json` and calls the built-in browser
Colab proxy:

```python
from google.colab import output
output.serve_kernel_port_as_iframe(8501, height=1200)
```

No ngrok, no Cloudflare, no public port exposure.

The diagnostic script separates layers explicitly:

1. local/static: Python, imports, Streamlit 1.52.2 pin, required project files,
   bundle manifest integrity;
2. runtime: CUDA/GPU, pinned local Qwen weights, pinned MiniLM, frozen gate
   integrity, launcher preflight (no Qwen weights loaded);
3. server: process/command, proxy flags, health, root HTML shell, host-config,
   static assets, startup log errors, and a real loopback WebSocket handshake
   with a proxy-style mismatched `Origin`;
4. browser: **always `NOT_VERIFIED`** by the script, because runtime checks
   cannot inspect the user's browser tab or the Colab proxy iframe. A `200`
   health check (or a loopback `101`) must never be reported as proof that the
   Playground rendered in browser Colab.

Staged verification status to report honestly:

1. backend health `200 ok` -> `PASS`/`FAIL` from diagnostic script;
2. runtime serves root shell + static assets + host-config -> `PASS`/`FAIL`;
3. loopback WebSocket handshake with proxy-style `Origin` returns `101`
   (`Sec-Websocket-Protocol: streamlit`) -> `PASS`/`FAIL` (server-side only);
4. browser Colab proxy WebSocket `/_stcore/stream` connected -> inspect Chrome
   DevTools Network (`101 Switching Protocols`), otherwise `NOT_VERIFIED`;
5. Playground visibly rendered in browser iframe (`MODEL NOT LOADED`) ->
   `NOT_VERIFIED` until seen in the browser;
6. pinned Qwen loaded after explicit click (`SYSTEM READY`) -> `NOT_VERIFIED`
   until clicked and observed;
7. live inference executed -> `NOT_VERIFIED` until **RUN LIVE INFERENCE**
   returns real evidence.

**Do not open the printed `http://127.0.0.1:8501` link on your laptop or through
a VS Code port-forward.** That address is internal to the Colab VM; on a CPU
workstation it can reach a different local Streamlit server (or fail), which
correctly shows `GPU UNAVAILABLE`. Always use the Colab port-proxy iframe.

If the iframe does not render in VS Code Colab, open the same notebook in
browser Colab using the same runtime/bundle and run section 6's route cell;
keep the GPU runtime on the browser tab.

After the page opens (only after the browser iframe visibly renders):

1. Confirm the banner is **NOT** `SYSTEM READY` yet. It should read
   `MODEL NOT LOADED` with real check diagnostics.
2. Click **LOAD PINNED QWEN MODEL**. A visible `st.status` panel shows
   `MODEL LOADING` / first-load duration expectation; on success the banner
   becomes `SYSTEM READY` (or `EXECUTION DISABLED` if you uncheck the explicit
   execution toggle). If load fails, the status panel turns to
   `MODEL LOAD FAILED`, the real error is shown on the page and in the banner,
   and no CPU fallback is attempted. Reruns reuse the single cached server
   runtime and never reload Qwen repeatedly.
3. Enter an arbitrary user query in **Live Inference**, for example:
   `Please add 17 and 25 using the add_numbers tool.`
4. Click **RUN LIVE INFERENCE**. Inspect the result across all tabs:
   - **Live Inference**: final report, decision summary, session counts.
   - **Pipeline Inspector**: all stages in order, real timestamps/durations,
     exact query, raw response, parsed calls, token counts, finish reason,
     EOS/retry, token-stat source.
   - **Risk Analysis**: all 18 features with statuses/bounds, raw LightGBM
     probability, calibrated probability, separate alpha/lambda, gauge.
   - **Execution & Security**: ToolGuard checks, allowlist, worker details, and
     the distinction between model prediction, CRC decision, ToolGuard
     rejection, and worker result.
   - **Audit & Monitoring**: actual monitoring and audit JSONL lines for this
     request ID.
5. If the frozen RiskGate returns `ABSTAIN`, say so plainly: live generation
   and scoring occurred, and execution was correctly refused. Never force or
   relabel the decision. If it returns `EXECUTE` and the worker succeeds, show
   the worker output from the Execution & Security tab.

### Route B - Notebook kernel live demo (existing verified path)

If you already ran section 7 (`adapter.load()`) in the notebook kernel, do
**not** launch the Streamlit Playground in the same runtime. Use sections 7-10
as documented in [Presentation Demo Runbook](PRESENTATION_DEMO_RUNBOOK.md).
To switch to Route A, restart the Colab runtime and run from section 1 through
Route A's section 6 route code cell (sections 1-5 then section 6).

Conversely, if the Route A Streamlit server is still running, the section 7
`adapter.load()` cell now fails fast with a clear error instead of competing
for GPU memory. Either use the Route A iframe (recommended), or stop the
launcher server (`!python scripts/launch_live_playground_colab.py --stop`),
restart the Colab runtime, and then run only sections 1-5 plus section 7.

## 4. Recorded Scenarios tab (separate from live inference)

In the Playground **Recorded Scenarios** tab:

- **Scenario B** button runs the manual security test and is labelled
  `SECURITY TEST — NOT LIVE QWEN INFERENCE`. Show:
  - malformed arguments rejected by the parser;
  - unregistered tool rejected with `tool_not_in_allowlist`;
  - invalid arguments rejected;
  - `anything_executed=false`.
  The manual EXECUTE input is synthetic and only reaches the executor boundary;
  no Qwen/feature/RiskGate run occurs. Files:
  `results/playground/recorded_scenarios/scenario_B_security_test.json` and
  `scenario_b_audit.jsonl`.
- **Scenario C** button runs the frozen benchmark replay and is labelled
  `FROZEN BENCHMARK REPLAY — NOT LIVE QWEN INFERENCE`. It uses the frozen
  locked-test `java_14` feature vector through the unchanged RiskGate (expected
  `ABSTAIN`) with its own monitoring store. Files:
  `results/playground/recorded_scenarios/scenario_C_frozen_replay.json` and
  `scenario_c_monitoring.jsonl`.

These flows never overwrite the latest live run, session history, live
monitoring/audit files, or archived `results/live_demo/` evidence.

## 5. Professor demo walkthrough (about 6-8 minutes)

### 5.1 Framing (30-45 seconds)

Say: "The seven research pages are offline frozen-evidence views. The new
**Live Playground** is the explicit live route: arbitrary user text goes to a
pinned local Qwen 2.5 3B Instruct model on CUDA FP16, through the same strict
parser and fail-closed 18-feature extractor, into the unchanged frozen
LightGBM/Platt/group-CRC RiskGate. EXECUTE requires calibrated p_fail <=
lambda=0.17501723653727247; otherwise it abstains. Only EXECUTE can reach the
allowlisted process-isolated worker, and every request is monitored and
audited. On this CPU workstation it correctly blocks; the live run happens on
the GPU runtime."

### 5.2 Show honest fail-closed local status (optional, 30 seconds)

If demonstrating locally on CPU:

```powershell
& 'C:\Users\User\AppData\Local\Programs\Python\Python313\python.exe' -m streamlit run app.py
```

Open **Live Playground** and point out `GPU UNAVAILABLE` and
`LIVE INFERENCE BLOCKED — CUDA UNAVAILABLE` with the real error. Note the
offline pages (Overview, Risk Assessment, Model Performance, Dataset Explorer,
Methodology, Research Experiments, System Diagnostics) still work. This is
fail-closed behavior, not a broken demo.

### 5.3 GPU live route (2-3 minutes)

1. Show the launcher status (`MODEL NOT LOADED`, real CUDA/GPU/pinned weight
   checks).
2. Click **LOAD PINNED QWEN MODEL**; show `MODEL LOADING` -> `SYSTEM READY`.
3. Submit the arbitrary query `Please add 17 and 25 using the add_numbers tool.`
4. Walk through the tabs in order; highlight real raw response, token metadata,
   18 feature statuses, frozen artifact hashes, separate alpha/lambda, gauge,
   and audit JSONL.
5. If EXECUTE: show worker output and explain process isolation is not a full OS
   sandbox and CRC is not a per-call safety guarantee. If ABSTAIN: explicitly
   call it a correct refusal.

### 5.4 Distinguish the three evidence types (1-2 minutes)

| Type | Label shown | What actually ran | What it proves |
|---|---|---|---|
| Live Qwen inference | Run is `live_qwen_inference`; scenario labels not applied | Real pinned Qwen generation + parser + 18 features + frozen RiskGate + conditional worker | Actual end-to-end live behavior for this request |
| Scenario B manual security test | `SECURITY TEST — NOT LIVE QWEN INFERENCE` | Manual malformed/unknown/invalid calls directly at parser/executor boundary | Fail-closed rejection; **no** model or RiskGate evidence |
| Scenario C frozen replay | `FROZEN BENCHMARK REPLAY — NOT LIVE QWEN INFERENCE` | Frozen `java_14` feature vector through unchanged RiskGate | Frozen ABSTAIN gate behavior; **no** Qwen generation |

Do not present Scenario B or C as live Qwen inference. Do not present the
archived notebook T4 evidence as proof that the new Streamlit Playground ran on
the GPU; if you have not executed Route A on the T4 yet, state that clearly.

### 5.5 Q&A guardrails

- "Is the model retrained or calibrated?" No. Frozen LightGBM C, Platt
  calibrator, alpha, lambda, splits, labels, and artifacts are unchanged.
- "Does it guarantee each executed call is safe?" No. CRC controls expected
  bounded group-level loss under exchangeability assumptions; it is not a
  per-call safety guarantee.
- "Can it run arbitrary Python/shell?" No. Only registered allowlisted pure
  handlers (`add_numbers`, `echo_text`, `risk_band`) execute, in a fresh
  killable worker subprocess with limits. Process isolation is not a full OS
  sandbox.
- "Does it execute on ABSTAIN?" No. `require_execute_decision=True`; normal
  ABSTAIN never launches a worker.
- "What if CUDA is missing?" The UI shows `GPU UNAVAILABLE` /
  `LIVE INFERENCE BLOCKED — CUDA UNAVAILABLE`; no CPU fallback.
- "Are held-out benchmark scores from the Playground?" No. Frozen locked-test
  Phase 4 evidence remains the source for reported benchmark metrics.

## 6. Shutdown, evidence, and troubleshooting

- Stop the server: `python /content/SLM-ToolGate/scripts/launch_live_playground_colab.py --stop`
  or runtime menu **Stop / Restart**.
- Inspect logs: `results/playground/streamlit_server.log`,
  `launcher_status.json`, and the full JSON diagnostic report
  `results/playground/playground_diagnostics.json`.
- Run the standalone diagnostic in any fresh Colab cell:

  ```bash
  !python /content/SLM-ToolGate/scripts/diagnose_live_playground.py --server-mode inspect
  ```

  To test the server/WebSocket stack without needing a GPU/preflight, run
  `--server-mode spawn --skip-preflight` (it starts a temporary loopback server
  and stops it; it loads no model). This still reports browser verification as
  `NOT_VERIFIED`.
- If launcher reports free VRAM below 9 GB: restart the Colab runtime; do not
  run notebook `adapter.load()` and the Streamlit route together.
- If the route cell printed a Tesla T4 / CUDA-available preflight but the
  browser page shows `GPU UNAVAILABLE`: confirm you are viewing the Colab
  port-proxy iframe, not a local `127.0.0.1:8501` tab or a local CPU Streamlit
  server on your workstation. The Playground probe resolves the pinned Qwen
  directory from `SLM_TOOLGATE_QWEN_MODEL_DIR` set by the launcher, and the page
  should report the T4 CUDA check when opened through the iframe.
- If the page stays on Streamlit's loading skeleton forever:
  1. Re-run the section 3 bundle code cell. If it prints
     `Existing extraction ... is STALE ... will be replaced`, the old code was
     being reused; it is now re-extracted. Alternatively delete the old
     extraction with `!rm -rf /content/SLM-ToolGate` and re-run section 3.
  2. Re-run the section 6 route code cell. The launcher now stops only a
     verified stale SLM-ToolGate Streamlit process on the requested port and
     relaunches with `--server.enableCORS false`,
     `--server.enableXsrfProtection false`, and
     `--server.enableWebsocketCompression false` (status file
     `proxy_compatibility` confirms this). If the port is held by an unknown
     process, the launcher refuses and names it; inspect with the diagnostic
     script and stop it manually or choose another port.
  3. Run the diagnostic script and check `proxy_flags.ok == true` and
     `websocket.accepted_101 == true`.
  4. In browser Colab Chrome DevTools -> Network, confirm
     `/_stcore/health` is 200, `/_stcore/host-config` is 200, static JS/CSS are
     200/304, and the `/_stcore/stream` WebSocket is `101 Switching Protocols`
     / `Connected` (not 403/failed). Console must not show
     `Cross origin websockets not allowed`.
  5. Default Streamlit CORS rejects the Colab proxy's rewritten `Host`/`Origin`
     WebSocket handshake with HTTP 403, which produces exactly the stuck-skeleton
     symptom. Also confirm third-party cookies are not blocked for the Colab
     iframe origin. If the browser proxy itself blocks/mangles the WebSocket
     after the diagnostic passes all server-side checks, report that boundary
     honestly and use notebook Route B because no public tunnel or port exposure
     is permitted.
- If section 7 reports that the Route A server is running: use the Route A
  iframe, or stop the server, restart the runtime, and run Route B only from a
  clean runtime. Do not load two Qwen instances concurrently.
- If port 8501 is in use: `--stop` or launch with `--port 8502` and update the
  proxy iframe port.
- If Streamlit version mismatch: rerun section 2's dependency code cell
  (pinned `streamlit==1.52.2`); restart runtime if needed.
- If health times out: read `streamlit_server.log` tail from
  `launcher_status.json`; confirm bundle manifest was verified and Qwen pinned
  weights are present.
- If the Playground page loads but says `SYSTEM ERROR`: inspect banner checks
  and real error. Do not attempt to bypass with another model, CPU, or
  quantization.
- If you only need the previously archived notebook evidence, reference
  `results/live_demo/` without overwriting it, and keep the honest claim that
  it is notebook-path evidence.
