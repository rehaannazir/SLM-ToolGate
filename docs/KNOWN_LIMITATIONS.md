# Known Limitations

**Scope:** limitations of the live `Qwen/Qwen2.5-3B-Instruct` SLM-ToolGate V3
integration and demo as of 2027-01-02.
**Status vocabulary:** `COMPLETE`, `READY`, `PARTIAL`, `BLOCKED`, `DEFERRED`,
`FAILED`, `NOT_EXECUTED`.

Related documents: [Live Qwen Integration](LIVE_QWEN_INTEGRATION.md) ·
[Presentation Demo Runbook](PRESENTATION_DEMO_RUNBOOK.md)

## 1. Local workstation limits vs archived GPU run

The local CPU-only workstation cannot run the pinned live model, so local
readiness probes remain `BLOCKED` / `NOT_EXECUTED`. Live execution was completed
separately in the VS Code Google Colab Tesla T4 runtime; its evidence is archived
under `results/live_demo/`.

| Limitation | Evidence / impact | Status |
|---|---|---|
| No CUDA GPU on the local workstation | Local host reports `torch 2.9.1+cpu`, `cuda_available=False`; pinned live runtime requires FP16 CUDA and refuses CPU fallback. | `BLOCKED` locally for live run |
| No pinned Qwen weights locally | HF cache has tokenizer/config only; `LocalHFAdapter.availability()` refuses with “no local weight files … network downloads are disabled”. | `BLOCKED` locally for live run |
| Local `scripts/run_live_demo.py --status-only` probe | Produces honest `status=BLOCKED`, `live_inference_executed=false`, `end_to_end_live_status=NOT_EXECUTED` on the CPU host; it must not overwrite/cite over the archived live evidence. | `NOT_EXECUTED` locally |
| Live end-to-end on VS Code Colab Tesla T4 | `results/live_demo/status.json`: `status=COMPLETE`, `live_inference_executed=true`, `end_to_end_live_status=EXECUTED`; scenario A executed `add_numbers` and returned `{"sum": 42.0}`; evidence archive SHA-256 `957e6243edc1c656ed1fa75ad180f592da91c242a4a96b81f16563dd91751451`. | `COMPLETE` on T4 runtime |
| Local tests use deterministic fake model/tokenizer tensors | They verify adapter/parser/span/feature/gate/execution/audit behavior and refusal logic; they are **not** live Qwen evidence. | `COMPLETE` (tests only) |
| Live demo requires GPU runtime and network model download | Pinned Qwen weights are not bundled in Git or the bundle; notebook cell 4 downloads them in the runtime and cell 4/6 enforces CUDA FP16. | runtime requirement |

## 2. Demo and scenario limitations

| Limitation | Detail |
|---|---|
| Scenario A can legitimately abstain | The live model response may fail parsing/extraction or the frozen RiskGate may return `ABSTAIN` for the generated request. The pipeline never forces `EXECUTE`; the actual outcome is recorded. |
| Scenario B is a manual security test | Scenario B explicitly labelled `SECURITY TEST — NOT LIVE QWEN INFERENCE` performs no Qwen generation and no feature/RiskGate evaluation. It feeds manually supplied malformed/unknown/invalid tool calls to strict parsing and `ControlledExecutor` with a synthetic manual `EXECUTE` input to verify allowlist and argument-validation rejection. |
| Scenario C may be a frozen replay | If no live scenario abstains, scenario C replays frozen locked-test record `java_14` through the unchanged frozen gate and is explicitly labelled `FROZEN BENCHMARK REPLAY — NOT LIVE QWEN INFERENCE`. It is not live generation. |
| Demo execution policy is demo-scoped | `default_execution_policy()` explicitly enables execution for the demo allowlist (`add_numbers`, `echo_text`, `risk_band`) only. Shipped runtime profiles still disable tool execution; the runtime profile configuration was not weakened. |
| Process isolation is not an OS sandbox | `ControlledExecutor` launches allowlisted top-level pure handlers in a fresh killable Python worker process with minimal environment and bounded timeout/output. It does not provide container/VM/OS-level sandboxing. |
| No arbitrary generated code execution | Only allowlisted registered handlers run; generated Python/shell is never executed. |
| One Streamlit server owns Qwen | The existing seven research pages remain offline/frozen-evidence views. The eighth **Live Playground** page uses the production pipeline and its Streamlit server process owns the single pinned Qwen instance; the notebook kernel must not also load Qwen. |
| Evidence depends on GPU runtime | Live scenario evidence must come from an actual GPU run; the archived `results/live_demo/` files are from the VS Code Colab Tesla T4 run verified on 2026-12-31. Local `--status-only` probes produce `BLOCKED` probe files and must not be presented as live evidence. Evidence is transferred from VS Code Colab via the marked base64 archive in notebook cell output when `SLM_EMIT_EVIDENCE_BASE64=1`; typical browser `files.download` is unreliable there. |
| VS Code Colab upload picker unsupported | `google.colab.files.upload()` does not work in the VS Code Colab extension; cell 3 times out the picker after 45 seconds. Upload `results/live_demo/presentation_bundle.zip` via Explorer right-click **Upload to Colab**, then re-run cell 3. The cell rejects the stale archived bundle that lacks the Live Playground files. |
| Preloaded Colab packages | Colab can preload packages (observed: `numpy 2.4.6`, `matplotlib 3.10.0`). GPU preflight and pinned-version verification run in fresh child interpreters, so preloaded kernel modules do not block cell 1/cell 2 or affect the Playground server, which is launched in its own fresh pinned process. |
| Route A and Route B share one GPU | The Streamlit server and notebook kernel must not both load Qwen in the same runtime. Section 7 fails fast while the Route A server is alive; stop the server, restart the runtime, and run one route only. |
| Colab loopback URL is VM-internal | `http://127.0.0.1:8501` printed by the launcher is inside the Colab VM. Opening it on the workstation or via local port-forward can hit a different local CPU-only Streamlit server and show `CUDA GPU UNAVAILABLE`; use the Colab port-proxy iframe. |
| Colab port proxy rewrites Host/Origin | The launcher starts Streamlit with CORS, XSRF, and WebSocket compression disabled for the loopback-only server so the authenticated Colab port-proxy WebSocket handshake is accepted. With Streamlit defaults the iframe can show a permanent loading skeleton because `/_stcore/stream` returns HTTP 403. If the inline iframe still fails to connect in a particular browser/network, no public tunnel is allowed; fall back to notebook Route B. |
| Stale extraction can shadow a new bundle | `/content/SLM-ToolGate` persists across Colab runtime restarts. The notebook section 3 bundle cell now compares its manifest with the newest valid uploaded bundle ZIP and re-extracts when stale; the launcher also replaces only a verified stale project Streamlit process on the requested port. Unknown processes are never stopped. |
| Browser proxy verification cannot be done from inside the runtime | `scripts/diagnose_live_playground.py` verifies local/static checks, runtime preflight, health, root shell, static assets, host-config, startup log errors, proxy flags, and a loopback WebSocket handshake with a proxy-style mismatched `Origin`. It always reports browser Colab proxy rendering / real iframe WebSocket / Qwen load / inference as `NOT_VERIFIED`; verify `/_stcore/stream` status 101 in browser Chrome DevTools and observe the rendered `MODEL NOT LOADED` page before claiming success. |
| Model load is a blocking first-load action | Clicking **LOAD PINNED QWEN MODEL** loads the pinned FP16 CUDA weights synchronously inside the single Streamlit server process (~30-90 s). The page shows a visible `st.status` progress/error panel and then reruns; subsequent reruns reuse the cached runtime and do not reload Qwen. Initial page render happens before any Qwen load. |

## 3. Model, parser, and feature limitations

| Limitation | Detail |
|---|---|
| Pinned single model only | `Qwen/Qwen2.5-3B-Instruct` revision `aa8e72537993ba99e69dfaafa59ed015b17504d1` only; no model substitution, quantization, or CPU fallback. Stage 5 Llama remains `DEFERRED` by prior single-model scope. |
| Pinned embedder required offline | `query_tool_cosine` uses `sentence-transformers/all-MiniLM-L6-v2` revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`; it must be cached in the runtime before feature extraction with `local_files_only=True`. |
| Parse strictness can fail closed | Malformed JSON, invalid argument strings, non-object arguments, empty names, unclosed blocks, and excess closing tags increment malformed counters rather than being silently coerced. Such requests are `BLOCKED` and not scored. |
| Fallback parser compatibility extension | OpenAI-style `{"tool_calls": [...]}`/`{"calls": [...]}` wrappers are accepted only in the no-tag fallback path; invalid argument strings still fail. |
| Model chat-template tool support | The adapter calls `apply_chat_template(..., tools=...)` when supported and falls back to message-only templating if the tokenizer does not accept `tools`; the rendered prompt format is then tokenizer-dependent. |
| MiniLM runs on CPU in the notebook | `MiniLMEmbedder` does not move the embedding backbone to CUDA; extraction is exact but slower than GPU embedding. |
| Output token budgets | Generation is greedy at `max_new_tokens=512` with one retry at `1024` if truncated without EOS. If both attempts are truncated, the response is still parsed/featurized honestly and `hit_max_tokens` is recorded. |
| Logits vs scores | `generate()` requests `return_dict_in_generate=True, output_scores=True, output_logits=True`. Exact V5.2 token statistics use raw `output_logits` when exposed; processed `scores` are only a fallback and the actual source is recorded as `tool_call_diagnostics.token_stat_source`. If neither is returned, generation raises rather than fabricating token features. |

## 4. Frozen research and claim boundaries

| Boundary | Detail |
|---|---|
| Frozen artifacts unchanged | LightGBM Configuration C, Platt calibrator, original splits/labels, Phase 1–4 results, and 608-row locked-test replay were not modified, refit, or retrained. Frozen integrity checks remain active at service startup. |
| No fabricated live evidence | No live Qwen outputs, token statistics, predictions, execution results, or audit entries are fabricated or simulated for reporting. Synthetic tests are labelled as such. |
| Live success criteria are strict | Claiming live scenario A success requires actual live generation evidence, all 18 features `COMPLETE`, frozen RiskGate `EXECUTE`, and controlled executor `EXECUTED`. |
| Licensing/redistribution unresolved | Benchmark-derived `data/`, `models/`, and `results/` remain excluded from Git; model weights are not bundled in `presentation_bundle.zip` (or the archived `live_demo_bundle.zip`) and must be downloaded under the runtime’s applicable model licenses/terms. |
| No cloud/Git remote operations performed | Work is local-only; no GitHub/remote/auth/push/PR/tag/release/cloud operations were performed. |
| Docker build unverified | As recorded in prior V3 reporting, local Docker daemon was unavailable; this integration did not change Docker assets or claim a build. |

## 5. Interpretation checklist

Before making the claim “live end-to-end verified”, check all of the following in
the GPU-run evidence:

1. `run_summary.json` has `live_inference_executed: true` and model ID/revision
   matching the pinned values.
2. Scenario A JSON contains real generated token IDs, token steps, raw
   response, and parse diagnostics from the GPU run. Scenario B must remain
   labelled `SECURITY TEST — NOT LIVE QWEN INFERENCE` (`mode="manual_security_test"`,
   `live_qwen_inference=false`) and must not contain claimed live generation.
3. Feature validation for live scenario A shows all 18 entries `COMPLETE`.
4. `monitoring_events.jsonl` and `audit.jsonl` contain events matching the
   request IDs.
5. Scenario A execution status is `EXECUTED` only if gate decision was
   `EXECUTE`; otherwise report the actual `ABSTAIN`/`BLOCKED` outcome.
6. Scenario C is labelled live only when `mode == "live_qwen_inference_abstain"`;
   otherwise show `FROZEN BENCHMARK REPLAY — NOT LIVE QWEN INFERENCE`.
