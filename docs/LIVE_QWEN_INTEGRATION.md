# Live Qwen Integration

**Scope:** the actual live `Qwen/Qwen2.5-3B-Instruct` generation path wired into
the existing SLM-ToolGate V3 components and prepared for an interactive GPU demo.
**Date:** 2026-12-31
**Status vocabulary:** `COMPLETE`, `READY`, `PARTIAL`, `BLOCKED`, `DEFERRED`, `FAILED`, `NOT_EXECUTED`.

## 1. What is integrated

```text
user query + tool schemas
  -> LocalHFAdapter.generate()  [pinned Qwen2.5-3B-Instruct, revision aa8e72537993ba99e69dfaafa59ed015b17504d1]
       - tokenizer(prompt, return_tensors="pt")
       - model.generate(..., do_sample=False, repetition_penalty=1.0,
                        max_new_tokens=512, return_dict_in_generate=True,
                        output_scores=True, output_logits=True)
       - retry once at max_new_tokens=1024 if truncated without EOS
       - terminal EOS removed from ids/logits/stats/length/text
       - full-vocabulary probability margin = top1_prob - top2_prob
       - token kinds from exact V5.2 char-offset spans (name/args/other)
  -> exact V5.2 parser (adapters/parsing.py)
       - <tool_call> blocks (single object or list), strict _coerce_call,
         malformed counter, no silent "{}" coercion
  -> ProductionInferenceService.analyze_generation_result()
  -> FeatureExtractor (exact 18 Configuration C features)
  -> fail-closed all-18-COMPLETE extraction-status gate
  -> frozen RiskGate (LightGBM Configuration C + Platt calibrator + group CRC
     alpha=0.05, lambda=0.17501723653727247)
  -> ProductionInferenceOutcome (COMPLETE with EXECUTE/ABSTAIN, or BLOCKED with no score)
  -> ControlledExecutor (only if demo policy explicitly enables execution and
     decision == EXECUTE; allowlisted pure handlers only; separate worker process)
  -> MonitoringStore (COMPLETE decisions only) + append-only JSONL audit log
```

No component was replaced with a parallel stack. The integration uses:

| Component | Path |
|---|---|
| Model adapter contract | `src/slm_toolgate/adapters/base.py` |
| V5.2 parser and span helpers | `src/slm_toolgate/adapters/parsing.py` |
| Local Hugging Face adapter | `src/slm_toolgate/adapters/local_hf.py` |
| Feature extractor / `GenerationTrace` | `src/slm_toolgate/features/extractor.py` |
| Pinned local MiniLM embedder | `src/slm_toolgate/features/embeddings.py` |
| Production pipeline bridge | `src/slm_toolgate/services/production_inference.py` |
| Live demo orchestration/scenarios | `src/slm_toolgate/services/live_demo.py` |
| Frozen RiskGate | `src/gate/risk_gate.py`, `src/gate/gate_config.py` |
| Controlled execution / audit | `src/slm_toolgate/execution/executor.py`, `audit.py` |
| Monitoring | `src/slm_toolgate/monitoring/monitoring.py` |
| Colab bundle builder | `scripts/build_live_demo_bundle.py` |
| Live Playground launcher | `scripts/launch_live_playground_colab.py` |
| Layered Playground diagnostics | `scripts/diagnose_live_playground.py` |
| Live demo CLI / probe | `scripts/run_live_demo.py` |
| Interactive Colab notebook | `notebooks/04_SLM-ToolGate_Live_Qwen_Demo.ipynb` |

The seven offline Streamlit research destinations are unchanged. V4 adds an eighth explicit opt-in **Live Playground** destination that reuses the same production services; its local server/UI checks and the notebook Route B evidence are distinct verification scopes (see [Live Playground Guide](LIVE_PLAYGROUND_GUIDE.md)).

## 2. Pinned model/runtime contract

| Item | Value |
|---|---|
| Generation model | `Qwen/Qwen2.5-3B-Instruct` |
| Model revision | `aa8e72537993ba99e69dfaafa59ed015b17504d1` |
| Runtime | CUDA GPU (Tesla T4 target), `torch.float16`, `device_map="auto"`, `low_cpu_mem_usage=True`, `trust_remote_code=False` |
| Quantization / substitution | none; adapter refuses to fall back to CPU or another model when `require_cuda=True` |
| Decoding | greedy `do_sample=False`, seed `42`, `repetition_penalty=1.0` |
| Token budget | `max_new_tokens=512`, retry once at `1024` if limit hit without EOS |
| Decode flags | `skip_special_tokens=False`, `clean_up_tokenization_spaces=False` |
| Embedding model for `query_tool_cosine` | `sentence-transformers/all-MiniLM-L6-v2` revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41` |
| Local-only loading | `LocalHFAdapter` defaults to `local_files_only=True`; requires real local weight files |

### V5.2 alignment details

The recovered reference notebook `BFCL_Qwen25_V5_2_COMPLETE_3975_T4.ipynb`
cells 9, 11, 13, 18, 20, and 28 were used verbatim for:

- `_coerce_call` and `parse_tool_calls` behavior/diagnostics
  (`tool_call_attempted`, `malformed_tool_blocks`, `parse_complete`,
  `syntax_valid`);
- `token_char_ends`, `call_spans`, and `span_token_indices` span mapping;
- `per_token_stats`: chosen-token log-probability, full-vocabulary entropy
  `-(p * log_p).sum()`, and top-1/top-2 **probability** margin from
  `log_softmax(...).exp()`;
- prompt tokenization via `tokenizer(prompt, return_tensors="pt")` and prompt
  length from `encoded["input_ids"].shape[1]`;
- `generate(..., return_dict_in_generate=True, output_scores=True,
  output_logits=True)` and `output.logits[:n_tokens]`; raw logits are preferred
  for exact V5.2 token statistics (processed `scores` are only a fallback and the
  actual source is recorded in `tool_call_diagnostics.token_stat_source`);
- gathering EOS IDs from both `tokenizer.eos_token_id` and
  `model.generation_config.eos_token_id`, removing terminal EOS before
  statistics, and retrying at 1024 tokens when truncated;
- response decoding with `skip_special_tokens=False` and
  `clean_up_tokenization_spaces=False`.

The fallback parser keeps a narrow compatibility extension for untagged
OpenAI-style `{"tool_calls": [...]}` / `{"calls": [...]}` wrappers used by
existing callers. Invalid argument strings still fail validation instead of
being coerced to `{}`.

## 3. Frozen research preservation

Unchanged frozen policy constants:

- LightGBM Configuration C, 18 features, exact order;
- frozen Platt calibrator;
- group-CRC policy `group_crc_alpha_0.05`, `alpha=0.05`,
  `lambda=0.17501723653727247`, loss unit `near_duplicate_groups`;
- original splits/labels, Phase 1-4 results, 608-row locked-test replay,
  existing V1/V2/V3 history.

No retraining, refit, threshold change, feature fabrication, or forced
`EXECUTE`/`ABSTAIN` occurs in the integration. `ProductionInferenceService`
still verifies frozen input hashes at startup and still blocks any request where
any of the 18 extraction statuses is not `COMPLETE`.

## 4. Demo scenarios and honest labeling

The runner is in `src/slm_toolgate/services/live_demo.py`; evidence is written
under `results/live_demo/`.

| Scenario | What runs | Honest success criterion |
|---|---|---|
| A — valid live execution | Live Qwen generation with `add_numbers` tool, exact parser/features, frozen RiskGate, controlled execution with explicit demo allowlist | Requires real generated call, all 18 features `COMPLETE`, RiskGate `EXECUTE`, and `ControlledExecutor` status `EXECUTED` with `sum=42.0`. If RiskGate returns `ABSTAIN`, record it honestly; do not force execution. |
| B — invalid/unknown tool rejection | **Manual negative security test, not a live Qwen call**: a manually supplied malformed tool-call payload is parsed strictly; manually supplied unknown-tool and invalid-argument calls are sent to `ControlledExecutor` with a synthetic manual `EXECUTE` input solely to reach the allowlist/validation boundary. Evidence banner is `SECURITY TEST — NOT LIVE QWEN INFERENCE` and `mode="manual_security_test"`, `live_qwen_inference=false`. | Malformed parser input yields no calls and increments malformed diagnostics; `unregistered_lookup` is rejected with `tool_not_in_allowlist`; `add_numbers` missing required argument `b` is rejected; `anything_executed` is false. No Qwen generation or feature extraction occurs. |
| C — abstention | If the live scenario A produced `COMPLETE` + `ABSTAIN`, that live ABSTAIN is copied into scenario C (`mode="live_qwen_inference_abstain"`). Otherwise a frozen locked-test feature vector (`java_14`) is replayed through the unchanged frozen RiskGate with `mode="frozen_benchmark_replay"`, `live_qwen_inference=false`, and banner `FROZEN BENCHMARK REPLAY — NOT LIVE QWEN INFERENCE`. | Scenario C must never be described as live when `mode="frozen_benchmark_replay"`. |

Controlled execution is explicitly enabled only for the demo via
`default_execution_policy()` (`enabled=True`, allowlist
`add_numbers`, `echo_text`, `risk_band`, `require_execute_decision=True`). The
runtime profiles file is not weakened. `ControlledExecutor` runs allowlisted
top-level pure handlers in a fresh worker subprocess with timeout/output limits;
that is **process isolation**, not a full OS sandbox.

## 5. Reproducible Colab GPU path

### 5.1 Build the bundle locally

From the local project root:

```powershell
& 'C:\Users\User\AppData\Local\Programs\Python\Python313\python.exe' scripts/build_live_demo_bundle.py --output results/live_demo/presentation_bundle.zip
```

The default output is now `results/live_demo/presentation_bundle.zip`, the
Playground notebook bundle; the archived `results/live_demo/live_demo_bundle.zip`
is the older notebook-only bundle without the Live Playground files and must not
be overwritten or uploaded for the Playground route.

The bundle contains source, configs, the live-demo notebook/docs/scripts, and
only the minimal frozen processed artifacts required by frozen gate input
verification and frozen replay:

- `data/processed/phase2_official_ast_v1.csv`
- `data/processed/phase2_official_ast_split_v1.csv`
- `results/phase2/split_metadata.json`
- `results/phase2/lightgbm/fold_assignments.csv`
- `results/phase2/lightgbm/feature_lists.json`
- `models/lightgbm/C_lightgbm.joblib`
- `models/phase3/selected_calibrator.joblib`
- `results/phase3/selected_calibrator_metadata.json`
- `results/phase3/crc_threshold_results.csv`

It contains **no Qwen weights, no MiniLM weights, and no raw upstream
benchmark bundle**. The builder verifies `verify_gate_frozen_inputs()` before
writing the archive and records SHA-256/size for every bundled file in
`LIVE_DEMO_BUNDLE_MANIFEST.json`.

### 5.2 Run the notebook in Colab

#### Browser Google Colab

1. Open `notebooks/04_SLM-ToolGate_Live_Qwen_Demo.ipynb` in Google Colab.
2. Select **Runtime -> Change runtime type -> GPU** (T4 target, at least 10 GB VRAM).
3. Run cell 1; it stops before downloads if CUDA is unavailable.
4. Run cell 2 to install pinned dependencies while leaving CUDA PyTorch intact.
   The cell verifies the exact installed/imported versions (`numpy 2.3.4`,
   `pandas 2.3.3`, etc.) in a fresh child Python interpreter, so packages
   preloaded in the notebook kernel do not cause false mismatches.
5. Run the section 3 bundle code cell to load
   `results/live_demo/presentation_bundle.zip`. Prefer placing it at
   `/content/presentation_bundle.zip`; the cell validates ZIP contents, rejects
   the old bundle that lacks the Live Playground/diagnostic files, uses the
   fresh bundle, compares its manifest against any existing
   `/content/SLM-ToolGate` extraction, **re-extracts when the existing
   extraction is STALE**, extracts to `/content/SLM-ToolGate`, and verifies
   every manifest hash. If no fresh bundle is present it opens the upload
   picker. If the picker is interrupted, upload the fresh zip and re-run the
   bundle cell; do not restart the GPU runtime.
6. Run cell 4, the only model-weight network step in the runtime:
   - downloads pinned `Qwen/Qwen2.5-3B-Instruct` at revision
     `aa8e72537993ba99e69dfaafa59ed015b17504d1` to
     `/content/qwen25_3b_pinned` and verifies the commit SHA;
   - downloads pinned `sentence-transformers/all-MiniLM-L6-v2` at revision
     `1110a243fdf4706b3f48f1d95db1a4f5529b4d41` into the local HF cache so
     feature extraction works offline afterward (`local_files_only=True`).
7. Run cell 5 to verify readiness and frozen artifacts (`READY` required).
8. For Route B, run section 7 to load Qwen in FP16 on CUDA and initialize
   `ProductionInferenceService` with integrity verification. It refuses to run
   while the Route A Streamlit server is alive; use only one route per runtime.
   For Route A, run section 6 instead and use the browser Colab port-proxy
   iframe; never open the internal `127.0.0.1:8501` URL on your laptop. The
   launcher passes proxy-compatible Streamlit transport flags
   (`--server.enableCORS false`, `--server.enableXsrfProtection false`,
   `--server.enableWebsocketCompression false`) because the Colab proxy rewrites
   `Host`/`Origin`; without them the page can remain on the loading skeleton.
   The route cell also runs `scripts/diagnose_live_playground.py
   --server-mode inspect` and writes
   `results/playground/playground_diagnostics.json`. It verifies the runtime
   layers and explicitly reports browser Colab proxy rendering, Qwen load, and
   live inference as `NOT_VERIFIED` until observed/clicked in the browser
   iframe (check `/_stcore/stream` status 101 in Chrome DevTools).
9. Optionally run cell 7 for one custom interactive query
   (`RUN_INTERACTIVE = True`).
10. Run cell 8 to execute scenarios A, B, and C and write evidence under
    `/content/SLM-ToolGate/results/live_demo/`.
11. Run cell 9 to zip and download the evidence; copy it back locally.

#### VS Code Google Colab extension (verified T4 path on 2026-12-31)

1. Open the repository folder in VS Code, open the `Google Colab` extension,
   and connect a GPU runtime (T4 target). The notebook must be connected to the
   Colab kernel (`Remote` kernel shown in the notebook toolbar).
2. Upload the freshly built bundle **before** running cell 3: in the VS Code
   Explorer, right-click `results/live_demo/presentation_bundle.zip` and choose
   **Upload to Colab**. The extension copies the zip to the remote runtime
   under `/content/` (cell 3 checks `/content/presentation_bundle.zip`,
   `/content/live_demo_bundle.zip`, nested `results/live_demo/` paths, and
   Drive paths, and rejects old bundles that lack the Live Playground files).
   Do **not** use the command palette for this step: that command has no
   Explorer file argument. `google.colab.files.upload()` does not work in the
   VS Code Colab extension, so cell 3 times out the picker after 45 seconds
   and prints this recovery path instead of hanging.
3. Cell 1 probes PyTorch/CUDA and cell 2 verifies pinned packages in fresh
   child interpreters, so the previously observed preloaded `numpy 2.4.6` /
   `matplotlib 3.10.0` modules no longer cause a false mismatch. Cell 5 also
   probes readiness in a fresh child interpreter. If a command still reports a
   genuine mismatch, verify the terminal output was a failed `pip` install
   before continuing; do not proceed on unpinned versions.
4. For evidence retrieval without browser downloads, set
    `SLM_EMIT_EVIDENCE_BASE64=1` in the remote kernel before running the final
    cell (for example `import os; os.environ["SLM_EMIT_EVIDENCE_BASE64"]="1"`).
    The final cell prints `EVIDENCE_ZIP_BASE64_BEGIN` / `EVIDENCE_ZIP_BASE64_END`
    around the base64 of `slm_toolgate_live_demo_evidence.zip`, plus the archive
    SHA-256. Save the notebook in VS Code, decode that block locally into
    `results/live_demo/`, and verify the SHA-256 matches. With the default
    `SLM_EMIT_EVIDENCE_BASE64=0`, browser Colab uses `files.download` instead;
    in VS Code Colab prefer the base64 path. Never fabricate evidence if
    decoding or the SHA-256 check fails.

The notebook uses one GPU kernel/kernel process for model load, live generation,
feature extraction, gate scoring, execution, and evidence capture.

### 5.3 Local CLI

```powershell
# Readiness probe only; writes honest BLOCKED/READY status.json and performs no generation
& 'C:\Users\User\AppData\Local\Programs\Python\Python313\python.exe' scripts/run_live_demo.py --status-only

# On a CUDA host with local pinned weights already present (no network downloads)
& 'C:\Users\User\AppData\Local\Programs\Python\Python313\python.exe' scripts/run_live_demo.py --model-path <local-pinned-qwen-snapshot-dir>
```

The CLI never downloads weights and does not fall back to another model.

## 6. Evidence files under `results/live_demo/`

| File | Contents |
|---|---|
| `runtime_info.json` | Actual runtime facts: Python/platform, packages, torch/CUDA/GPU, disk, pinned model config/loaded state, MiniLM cache, frozen gate hashes; written by live run or honest readiness probe |
| `qwen_smoke_test.json` | Actual live scenario A generation evidence: raw response, parse diagnostics, token counts, EOS/retry status, token-stat source; `NOT_EXECUTED`/`FAILED` if no live generation occurred |
| `live_inference_evidence.json` | Consolidated actual live Qwen generation record(s) only (scenario B manual security test is excluded) |
| `feature_validation.json` | Per-feature value, extraction status, completeness, bounds validation, missing/rejected features, fail-closed outcome for live scenario A |
| `riskgate_decision.json` | Actual frozen RiskGate evaluation: raw/calibrated probability, alpha, lambda, policy, rule, reason, frozen hashes; or `NOT_EVALUATED` when blocked/failed |
| `execution_audit.json` | Controlled execution summaries and actual append-only audit events from `audit.jsonl` (`isolation: "process"`) |
| `status.json` | Honest readiness/last-run status (`BLOCKED`/`NOT_EXECUTED` locally; `COMPLETE`/`EXECUTED` only after a live GPU run; `FAILED` on runtime failure) |
| `run_summary.json` | Post-live-run summary, scenario outcomes, evidence-derived claims flags, artifact counts |
| `scenario_A_valid_execution.json` | Live scenario A generation metadata/trace, parsed calls, features/statuses, frozen gate outcome, execution result |
| `scenario_B_unknown_tool_rejection.json` | Manual negative security test evidence (`SECURITY TEST — NOT LIVE QWEN INFERENCE`) with parser/executor rejection checks |
| `scenario_C_abstain.json` | Live abstain evidence or explicitly labelled frozen replay evidence |
| `monitoring_events.jsonl` | `MonitoringStore` prediction events for `COMPLETE` decisions only |
| `audit.jsonl` | Append-only execution request/result/call audit events; calls include redacted arguments and `isolation: "process"` |
| `preflight_status.json` | Notebook readiness snapshot |
| `presentation_bundle.zip` | Current source/frozen-artifact bundle with Live Playground files (no model weights); archived `live_demo_bundle.zip` is the older notebook-only bundle |

`results/` is git-ignored. Copy Colab-downloaded evidence back into the local
`results/live_demo/` directory to archive it.

## 7. Actual execution status

### 7.1 Local workstation (tests and readiness probe only)

| Check | Result |
|---|---|
| Python/torch runtime | Python 3.13, `torch 2.9.1+cpu`, `cuda_available=False` |
| Local Qwen weights | absent (HF cache has tokenizer/config only); `LocalHFAdapter` refuses load |
| Pinned MiniLM cache | present locally |
| Frozen gate inputs | present and verified by tests |
| Synthetic fake-model pipeline/parser/adapter tests | executed locally with deterministic fake tensors; **not** live Qwen inference |
| Local readiness probe (`--status-only`) | writes the honest CPU-host result `status=BLOCKED`, `live_inference_executed=false`, `end_to_end_live_status=NOT_EXECUTED`; it is **not** the archived live evidence below |

### 7.2 Archived live run — VS Code Colab Tesla T4 (2026-12-31, notebook Route B)

The notebook Route B kernel path was run end-to-end in the VS Code Google Colab
extension on a Tesla T4 runtime. The output archive was decoded from the
notebook output into local `results/live_demo/`; the evidence archive SHA-256
recorded by the notebook is
`957e6243edc1c656ed1fa75ad180f592da91c242a4a96b81f16563dd91751451` and was
verified after decoding.

| Check | Actual recorded result |
|---|---|
| Runtime | Linux x86_64, Python 3.13.18, `torch 2.14.1+cu130`, CUDA available, Tesla T4 14.56 GB, compute capability 7.5 |
| Pinned loaded packages | `numpy 2.3.4`, `pandas 2.3.3`, `scipy 1.16.3`, `scikit-learn 1.8.0`, `lightgbm 4.7.0`, `joblib 1.5.3`, `PyYAML 6.0.3`, `transformers 4.57.6`, `accelerate 1.16.0`, `safetensors 0.8.0` |
| Model load | `Qwen/Qwen2.5-3B-Instruct` revision `aa8e72537993ba99e69dfaafa59ed015b17504d1`, local path `/content/qwen25_3b_pinned`, device `cuda`, dtype `float16`, quantization `none`, `loaded=true`; pinned MiniLM cached |
| Live scenario A generation (request `live-demo-A-797c3fe80d`) | 247 prompt tokens, 27 generated tokens, `finish_reason=stop`, `ended_with_eos=true`, `retry_count=0`, `token_stat_source=logits`; raw response `<tool_call>\n{"name": "add_numbers", "arguments": {"a": 17, "b": 25}}\n</tool_call>`; parsed 1 call |
| Feature validation | all 18 features `COMPLETE`, no missing/imputed/rejected features, all bounds valid |
| Frozen RiskGate | raw probability `0.04745771022159122`, calibrated probability `0.020987570801029313` <= frozen lambda `0.17501723653727247` (alpha 0.05, `group_crc_alpha_0.05`) -> `EXECUTE`; frozen hashes match |
| Controlled execution | `add_numbers` status `EXECUTED`, output `{"sum": 42.0}`, worker-process isolation; scenario A emitted 3 audit events |
| Scenario B | `manual_security_test`, `live_qwen_inference=false`, banner `SECURITY TEST — NOT LIVE QWEN INFERENCE`; malformed parser arguments rejected; `unregistered_lookup` rejected (`tool_not_in_allowlist`); `add_numbers` missing `b` rejected; `anything_executed=false` |
| Scenario C | `frozen_benchmark_replay`, `live_qwen_inference=false`, banner `FROZEN BENCHMARK REPLAY — NOT LIVE QWEN INFERENCE`; frozen record `java_14` -> `ABSTAIN` with calibrated probability `0.34691238768081273` > lambda; execution skipped |
| Monitoring / audit | `monitoring_events.jsonl` has 2 prediction events (scenarios A and C, both `COMPLETE`); `audit.jsonl` has 5 events (3 from A, 2 request/result events from B) |
| Status files | `status.json`: `status=COMPLETE`, `live_inference_executed=true`, `end_to_end_live_status=EXECUTED`, `no_fabricated_outputs=true`; `run_summary.json` claims are derived from the actual records |

Scenario C was a frozen replay because live scenario A executed rather than
abstained. Scenario B remains a manual security test, not live Qwen inference.
The local CPU-only host still cannot execute live Qwen and its `--status-only`
probe must not be cited as live evidence; the archived `results/live_demo/`
evidence is from the T4 Route B notebook run above. It is not archived evidence
that the V4 Streamlit Live Playground browser/GPU route executed; browser Colab
iframe rendering and live GPU Playground inference were not independently
verified in this workspace.
