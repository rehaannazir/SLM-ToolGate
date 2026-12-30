# UI Redesign and Real-Browser QA Report

**Project:** SLM-ToolGate / ToolGuard  
**Date:** 2026-12-30  
**Mode:** Local-only. No GitHub authentication/API, remote Git operation, cloud deployment, or network benchmark call was performed.  
**Related reports:** `reports/UI_AND_ARCHITECTURE_AUDIT.md` (19-area pre-redesign baseline), `reports/RESTRUCTURING_CHANGELOG.md`, `reports/FINAL_REDESIGN_EXECUTION_REPORT.md`.

## 1. Scope actually reviewed

ToolGuard was rebuilt as a seven-destination dark Streamlit application on top of the frozen risk engine:

1. Overview (page title **ToolGuard**)
2. Risk Assessment
3. Model Performance
4. Dataset Explorer
5. Methodology
6. Research Experiments
7. System Diagnostics

The visual QA below was performed against the **real running Streamlit server** (`python -m streamlit run app.py --server.port 8531 --server.address 127.0.0.1`), not mocked HTML or Streamlit AppTest output. The server was started fresh after the final CSS/HTML fixes so the browser received the current files.

## 2. Browser, tooling, and viewports

| Item | Actual QA setting |
|---|---|
| Browser | Google Chrome (`C:\Program Files\Google\Chrome\Application\chrome.exe`) in `--headless=new` mode |
| Automation | Chrome DevTools Protocol over WebSocket (`websocket-client`), direct `Runtime.evaluate`, `Page.captureScreenshot`, `Emulation.setDeviceMetricsOverride` |
| Server URL | `http://127.0.0.1:8531` |
| Desktop laptop viewport | `1440 × 900`, device scale factor `1` |
| Smaller laptop viewport | `1366 × 768`, device scale factor `1` |
| Runtime | Python 3.13.5, Streamlit 1.52.2, Plotly 6.5.0, Windows desktop |
| Screenshot location | `docs/screenshots/` (10 PNGs, listed in section 6) |
| Extra QA captures | `%TEMP%\tg_qa\` (scrolled mid-page views, tab views, revealed-ABSTAIN view, missing-feature preset, 608-row verification, and seven 1366-wide captures) |
| Runtime exceptions observed | `0` (`[data-testid="stException"]` count 0 on every probe) |
| Console/runtime events observed | `0` (CDP `Runtime.exceptionThrown` / `Log.entryAdded`) |

The browser navigated using the real sidebar navigation buttons and interacted with real Streamlit controls (preset buttons, selectbox state, `RUN RISK ASSESSMENT`, `REVEAL RECORDED OUTCOME`, tab buttons, `VERIFY COMPLETE LOCKED TEST`).

## 3. Checks actually executed

### 3.1 Desktop 1440 × 900 — 25 checks

| Area | Checks actually run | Observed result |
|---|---|---|
| Overview | Initial load, title `.tg-page-title` = `ToolGuard`, two Plotly charts, scrolled frozen-evidence and presets sections | 0 exceptions; no horizontal overflow; charts rendered |
| Risk Assessment — pre-inference | Loaded page, confirmed label-safe section text, asserted failure/success outcome text absent before inference | 0 exceptions; `Ground truth hidden until inference` and `Ground truth is hidden.` present; no recorded label revealed |
| Risk Assessment — EXECUTE | Loaded verified preset `java_10`, clicked `RUN RISK ASSESSMENT`, waited for real result | Decision `EXECUTE`; raw `0.150114`; calibrated `0.067227`; threshold `0.175017`; matches frozen Phase 4; label still hidden until reveal |
| Risk Assessment — explicit reveal | Clicked `REVEAL RECORDED OUTCOME` for `java_10` | Revealed `SUCCESS (y_loss = 0)`; recorded outcome marked "revealed after inference" |
| Risk Assessment — ABSTAIN | Switched to preset `java_14` (result cleared), ran `RUN RISK ASSESSMENT` | Decision `ABSTAIN`; calibrated `0.346912`; label stayed hidden before explicit reveal; revealed QA-only capture showed `FAILURE (y_loss = 1)` / failure avoided |
| Risk Assessment — approved missingness | Switched to `live_multiple_226-100-0`, ran inference | Decision `ABSTAIN`; calibrated `0.321954`; imputed fields `schema_complexity`, `argument_count_ratio`, `query_tool_cosine` shown as approved structural missingness; no non-approved feature listed as missing |
| Model Performance | Page load + three tabs (`Model & calibration selection`, `Category diagnostics`, `Evidence figures`) | 2 Plotly charts on page; 0 exceptions; no overflow |
| Dataset Explorer | Page load + three tabs (`Category explorer`, `Feature & missingness explorer`, `EDA figures`) | 5 Plotly charts on page; images rendered; 0 exceptions; no overflow |
| Methodology | Page load and scrolled 18-feature schema / validation / limitations sections | 0 exceptions; formula and cards rendered as HTML, not code blocks; no overflow |
| Research Experiments | Page load + four tabs (Phase 5A, 5B, 5C, Consolidated comparison) | 0 exceptions; 5 evidence images; no page overflow (wide tables scroll inside their own wrappers) |
| System Diagnostics | Page load + three tabs (Environment & policy, Full 608-row verification, Documentation map), then clicked `VERIFY COMPLETE LOCKED TEST` | 0 exceptions; after manifest rebuild, manifest metric shows **291 / 291 entries verified**; real 608-row verification completed with **608 records, 0 decision mismatches, 0 probability mismatches, max absolute difference 0.0** and a visible zero-mismatch confirmation message |

### 3.2 Smaller laptop 1366 × 768 — 7 checks

All seven destinations were navigated again at `1366 × 768`. Each probe verified:

- Expected page title;
- `stException` count = 0;
- Main content `scrollWidth == clientWidth` (no horizontal page overflow);
- Body `scrollWidth == clientWidth` (`1366 == 1366`).

Captured files: `laptop1366_overview.png`, `laptop1366_risk_assessment.png`, `laptop1366_model_performance.png`, `laptop1366_dataset_explorer.png`, `laptop1366_methodology.png`, `laptop1366_research_experiments.png`, `laptop1366_system_diagnostics.png` under `%TEMP%\tg_qa\`.

### 3.3 Label-safety observations in the live browser

- Pre-inference snapshot did **not** contain `FAILURE (y_loss = 1)` or `SUCCESS (y_loss = 0)`.
- After EXECUTE inference but before reveal, the outcome was still absent; only the explicit reveal control was visible.
- Switching records/presets cleared the prior inference result and reveal state.
- Revealed outcome card is separate from the inference result and was only produced after clicking `REVEAL RECORDED OUTCOME`.
- Approved imputation was surfaced for the missing-feature preset rather than silently hiding or rejecting the record.

## 4. Visual defects found in real browser QA and fixes applied

The first live captures (before the final pass) exposed real rendering defects that unit tests had not caught:

| # | Defect observed in browser | Root cause | Fix applied | Verified by |
|---|---|---|---|---|
| 1 | The 18-feature inspector on Risk Assessment rendered as literal HTML/code (`<div class="tg-feature-name">...`) instead of a table. | Indented multi-line HTML in a `st.markdown(..., unsafe_allow_html=True)` string was parsed by Streamlit Markdown as an indented code block. | Rebuilt `feature_inspector_html()` as compact single-line HTML with no leading indentation/newlines; also compacted the pipeline/stage cards and Methodology formula markup. Added a regression assertion that the inspector HTML is newline-free and starts with the group `<div>`. | Live capture `risk_pre_features.png` and updated Risk Assessment pre-inference page show a rendered table; regression test in `tests/test_toolguard_redesign.py`. |
| 2 | Primary buttons such as `RUN RISK ASSESSMENT` had unreadable low-contrast text; sidebar nav rules did not control alignment/active colors. | Streamlit 1.52 wraps button elements in tooltip/icon containers, so `.stButton > button` (direct child) matched nothing. | Changed all sidebar/main button and download selectors to descendant selectors (`.stButton button`, `.stDownloadButton button`) and made nested paragraph text inherit button color. Kept primary teal background with dark `#071114` text. | Final captures 02–05 and live computed-style/DOM inspection show readable dark text on teal primary button; nav active state styled. |
| 3 | Overview Plotly chart title overlapped its horizontal legend (`Frozen risk–coverage trade-off` / legend markers). | Legend `y=1.02` and automatic title occupied the same top band. | Moved horizontal legend below the plotting area, made bottom/top margins dynamic for title/x-axis presence, and raised default chart height to 380 px. | Final `01_overview.png` and 1366 overview show title and legend separated; test asserts top margin ≥ 60. |
| 4 | Overview preset table displayed literal backticks around preset IDs. | Preset ID was wrapped in Markdown backticks passed through custom HTML table renderer. | Passed plain preset ID and used `monospace_columns=[0]` on `html_table`. | Overview presets section capture (`overview_presets.png`). |
| 5 | Wide Research Experiments table clipped the rightmost column. | `.tg-table-wrap` used `overflow: hidden`, cutting wide HTML tables. | Changed table wrapper to `overflow-x: auto; overflow-y: hidden` so wide tables scroll horizontally inside the card without causing page overflow. | 1440/1366 probes show no page overflow; wide table remains contained. |
| 6 | Model Performance source had mojibake (`Phase 2–5`, `·`, `α`, `λ`). | Encoding corruption in rewritten page strings. | Replaced all affected strings and scanned the repository for further replacement characters (none found). | Static repository test passes; live Model Performance capture shows clean text. |
| 7 | System Diagnostics initially showed `Artifact manifest: 229 / 253` mismatch because source/docs had changed after the pre-redesign manifest. | QA ran before rebuilding `artifacts/manifest.json`. | Rebuilt the manifest after all source/docs/reports were final, restarted the server, and re-ran the live capture. | Final System Diagnostics capture shows **291 / 291** manifest entries verified; live 608-row check is unaffected. |

## 5. What was visually reviewed

- All ten repository screenshots in `docs/screenshots/` were opened and inspected at native resolution.
- Scrolled views were inspected for: long tables, feature tables, evidence images, cards, formula block, preset table, 608-row verification result, and missing-feature result.
- Tab states on Model Performance (3), Dataset Explorer (3), Research Experiments (4), and System Diagnostics (3) were opened in the real browser.
- Confirmed dark theme surfaces, borders, text hierarchy, accent colors, status pills, cards, Plotly dark backgrounds, sidebar grouping, active navigation state, and absence of default Streamlit chrome/footer/toolbar.

## 6. Repository screenshot inventory

| File | Viewport | Content |
|---|---|---|
| `docs/screenshots/01_overview.png` | 1440 × 900 | ToolGuard Overview: metric cards, risk–coverage decision surface, execution footprint |
| `docs/screenshots/02_risk_assessment_pre_inference.png` | 1440 × 900 | Risk Assessment before inference: presets, record metadata, label-safe inspection, grouped 18-feature inspector |
| `docs/screenshots/03_risk_assessment_execute.png` | 1440 × 900 | EXECUTE result for `java_10`: raw/calibrated probabilities, λ, decision, timing, integrity, Phase 4 comparison |
| `docs/screenshots/04_risk_assessment_abstain.png` | 1440 × 900 | ABSTAIN result for `java_14`: probability gauge, decision, threshold, comparison table |
| `docs/screenshots/05_risk_assessment_revealed.png` | 1440 × 900 | Explicitly revealed recorded outcome for `java_10` after inference |
| `docs/screenshots/06_model_performance.png` | 1440 × 900 | Model Performance: locked-test metrics and selective-execution policy tables |
| `docs/screenshots/07_dataset_explorer.png` | 1440 × 900 | Dataset Explorer: cohort metrics, provenance notice, grouped split chart |
| `docs/screenshots/08_methodology.png` | 1440 × 900 | Methodology: seven-stage evidence pipeline cards |
| `docs/screenshots/09_research_experiments.png` | 1440 × 900 | Research Experiments: replay metrics and Phase 5A schema-drift evidence |
| `docs/screenshots/10_system_diagnostics.png` | 1440 × 900 | System Diagnostics: integrity checks, dependency/environment status, verification entry point |

## 7. Honest limitations of the QA performed

- Browser QA was executed only in **headless Google Chrome** via CDP on Windows. Firefox, Safari, Edge, tablet, and phone viewports were not tested.
- Only two desktop laptop viewports were checked: **1440 × 900** and **1366 × 768**. No 4K/ultrawide or narrow/mobile responsive breakpoints were verified.
- Visual inspection was manual review of captured PNGs; there is no automated pixel-diff baseline and no formal WCAG contrast-ratio audit. Contrast and hierarchy were judged visually and by computed styles for the affected primary button.
- Plotly hover tooltips, keyboard-only navigation, screen-reader output, and focus-order accessibility were not exhaustively exercised beyond verifying button click behavior and absence of runtime exceptions.
- The QA script saved screenshots and summary evidence under `%TEMP%\tg_qa\`; those extra captures are local QA artifacts, not committed deliverable screenshots. Only the ten files in `docs/screenshots/` are referenced by documentation.
- The live server session was a single local process with no concurrency/load test. Streamlit rerun timing and inference latency vary by machine; timing shown in screenshots is one observed run.
- System Diagnostics manifest numbers depend on the final repository state at capture time; rebuilding the manifest after later edits changes the displayed count but not the verification result.

## 8. Reproduction

PowerShell, from the repository root:

```powershell
python -m streamlit run app.py --server.port 8531 --server.address 127.0.0.1
```

Then open `http://127.0.0.1:8531`, navigate the seven sidebar destinations, and run the Risk Assessment presets and System Diagnostics verification. The CDP capture script used for this report lived outside the repository at `%TEMP%\tg_visual_qa.py` and was run with `python "$env:TEMP\tg_visual_qa.py" http://127.0.0.1:8531`.
