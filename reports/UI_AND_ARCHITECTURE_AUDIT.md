# UI and Architecture Audit — Pre-Redesign Baseline

**Date:** 2026-12-30  
**Scope:** Current local SLM-ToolGate repository at commit `bc5c9c1` (`restructure/toolguard`)  
**Mode:** Local-only audit; no remote or GitHub operation was performed.  
**Evidence:** Direct filesystem inspection, Python AST inspection, live Streamlit 1.52.2 rendering, baseline screenshots at 1440×900, and baseline validation commands.

## 0. Baseline verification actually run

Before any redesign edit, the current state was re-verified rather than assumed:

| Check | Observed result |
|---|---|
| `python scripts/check_repository.py` | 7 passed, 0 failed; 119 frozen files verified; 253/253 manifest entries verified |
| `python scripts/verify_fresh_inference.py` | 608 records; 0 decision mismatches; 0 probability mismatches; max raw and calibrated difference 0.0 |
| `python scripts/verify_artifacts.py` | 253/253 entries verified |
| `python scripts/run_tests.py` | 186 passed |
| Live Streamlit server | Healthy; Overview rendered and captured at 1440×900 |
| Git state | Clean branch `restructure/toolguard` at `bc5c9c1`; no remote operations performed |

A fresh full-project backup was created outside the repository before changes at `C:\Users\User\AppData\Local\Temp\SLM-ToolGate_backup_20261230_pre_redesign.zip` (375 files, 50,675,487 bytes, SHA-256 `ec107d9d6fa6754a132742bfa86874516dcf254e755759c58de5b22fb1727b55`). The pre-redesign manifest is preserved in Git commit `bc5c9c1`; a separate snapshot of the 119 frozen entries was saved outside the repository for end-of-task comparison.

---

## 1. Current architecture

The repository has a strong research core but a thin, flat presentation layer:

- `app.py` (1,798 lines, 77,819 bytes) is both the entry point and the entire application: styling, sidebar, 7 page renderers, all HTML components, and inference orchestration live in one file.
- `src/gate/` is the frozen operational engine. It must remain unchanged.
- `src/slm_toolgate/` contains 7 flat modules: `config.py`, `data.py`, `integrity.py`, `metrics.py`, `model.py`, `paths.py`, `__init__.py`.
- `scripts/` contains 8 functional validation/helper scripts.
- `tests/` contains 15 existing research test modules and 4 ToolGuard test modules, all flat.
- `configs/` contains 4 YAML files that mirror frozen constants and are validated against `src/gate/gate_config.py`.
- Research artifacts remain in their original `data/`, `models/`, and `results/` paths and are protected by hashes.

The dependency direction is currently `app.py → flat slm_toolgate modules → frozen gate / artifacts`. There is no application service boundary worth the name: page code calls data, metrics, integrity, and model functions directly. The presentation layer has no theme system, no reusable layout/components package, and no page modules.

## 2. Current application structure

The seven current page functions are all defined inside `app.py`:

| Current page | Function | Approx. lines | Main problem |
|---|---|---:|---|
| System Overview | `render_system_overview` | 172 | Banner + cards + long prose; weak visual hierarchy |
| Live Risk Assessment | `render_live_risk_assessment` | 367 | Strong functionality, but dense, stacked, and visually inconsistent |
| Model Performance | `render_model_performance` | 234 | Large raw tables and default charts; no visual analytical hierarchy |
| Dataset Explorer | `render_dataset_explorer` | 152 | Default `st.bar_chart`, raw tables, no shared chart theme |
| How the System Works | `render_how_it_works` | 149 | Wall of text and default tables; renamed conceptually to Methodology |
| Research Experiments | `render_research_experiments` | 183 | Only Phase 5 + replay; missing the five-phase research arc |
| System Information | `render_system_information` | 178 | Functional diagnostics, but weak visual status system |

Supporting helpers (`metric_card`, `badge`, `section_intro`, `scope_callout`, `_percentage_bar`) are also defined inside `app.py` and mix HTML, CSS, formatting, and page logic in one namespace.

## 3. Visual design weaknesses

The current app is functionally honest but visually reads as a rushed, generic Streamlit dashboard rather than a premium ML product. Observed in the live 1440×900 baseline screenshot and supporting page screenshots:

- **Light theme mismatch with requested identity.** `.streamlit/config.toml` uses `base = "light"` with pure white background and default blue `#0284c7`. It does not establish the requested dark, calm, precision-oriented visual language.
- **Oversized decorative hero.** Overview begins with a large blue gradient banner (`#0f172a → #0369a1`) that dominates the first screen and consumes vertical space. It looks like a student landing-page banner, not a restrained infrastructure dashboard.
- **No coherent design system.** Colors are hardcoded per component (`#dcfce7`, `#ffedd5`, `#f1f5f9`, `#0f172a`, etc.), with no shared tokens for surface, border, text, spacing, radius, or status colors.
- **Metric cards are inconsistent.** The four top cards wrap differently ("FAILURES AVOIDED VS ALL-EXECUTE" wraps to two lines), helper text wraps unpredictably, and card heights are unequal. The 5-card Model Performance row becomes cramped at 1440×900.
- **Default Streamlit chrome dominates.** The top-right `Deploy` button and toolbar remain visible. The radio circles in the sidebar, default blue tab underline, white dataframes, and default success/info boxes clash with the custom cards.
- **Typography is not deliberate.** Headings are Streamlit defaults, body text uses default sizing, and huge areas of prose compete with metrics. There is no uppercase eyebrow / display / section / data hierarchy.
- **Charts are default.** Dataset Explorer uses unstyled `st.bar_chart`; there is no Plotly dark chart theme, no shared hover/format behavior, and no visual comparison of risk vs coverage on Overview.
- **Density is uneven.** Overview is text-heavy below the hero; Live Risk Assessment stacks many 4–5 column card rows and raw tables; Research Experiments puts a wide 13-column dataframe across the full width.
- **Status semantics are noisy.** Badges appear in many colors at once (green, amber, blue, slate), and warning callouts use bright yellow backgrounds that break the dark product direction.
- **No product shell.** Sidebar has a large emoji shield, plain radio list, a divider, a policy box, and sentence-case explanatory text. It does not look like a polished navigation shell with clear section groups and product status.

## 4. UX and navigation weaknesses

- Navigation is a plain radio list with no grouping, no selected-page styling, and no system-status indicator.
- Page names are inconsistent with the redesigned product language: "System Overview", "Live Risk Assessment", "How the System Works", "System Information" are verbose and read like Streamlit demo pages rather than product destinations.
- Overview mixes the research title, product description, methodological explanation, evaluation table, CTA buttons, and trust cards; a first-time viewer cannot scan the page in 15 seconds.
- Live Risk Assessment is functionally complete but the result experience is not focused: decision banner, five cards, bar, reason, imputation note, comparison table, and full reveal are stacked linearly. The decision should be the visual anchor.
- Ground truth is currently revealed automatically immediately after inference. The requested experience explicitly separates **RUN RISK ASSESSMENT** from **REVEAL RECORDED OUTCOME**, giving the instructor a deliberate reveal step.
- Labels for presets are long button text and wrap into tall uneven buttons.
- No consistent contextual header or action area exists across pages.
- The system currently claims "0 mismatches" in Overview and "119 files" as static trust cards; this is backed by real checks, but should be presented as verified status rather than hardcoded marketing text.

## 5. Code duplication

- **CSS and inline HTML are duplicated throughout `app.py`.** Inline style strings for cards, badges, banners, callouts, and pipeline steps are repeated with slightly different colors and radii.
- **Formatting helpers are scattered.** `_pct`, `_num`, `_fmt_feature`, `_esc` live in `app.py`; page code directly formats numbers inconsistently.
- **Feature list is repeated.** Dataset Explorer hardcodes the 18 feature names instead of using `configs/features.yaml`/Configuration C metadata.
- **Metric extraction is duplicated in page code.** Pages manually transform frozen tables into display dataframes and call `key_findings()` repeatedly.
- **Pipeline description is duplicated.** Overview "Pipeline at a glance" and Methodology "End-to-end decision pipeline" repeat the same five-step story with different wording.
- **File path constants are duplicated.** `ROOT`/`SRC` setup appears in `app.py` and most scripts; path resolution logic exists in `paths.py`, but scripts/tests repeat sys.path boilerplate.
- **Stale doc naming remains.** `docs/05_REPRODUCIBILITY_AND_TESTING.md` and `docs/06_PRESENTATION_GUIDE.md` conflict with the requested final numbering plan.

## 6. Unnecessary abstraction and missing abstraction

There is very little harmful over-abstraction in the current code; the bigger problem is **under-abstraction**:

- `slm_toolgate.data` contains both low-level frozen-data loaders and application-level redaction/preset/summary logic.
- `slm_toolgate.metrics` mixes raw frozen-evidence loaders, figure catalog, and headline aggregation.
- `slm_toolgate.model` is a reasonable service, but its `InferenceOutcome`/integrity dataclass is not in a domain schema module.
- `app.py` directly composes HTML with string interpolation; reusable component functions exist but are not separated from page logic.
- The YAML configs plus `src/gate/gate_config.py` are intentional duplicate policy mirrors; they are not dead duplication because `validate_config_consistency()` guards them. This should be preserved and documented, not "simplified" away.

## 7. Oversized modules

| File | Lines | Assessment |
|---|---:|---|
| `app.py` | 1,798 | Critically oversized; must become a small entry point |
| `tests/test_phase2_lightgbm.py` | 1,056 | Existing frozen research test; preserve as-is |
| `tests/test_phase2_random_forest.py` | 1,026 | Existing frozen research test; preserve as-is |
| `src/slm_toolgate/data.py` | 389 | Split repository access from dataset services |
| `src/gate/gate_config.py` | 359 | Frozen gate configuration; do not modify |
| `src/slm_toolgate/metrics.py` | 265 | Move evidence loading to evaluation service |
| `src/slm_toolgate/model.py` | 248 | Move inference logic to service and dataclasses to domain |
| `scripts/repo_checks.py` | 266 | Acceptable reusable check module; keep |

No existing research test files or frozen gate modules should be moved or rewritten merely for neatness.

## 8. Unnecessary files and generated clutter

Verified generated clutter at audit time:

- Root `__pycache__/`, `.pytest_cache/`
- `src/__pycache__/`, `src/gate/__pycache__/`, `src/slm_toolgate/__pycache__/`
- `scripts/__pycache__/`, `tests/__pycache__/`
- `src/tests/` empty directory (no files; stale from an earlier layout)
- Any `.ipynb_checkpoints` if generated later

**Protected exception:** `data/raw/BFCL_ML_Project_V5_2/bfcl_v3_official_checker/**/__pycache__/*.pyc` are *not* disposable clutter: they appear in `results/dataset_inventory.json` with recorded hashes. They must remain untouched.

No React/Node/Next/Vite remnants or duplicate frontend build folders exist. No `package.json`, `node_modules`, `.next`, `frontend/`, or `web/` directories exist. No local `.env` or `.streamlit/secrets.toml` exists.

`scripts/build_artifact_manifest.py` intentionally excludes one non-deterministic Phase 5A summary from the deterministic manifest because it embeds `disk_free_gb`; deterministic Phase 5A outputs remain covered. This is documented and should remain.

## 9. Empty directories

- `src/tests/` is empty and redundant; remove after confirming no references.
- No other empty project directories were found (excluding Git internal empty object/pack directories).

## 10. Duplicate configuration

- `pyproject.toml` and `requirements.txt` both declare core dependencies with the same versions. This is conventional (build metadata vs. quick install), but versions must stay aligned. Add `plotly==6.5.0` if Plotly charts are adopted, in both files.
- `pytest.ini` no longer exists; pytest config is centralized in `pyproject.toml`. Confirm no second pytest config returns.
- `configs/*.yaml` intentionally mirror frozen `src/gate/gate_config.py` constants. This is a guardrail, not redundant configuration to delete.
- `.streamlit/config.toml` currently sets light theme and `enableCORS=false`, which produces a Streamlit warning when XSRF protection is active. The redesign should replace it with a dark theme and remove the contradictory CORS override.
- `src/slm_toolgate/project.yaml` duplicated paths are valid only through interface comparison; do not merge YAML into gate code.

## 11. Redundant documentation

- `docs/00_DOCUMENTATION_INDEX.md` is useful but lists old page names and old doc filenames; it must be rewritten for the final tree.
- `docs/02_TOOLGUARD_USER_GUIDE.md`, `docs/03_SYSTEM_GUIDE.md`, `docs/06_PRESENTATION_GUIDE.md`, and `docs/07_TROUBLESHOOTING_AND_FAQ.md` use old naming that conflicts with the required final doc set.
- There is overlap between `README.md`, `docs/03_SYSTEM_GUIDE.md`, `docs/05_REPRODUCIBILITY_AND_TESTING.md`, and `REPRODUCIBILITY.md`. Some overlap is appropriate for different audiences, but each document should have one clear purpose and link rather than duplicate paragraphs.
- `reports/FINAL_PROJECT_REPORT.md`, `reports/FINAL_EXECUTION_REPORT.md`, `reports/05_EDA_REPORT.md`, `reports/06_MODEL_PERFORMANCE_AND_VALIDATION.md`, and `reports/FINAL_PRESENTATION_OUTLINE.md` are authoritative research/project records and must be preserved. New redesign reports should reference, not rewrite, their scientific claims.
- Root-level README lacks real application screenshots. It should include genuine screenshots generated during visual QA, with explicit captions and no fabricated mockups.

## 12. Unclear naming

- `app.py` page functions use `render_system_overview`, `render_how_it_works`, `render_system_information` while product destinations should be Overview, Risk Assessment, Model Performance, Dataset Explorer, Methodology, Research Experiments, System Diagnostics.
- `slm_toolgate.model` sounds like a model artifact but is actually the inference service wrapper.
- `slm_toolgate.metrics` includes figure catalog and headline cards, not just metrics.
- `slm_toolgate.integrity` includes manifest verification and snapshot helper, a service responsibility.
- `slm_toolgate.data` conflates repository loaders with application services.
- `src/tests/` name is misleading next to root `tests/` and is empty.
- `docs/06_PRESENTATION_GUIDE.md` collides with the new `06_REPRODUCIBILITY_AND_TESTING.md` numbering plan.

## 13. Import dependencies

- `app.py` imports from all five flat service modules and adds `src/` to `sys.path` at runtime.
- Existing tests and notebooks import legacy flat paths (`slm_toolgate.config`, `.data`, `.metrics`, `.model`, `.integrity`, `.paths`). These imports are part of the working contract and must continue to resolve after the architecture cleanup.
- `scripts/verify_fresh_inference.py` imports `slm_toolgate.model`; `scripts/build_artifact_manifest.py` and `verify_artifacts.py` import `slm_toolgate.integrity` and `.paths`.
- `src/gate/risk_gate.py` imports frozen Phase 3 calibration code and `gate.gate_config`; do not introduce imports from the new UI layer into `src/gate/`.
- There are no circular imports in the current modules, but `app.py` centralization makes dependency direction invisible.

## 14. Security and data exposure risks

- **Ground truth leakage surface is broad.** `get_public_record()` correctly redacts sensitive raw fields, and tests verify this. However, the app obtains `truth = reveal_ground_truth(selected_id)` immediately on inference click, before the user explicitly asks to reveal; this is functionally convenient but unnecessarily eager and weakens the separation between inference and label reveal.
- **Selectbox labels** currently include only ID and category, which is safe. The redesign must keep labels, tooltips, expanders, tables, metadata, and cached state free of `y_loss`, `label_*`, `ground_truth_json`, `ast_error_type`, and raw evaluation result fields before inference/reveal.
- **No secrets** are present; `.env` and `.streamlit/secrets.toml` are absent. Keep the app offline and do not add external calls or credentials.
- **Data governance risk:** benchmark-derived raw and processed records are sensitive/possibly restricted third-party material. `.gitignore` excludes `data/`, `models/`, `results/`; README and DATA_CARD must continue to state this. Do not expose raw dataset tables unnecessarily in new sample inspectors; no bulk download/export button should be added.
- **No arbitrary code execution** path exists in the app; it never executes tool calls from benchmark records.
- **Broad exception handling** in page code uses `st.error` and includes exception text; acceptable for local diagnostics, but should be constrained to clear user-facing errors without hiding integrity failures.

## 15. Performance issues

- `app.py` calls `load_cohort()` and builds category maps inside Live Risk Assessment on every rerun; `load_cohort` is `lru_cache`d, but building the map and feature metadata is repeated per interaction.
- `System Information` runs full integrity checks and manifest verification on every page visit/rerun; both are visible full-file hashing operations (~0.3 s for integrity, manifest additional time).
- `Overview` and `Model Performance` repeatedly reconstruct dataframes and call evidence loaders; mostly cached at module level, but page-level transforms are not cached.
- `app.py` has no explicit Streamlit cache wrappers (`st.cache_data` / `st.cache_resource`), relying only on Python `lru_cache` in services. Model/calibrator are loaded once per process via `lru_cache`, but the requirement to use Streamlit caching deliberately is not met.
- `st.image` loads frozen figures from disk each rerun; should be cached or at least avoided when not visible.
- The full 608-record verification is correctly tied to an explicit button, not every rerun; preserve that behavior.
- Default white dataframes with wide tables create horizontal scrolling on laptop width (e.g., 13-column Research Experiments table at 1440×900).

## 16. Proposed final design

### 16.1 Visual identity

Adopt a dark, restrained ML observability aesthetic:

- Background `#0A0F14`; secondary `#0E151D`; panels `#121C26`; raised `#17232E`; border `rgba(160,190,205,0.14)`; text `#EAF2F5`; secondary text `#99ABB6`; muted `#6F8290`; primary accent `#67E3D0`; secondary `#80A7FF`; success `#65D6A5`; warning `#F0BC72`; failure `#F07D85`.
- System font stack: `Inter, "Segoe UI", system-ui, -apple-system, sans-serif`; monospace `Cascadia Code, Consolas, monospace`. No external font fetch.
- Spacing scale 4/8/12/16/24/32/48 px; consistent 14 px card radius, 1 px subtle border, restrained shadows.
- Page header pattern: uppercase eyebrow, restrained 1.75–2.0 rem title, one-sentence description, status chips/actions aligned right; no oversized gradient banners.
- A single CSS theme module (`ui/theme.py`) and shared Plotly layout template (`analytics/visualizations.py`). Status colors used sparingly.
- Custom navigation shell: branded wordmark/product descriptor, grouped destinations (Workspace / Research / System), minimal icon glyphs, selected-page indicator, live system status, policy card, offline/version footer.

### 16.2 Application shell and pages

- **Overview:** slim premium product header; four required frozen metric cards (Coverage 57.57%, Executed failures 24, Joint risk 3.95%, ROC-AUC 0.8790); dark Plotly risk–coverage comparator and execution distribution; clean pipeline modules; verified preset table.
- **Risk Assessment:** balanced two-column layout; compact verified preset strip; left record inspection with expandable raw JSON; right grouped 18-feature inspector using `configs/features.yaml`; explicit `RUN RISK ASSESSMENT`; focused decision panel (EXECUTE teal vs ABSTAIN amber, probability gauge with λ marker, raw vs calibrated, timing, integrity, policy reason, frozen comparison); explicit post-inference `REVEAL RECORDED OUTCOME`; clearing on record/preset change.
- **Model Performance:** scope banner; metric cards for probability and selective-execution outcomes; Plotly risk–coverage comparator, calibration comparison, category diagnostics; cleaned tables; authoritative frozen figures with captions and evidence scopes; conditional-rate warning never conflated with joint risk.
- **Dataset Explorer:** cohort and split cards; Plotly split distribution and category charts; missingness table; feature selector driven by config metadata; controlled sample inspector with no ground-truth exposure; preserved EDA figures; licensing callout.
- **Methodology:** clear decision formula card; seven-stage teaching cards (purpose/input/processing/output/why); exact feature schema and validation contract; compact math for Platt link and CRC rule; explicit what-CRC-controls / does-not-control panel; evidence-scope table; limitations.
- **Research Experiments:** five-phase summary cards (Phase 1–5) with goal, method, work, outputs, findings, limitations; detailed Phase 5A/5B/5C tabs; replay verification; explicit blocked/deferred markers; no fabricated experiments.
- **System Diagnostics:** live status grid for model/calibrator/policy/config/feature schema/frozen artifacts/manifest; environment and package versions; last recorded validation status; explicit `VERIFY COMPLETE LOCKED TEST` button (real 608-row fresh inference, timing, mismatches, max differences, PASS/FAIL); documentation map.

### 16.3 Chart strategy

- Use Plotly for new interactive analytical charts (risk–coverage comparator, model comparison, calibration comparison, split distribution, category diagnostics, feature histogram) with one shared dark layout template and palette.
- Preserve Matplotlib/static research figures as authoritative frozen artifacts; display them uncropped with captions and scope notes, not recreated with approximate data.
- If data is not available in frozen results, do not chart it.
- Add `plotly==6.5.0` to `requirements.txt` and `pyproject.toml` because charts depend on it; do not upgrade unrelated dependencies.

## 17. Proposed final architecture

```text
SLM-ToolGate/
├── app.py                         # Thin Streamlit entry point + router
├── README.md, DATA_CARD.md, REPRODUCIBILITY.md, LICENSE
├── requirements.txt, pyproject.toml, .gitignore, .gitattributes
├── .streamlit/config.toml         # Dark theme; no secrets; CORS warning removed
├── configs/                       # YAML mirror validated against frozen gate
├── src/
│   ├── gate/                      # Frozen RiskGate; untouched
│   └── slm_toolgate/
│       ├── config/settings.py     # YAML loading + frozen consistency check
│       ├── domain/schemas.py      # InferenceOutcome, IntegrityCheck dataclasses
│       ├── data/data_repository.py# Low-level frozen data access only
│       ├── services/
│       │   ├── inference_service.py    # Real RiskGate inference + 608 verification
│       │   ├── dataset_service.py      # Redaction, presets, summaries
│       │   ├── evaluation_service.py   # Frozen metrics/evidence/tables/figures
│       │   └── integrity_service.py    # Frozen/manifest verification + system status
│       ├── analytics/
│       │   ├── metrics.py              # Formatting + chart-data transforms from frozen data
│       │   └── visualizations.py       # Shared dark Plotly builders
│       ├── ui/
│       │   ├── theme.py, navigation.py, cache.py
│       │   ├── components/             # header, cards, status, pipeline, result panels, charts, feature table
│       │   └── pages/                  # 7 destination modules
│       └── utils/paths.py, logging.py
├── data/, models/, results/       # Preserved locally; READMEs tracked while contents remain ignored
├── reports/                       # Research records + new audit/QA/redesign reports + screenshots
├── docs/                          # Renumbered, cross-linked final guides
├── notebooks/, scripts/, tests/, artifacts/
```

Backwards-compatible import shims are kept for existing tests/scripts/notebooks:

- `slm_toolgate.config` becomes a package whose `__init__.py` re-exports `config.settings`.
- `slm_toolgate.data` becomes a package whose `__init__.py` re-exports repository + dataset-service functions used by existing callers.
- `slm_toolgate.model`, `.metrics`, `.integrity` remain importable shim modules re-exporting the relocated services.
- `slm_toolgate.paths` remains importable as a shim re-exporting `utils.paths`.
- No duplicate logic in compatibility shims; they only re-export.
- Existing frozen `src/gate/` and existing research tests stay in place. New tests remain flat for the same `parents[1]` path assumption and because the current test suite is already discovery-clean; target test subfolders are not worth breaking 15 research modules and their path assumptions.

## 18. Exact cleanup plan

1. **Preserve first:** backup zip outside repo; frozen hashes snapshot from manifest; no edits to `src/gate/`, `data/`, `models/`, `results/`, existing authoritative reports, or existing research tests except necessary import-compatible re-exports.
2. **Audit:** write this report.
3. **Docs restructure:** rename and rewrite docs to final numbering; add `docs/README.md`, update links in README/DATA_CARD/REPRODUCIBILITY/reports; move presentation guide to `docs/08_PRESENTATION_GUIDE.md` to free `06` for reproducibility; preserve 12-section guide.
4. **Package restructure:** create subpackages (`config`, `domain`, `data`, `services`, `analytics`, `ui`, `utils`); move existing logic; leave compatibility shims; update app/services/tests to new canonical imports; run affected tests after each chunk.
5. **Cleanup:** remove generated root/package caches and empty `src/tests/`; never remove protected raw checker `__pycache__` files. Add focused README files for top-level directories (`data`, `models`, `results`, `reports`, `docs`, `notebooks`, `scripts`, `artifacts`, `tests`) and adjust `.gitignore` to allow those READMEs while keeping protected contents ignored.
6. **UI rebuild:** add theme, navigation, cache wrappers, components, and seven page modules; reduce `app.py` to a thin bootstrap/router; replace light theme with requested dark palette; add Plotly charts and explicit reveal step.
7. **Tests:** preserve 186 existing tests (updating only tool-specific expectations for intentional UI label/page-name changes and relocated docs), add tests for new page modules, components, navigation/session state, explicit reveal, chart data, status functions, architecture boundaries, docs links; verify presets and 608-row parity.
8. **Docs:** update all docs for actual tree/page names/new launch and validation commands; write `reports/UI_REDESIGN_AND_QA.md`, update `reports/RESTRUCTURING_CHANGELOG.md`, write `reports/FINAL_REDESIGN_EXECUTION_REPORT.md`; update README with real screenshots.
9. **Validation:** run pytest, repository checker, artifact verifier, 608 fresh inference, Streamlit smoke test, notebook execution, compileall, dependency compatibility.
10. **Visual QA:** render all seven pages and key Risk Assessment states in real Chrome; capture screenshots; inspect each; fix defects; re-capture; document screenshots, findings, fixes, remaining issues.
11. **Final cleanup and manifest:** confirm no stale frontend/CSS/page duplicates; rebuild manifest after final docs/screenshots/tests; verify 253+ entries and 119 frozen hashes unchanged; local commit only.

## 19. Risks of restructuring and mitigations

| Risk | Mitigation |
|---|---|
| Accidentally altering frozen `src/gate/` behavior | Never edit `src/gate/`; verify frozen hashes and 608 parity after every major chunk |
| Breaking existing imports/tests/notebooks | Keep compatibility shims at old module paths; run full 186 suite immediately after service split |
| Moving research tests breaks `Path(__file__).parents[1]` | Keep research tests in root `tests/`; document why target subfolder layout was intentionally not applied |
| Label leakage through new UI/cache | Never cache public records/truth; fetch truth only on explicit `REVEAL RECORDED OUTCOME`; redact tests for dropdowns, tables, markdown, and session state |
| New app duplicates inference logic | All inference remains in `services/inference_service.py` which calls `RiskGate.evaluate()`; assert source boundary in tests |
| Plotly dependency missing in clean env | Add exact installed version `plotly==6.5.0` to requirements and pyproject; test import |
| Streamlit DOM/CSS differences in 1.52.2 | Inspect live rendered screenshots via Chrome; style stable `data-testid` selectors; verify all seven pages in browser |
| Breaking document links during renaming | Update every internal link; run repository docs-link checker and add new docs to link check list |
| Removing a file that is actually protected | Only delete verified generated caches and empty `src/tests`; protect raw checker `__pycache__`; record every deletion in `RESTRUCTURING_CHANGELOG.md` |
| Manifest churn/hash mismatch | Rebuild manifest only after intentional final edits; verify all entries; frozen 119 hashes remain authoritative via `gate.gate_config` |
| Overwriting screenshots/QA claims without inspection | Generate actual screenshots with real browser automation and inspect each one before reporting |

---

**Audit conclusion:** the current ML implementation and data contracts are sound and validated, but the product shell is a monolith with a rushed light-themed dashboard and flat service layout. The redesign should preserve the frozen scientific core and existing test coverage while replacing the presentation layer, clarifying the architecture with compatibility shims, and adding rigorous visual and functional QA.
