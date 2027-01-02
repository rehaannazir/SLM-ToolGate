# Release and Versioning

**Project:** SLM-ToolGate / ToolGuard
**Scope:** version lineage, tag policy, release gates, publication boundary, and
approval workflow.
**Last updated:** 2027-01-02

Related documents: [VERSION_HISTORY.md](../VERSION_HISTORY.md) ·
[CHANGELOG.md](../CHANGELOG.md) ·
[Documentation Index](00_DOCUMENTATION_INDEX.md) ·
[Known Limitations](KNOWN_LIMITATIONS.md)

## 1. Current version lineage

| Release | Tag | Target commit | Status at preparation (2027-01-02) | Focus |
|---|---|---|---|---|
| V1.0.0 | `v1.0.0` | `bc5c9c16f7808bcfe73b635e3f5c89f0fcbce585` (`bc5c9c1`) | Existing annotated tag | Frozen Phase 1–5 research + first ToolGuard app/service layer |
| V2.0.0 | `v2.0.0` | `bf304f3459b956eddd368ab7584287604f7a1e0a` (`bf304f3`) | Existing annotated tag | Modular architecture, redesigned dark UI, browser QA/screenshots, expanded tests |
| V3.0.0 | `v3.0.0` | `48d17d47fcef351d758a9a781644022bc8672427` (`48d17d4`, V3 finalization commit) | **Planned historical tag; not created yet** | Operational ML layer: Stage 3 repeated splits, exact 18-feature extractor, local-only Qwen adapter, adjudication infrastructure, process-isolated allowlisted execution, registry, monitoring, drift, security profiles, production service, Docker assets |
| V4.0.0 release candidate | `v4.0.0-rc.1` | Planned release commit (after this audit's docs/QA changes) | **Planned tag; not created yet; requires owner approval** | Live Playground Streamlit route, Colab launcher/diagnostics, live demo CLI/notebooks, five required engineering/release docs, documentation repairs and consistency updates |

Existing tags are never moved, deleted, or rewritten. The missing historical
`v3.0.0` tag can safely be created at `48d17d4` because that commit is the
recorded V3 finalization commit and predates the V4 Live Playground work.

## 2. Why `v4.0.0-rc.1` is proposed rather than `v4.0.0`

The V4 implementation is locally complete and tested (294 tests, 8/8 repository
checks, 11/11 integrated validation checks, frozen hashes verified), but two
material boundaries remain open:

1. **Live Playground browser/GPU verification.** Local checks validate server
   health, HTML shell, static assets, launcher proxy flags, loopback WebSocket
   handshake, deterministic test-adapter paths, and all pipeline modules.
   Browser Colab port-proxy iframe rendering and live GPU Playground inference
   were not independently verified in this workspace. The archived T4 evidence
   is for the notebook/kernel Route B path only (user-reported Playground GPU
   success is not archived as independently verified evidence).
2. **Third-party licensing/provenance.** Upstream BFCL/Gorilla redistribution
   permission and the terms of the externally supplied
   `docs/references/EDA_Original_Report.pdf` remain unresolved; `data/`,
   `models/`, and `results/` are intentionally excluded from Git.

A release-candidate designation is honest about that boundary. After the
Playground GPU/browser route is executed and archived, and licensing terms are
resolved or confirmed by the owner, a final `v4.0.0` tag can be made from an
unchanged or minimally updated commit; do not move a tag.

Package metadata convention for the candidate:

- Python package version (`pyproject.toml`, PEP 440 canonical): `4.0.0rc1`
- Human/config display version (`configs/project.yaml`, tag): `4.0.0-rc.1` /
  `v4.0.0-rc.1`
- Docker local tag if built: `slm-toolgate:4.0.0rc1-local`

## 3. What changes in V4

- Added **Live Playground** (eighth Streamlit destination) using existing
  production services, pinned Qwen FP16 CUDA (no CPU fallback), strict parser,
  fail-closed 18-feature extraction, frozen RiskGate, controlled process-isolated
  execution only on `EXECUTE`, monitoring/audit JSONL, six result tabs, session
  history, and separately labelled Scenario B/C.
- Added `services/live_playground.py`, `services/stage_events.py`,
  `ui/pages/live_playground.py`, `adapters/parsing.py`,
  `services/live_demo.py`, `scripts/build_live_demo_bundle.py`,
  `scripts/run_live_demo.py`, `scripts/launch_live_playground_colab.py`,
  `scripts/diagnose_live_playground.py`.
- Added notebooks 03 (GPU runtime preflight) and 04 (live GPU demo, Route A/B
  mutually exclusive, bundle staleness auto-re-extraction).
- Added live/Playground tests (`tests/test_live_playground.py` 25 tests,
  `tests/test_live_qwen_integration.py` 13 tests).
- Added five required project docs: Developer Onboarding Guide, Project
  Architecture, File Reference, Installation and Reproducibility, and this
  Release and Versioning guide; updated documentation index, README, CHANGELOG,
  VERSION_HISTORY, RESEARCH_COMPLETION_STATUS, REPRODUCIBILITY, and related
  guides.
- Fixed documentation encoding artifacts and stale statements; aligned notebook
  runner with GPU-vs-offline notebook boundaries; regenerated only the
  non-frozen deterministic manifest; kept all frozen artifacts untouched.

## 4. What V4 does not change

- Frozen LightGBM Configuration C, Platt calibrator, CRC policy/table, alpha,
  lambda, 18 feature definitions, labels, splits, Phase 1–4 outputs, 608-row
  locked-test predictions, and original metrics/reports.
- Frozen snapshot remains 119 files with verified hashes:
  - model `53f178c177df94aae1e47a4bbe087394f058639d492f25e5787d8506930d88b5`
  - calibrator `922024cc6138979e9d6c06cc24cdabd288d383ccb0e0860e0d1b11749bd70829`
  - CRC `5768a655df58c834975ff2c0891e0a4d7616d7bfa41777c7e35ff6197e7e2426`
- Historical V1/V2/V3 release artifacts, `results/live_demo/` evidence, and
  archived `live_demo_bundle.zip` are not overwritten or deleted.
- No retraining, refitting, relabeling, splitting, or remote/GitHub operation
  occurs during preparation.

## 5. Release artifacts and exclusions

### Included in the source release commit

All tracked source, configs, tests, scripts, docs, reports, reference PDF/text,
screenshots, adjudication template/register/rubric, `artifacts/manifest.json`,
and `artifacts/model_registry/registry.json`, plus the new docs and updated
metadata. New ignored local evidence bundles (if built under `results/`) remain
local and are not committed.

### Explicitly excluded from the release

- `data/`, `models/`, `results/` (ignored; licensing/provenance boundary).
- All `*.zip` bundles, including `results/live_demo/live_demo_bundle.zip`,
  `presentation_bundle.zip`, and any new release bundle.
- `notebooks/SLM-ToolGate.code-workspace` (local IDE workspace file; not part
  of the product).
- Local caches, `.venv/`, `.env`, `.streamlit/secrets.toml`, logs, temp files.
- The host-specific `results/phase5/schema_drift/schema_drift_summary.json` is
  excluded from manifest/inventory (its `disk_free_gb` changes with host).

## 6. Release gates (must pass before approval execution)

1. Full pytest: 294 passing, 0 failed.
2. `scripts/check_repository.py`: 8/8 checks including 119 frozen files and
   manifest verification.
3. `scripts/validate_project.py`: 11/11 checks; Docker remains honestly
   `SYNTAX_VALIDATED_BUILD_UNVERIFIED` if no daemon.
4. `scripts/verify_artifacts.py`: all manifest entries match (408 on the tagged
   release commit; 409 on the current branch including the post-publication
   handover report).
5. `scripts/verify_fresh_inference.py`: 608/608 records, 0 mismatches.
6. Focused live/Playground tests pass (38 tests across
   `tests/test_live_playground.py` and `tests/test_live_qwen_integration.py`).
7. Notebook JSON/AST/syntax checks; offline notebook execution passes;
   notebooks 03/04 not executed on CPU host.
8. Bundle/manifest/frozen hash verification and manifest regeneration after
   intentional edits.
9. Imports/compile, Streamlit startup/render smoke, secret scan, `git
   diff --check` and hygiene checks clean (no whitespace errors; CRLF warnings
   acceptable if line endings unchanged).
10. Documentation links and index updated; new docs present; honest claim
    boundaries preserved.
11. Owner approval phrase **`APPROVE GIT RELEASE`** received before any staging,
    commit, tag, push, release, or visibility change.

## 7. Publication procedure (only after owner approval)

1. Stage the explicit approved file list; commit as a release-candidate commit.
2. Create annotated `v3.0.0` at `48d17d4` (historical commit; no moving tags).
3. Create annotated `v4.0.0-rc.1` at the new release commit.
4. Push the approved branch (default branch `main`, no force-push) and push
   the two new tags to `origin`.
5. Create GitHub release for `v4.0.0-rc.1` if CLI/authentication supports it,
   with honest release notes and no restricted artifacts attached. Optionally
   document the historical `v3.0.0` tag in the release notes.
6. Post-publication verification: compare local/remote refs and tags; verify
   repository checks/secret scan and release page metadata; do not upload
   excluded artifacts.
7. Write `reports/FINAL_PROJECT_HANDOVER.md` with actual commit/tag/remote/
   release state and verification output.

Do not perform steps 1–7 before approval. Never force-push, rewrite public
history, move/delete tags, or delete branches without separate authorization.

## 8. Changelog and version-bump policy

- `CHANGELOG.md` adds a new dated section for each release candidate/final
  release; historical sections are preserved.
- `VERSION_HISTORY.md` records tag targets and candidate/final status; once a
  tag is created and pushed, its target is immutable.
- `pyproject.toml` and `configs/project.yaml` versions must stay aligned
  (canonical Python vs display form documented above). `scripts/validate_project.py`
  and packaging tests check this.
- Documentation-only commits after a release tag belong on a new branch/commit;
  they never require moving an existing tag. If such commits are part of a
  release, tag the commit that contains them.
- Historical reports are not rewritten to claim later statuses; current status
  belongs in README/CHANGELOG/VERSION_HISTORY/RESEARCH_COMPLETION_STATUS and
  this guide.

## 9. Licensing boundary for releases

- Original project code, documentation, and original figures: MIT (`LICENSE`).
- Third-party benchmark-derived data, model artifacts, derived result files:
  not relicensed, not cleared for public redistribution, excluded from Git.
- `docs/references/EDA_Original_Report.pdf`: supplied externally; owner must
  confirm terms before changing repository visibility.
- Do not invent a license, attach restricted artifacts to GitHub releases, or
  state that the repository includes cleared benchmark data.
