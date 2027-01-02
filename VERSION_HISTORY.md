# Version History

SLM-ToolGate currently has two published annotated release tags on distinct,
validated commits (`v1.0.0`, `v2.0.0`). The V4 release proposal assigns the
missing historical `v3.0.0` tag to the recorded V3 finalization commit and a
new `v4.0.0-rc.1` tag to the V4 release-candidate commit; neither new tag exists
until the owner approves publication with `APPROVE GIT RELEASE`.

| Release | Tag | Tag target | Role | Detailed overview |
|---|---|---|---|---|
| **V1.0.0** | `v1.0.0` (existing) | `bc5c9c16f7808bcfe73b635e3f5c89f0fcbce585` (`bc5c9c1`) | Research foundation: frozen Phase 1–5 research plus the first ToolGuard application, service layer, documentation, notebooks, tests, manifest, and validation reports | [`docs/version-1/V1_OVERVIEW.md`](docs/version-1/V1_OVERVIEW.md) |
| **V2.0.0** | `v2.0.0` (existing) | `bf304f3459b956eddd368ab7584287604f7a1e0a` (`bf304f3`) | Engineering and ToolGuard refinement: modular architecture, redesigned dark UI, label-safe interaction flow, real diagnostics, browser QA, screenshots, and expanded tests over the same frozen research | [`docs/version-2/V2_OVERVIEW.md`](docs/version-2/V2_OVERVIEW.md) |
| **V3.0.0** | `v3.0.0` (planned historical annotated tag; not yet created) | `48d17d47fcef351d758a9a781644022bc8672427` (`48d17d4`, V3 finalization commit) | Operational ML system on unchanged frozen research: Stage 3 repeated-split audit, exact 18-feature extraction (all 18 `COMPLETE` after recovering original V5.2 notebook formulas), single-model Qwen local-only adapter, adjudication infrastructure/UI, process-isolated allowlisted execution, immutable registry, monitoring, drift detection, security profiles, production inference service, Docker assets, expanded tests; final sprint added `DEFERRED` Llama scope, process-isolated handler execution with bounded output, fail-closed all-`COMPLETE` gate preservation, full-row feature verification, and all final verification reports | [`RESEARCH_COMPLETION_STATUS.md`](RESEARCH_COMPLETION_STATUS.md) · [`reports/FINAL_COMPLETION_AUDIT.md`](reports/FINAL_COMPLETION_AUDIT.md) · [`reports/FINAL_V3_EXECUTION_REPORT.md`](reports/FINAL_V3_EXECUTION_REPORT.md) |
| **V4.0.0-rc.1** (release candidate) | `v4.0.0-rc.1` (planned annotated tag; not yet created; requires owner approval) | Planned V4 release-candidate commit after the documentation/QA audit | Eighth Streamlit destination **Live Playground** (explicit opt-in pinned Qwen FP16 CUDA route, fail-closed), Colab launcher/diagnostics, notebooks 03/04, live-demo CLI/bundles, five new engineering/release docs, encoding/consistency repairs, offline-by-default notebook runner, refreshed inventory/manifest | [`docs/RELEASE_AND_VERSIONING.md`](docs/RELEASE_AND_VERSIONING.md) · [`docs/LIVE_PLAYGROUND_GUIDE.md`](docs/LIVE_PLAYGROUND_GUIDE.md) |

See [`CHANGELOG.md`](CHANGELOG.md) for release-by-release changes, the
prepared GitHub release descriptions in
[`docs/releases/V1_RELEASE_NOTES.md`](docs/releases/V1_RELEASE_NOTES.md) and
[`docs/releases/V2_RELEASE_NOTES.md`](docs/releases/V2_RELEASE_NOTES.md), and
[`docs/RELEASE_AND_VERSIONING.md`](docs/RELEASE_AND_VERSIONING.md) for the V4
candidate rationale and release gates.

## Commit lineage and default-branch replacement

Local source lineage:

```text
5022cb7  Baseline: frozen Phase 5 research repository and local configuration
   └── bc5c9c1  Add ToolGuard Streamlit app, service layer, docs, tests, manifest, and validation reports  [v1.0.0]
          └── bf304f3  Redesign ToolGuard UI and modularize application layer  [v2.0.0]
                 └── publication commit  Add V1/V2 docs, release audit, packaging fix, and final manifest
                        └── 4a75967  chore: publish complete SLM-ToolGate V2 project architecture
                               └── fad7af7  docs: record verified direct main replacement and remote state
                                      └── 86b4e96  release: implement SLM-ToolGate V3 operational ML system
                                             └── 575d001  fix: finalize V3 audit with fail-closed feature gating and verification reports
                                                    └── 48d17d4  release: finalize single-model Qwen SLM-ToolGate V3  [v3.0.0 planned historical tag]
                                                           └── release-candidate commit  Live Playground + docs audit + QA  [v4.0.0-rc.1 planned tag]
```

The previous GitHub `main` branch had an **unrelated** two-commit history:

```text
a787ac8  Initial commit
   └── d83ad2d  adding research paper of CRC by Angelogous, 2024  [previous origin/main]
```

That previous default-branch history is preserved only in the local safety
reference `refs/backup/remote-main-before-replace` (`d83ad2d`) and is not
merged into the current project. The old remote-only files (`papers/`, old
starter notebooks, and placeholder `.gitkeep` files) are **not** part of the
current architecture. The default branch `main` was replaced with the current
local project using an explicitly verified `--force-with-lease` push after
fetching and recording the old remote commit. No old remote folders are kept in
the final tree, and the repository itself is not deleted.

## What changed between releases

- **V1.0.0** established the reproducible research base and the first
  single-file ToolGuard app backed by the frozen `RiskGate` implementation.
- **V2.0.0** kept all research facts, hashes, policy constants, datasets,
  models, labels, and evidence unchanged while restructuring the application
  into a thin router plus `config/`, `data/`, `domain/`, `services/`,
  `analytics/`, `ui/`, and `utils/` packages. It added the final seven
  destinations, dark design system, explicit label-reveal flow, real System
  Diagnostics checks, browser QA, real screenshots, and 200 passing tests.
- **V2.0.0 does not add live Qwen generation or external tool execution.**
  ToolGuard still performs fresh inference only on recorded locked-test feature
  vectors through the frozen model, calibrator, and CRC threshold.
- **V3.0.0** keeps all frozen research, model, calibrator, threshold, split,
  label, and historical report artifacts unchanged while adding an isolated
  operational layer. Stage 3 repeated-split analysis is complete under
  `results/v3/stage3_repeated_splits/`; Stage 4 live Qwen schema-drift inference
  remains `BLOCKED` (no local Qwen weight files, CPU-only host, 0 predictions);
  Stage 5 Llama cross-model is `DEFERRED — Single-model research scope selected
  for this release.` (0 predictions, no Llama code); real human adjudication
  labels remain `BLOCKED`; controlled execution is disabled by default; Docker
  image build is unverified because the local Docker daemon is unavailable. V3
  is local-commit-only; no GitHub operations were performed and existing
  `v1.0.0`/`v2.0.0` tags were not moved.
- **V3 final audit** fixed recursive `ExecutionPolicy.max_string_length`
  enforcement, required real local weight files for adapter availability,
  measured feature statuses over the frozen raw master, and added the gap audit
  plus verification reports.
- **V3 single-model Qwen finalization** recovered the original V5.2
  feature-generation notebook and implemented exact formulas for
  `arg_grounding_frac` and `query_tool_cosine`, bringing all 18 feature
  statuses to `COMPLETE`; preserved the fail-closed all-`COMPLETE` gate; moved
  allowlisted handler execution to fresh killable worker subprocesses with
  bounded output and audit `isolation: process`; changed Stage 5 Llama to
  `DEFERRED`; and added `reports/FINAL_COMPLETION_AUDIT.md` plus the twelve
  mandated `reports/v3/*` verification reports. Live Qwen inference remains
  `BLOCKED` with 0 predictions; Docker build remains unverified; human
  adjudication remains `BLOCKED`.
- **V4.0.0-rc.1** adds the explicit opt-in Live Playground destination and GPU
  notebooks 03/04 without changing the seven offline destinations or any frozen
  research artifact. It adds pinned Qwen FP16 CUDA loading (no CPU fallback),
  strict V5.2 parsing, fail-closed 18-feature extraction, frozen RiskGate,
  allowlisted process-isolated execution only on `EXECUTE`, monitoring/audit
  JSONL, live-demo bundle/launcher/diagnostics tooling, the five required
  engineering/release documents, encoding/consistency repairs, offline-default
  notebook execution, and refreshed inventory/manifest metadata. The candidate
  remains `rc.1` because browser Colab/live GPU Playground execution was not
  independently verified here (archived T4 evidence is notebook Route B only)
  and third-party licensing/provenance plus external EDA PDF terms remain
  unresolved. New tags are not created before owner approval.

## Frozen invariants across all releases

- Primary policy: `LightGBM Configuration C` → `Platt` → `group_crc_alpha_0.05`.
- `alpha = 0.05`; `lambda = 0.17501723653727247`; loss unit
  `near_duplicate_groups`; execute iff calibrated `p_fail <= lambda`.
- Frozen Phase 1–4 snapshot: **119 files** verified unchanged.
- No model retraining, calibrator refitting, threshold change, split change,
  label change, or rewrite of research evidence.
- `data/`, `models/`, and `results/` remain excluded from Git pending verified
  upstream BFCL/Gorilla redistribution permission.

## Publication metadata and tag policy

Existing annotated tags `v1.0.0` and `v2.0.0` target the validated commits listed
above and are never moved, deleted, or rewritten. The V4 release proposal will,
only after owner approval (`APPROVE GIT RELEASE`), create the missing historical
annotated tag `v3.0.0` at `48d17d47fcef351d758a9a781644022bc8672427` and the
annotated tag `v4.0.0-rc.1` at the new V4 release-candidate commit, then push the
approved default branch and tags without force-pushing. Package metadata mapping
for the candidate is Python/PEP 440 `4.0.0rc1` in `pyproject.toml`, display
version `4.0.0-rc.1` in `configs/project.yaml`, and tag `v4.0.0-rc.1`.

Historical publication metadata: the V2 publication commit added the
V1/V2 documentation, release audit, and packaging fix after the V2 candidate and
did not change the frozen research state. It anchored the ignore rules to
`/data/`, `/models/`, `/results/` and added
`src/slm_toolgate/data/__init__.py` and
`src/slm_toolgate/data/data_repository.py`. The V2 tag itself remains the
validated engineering candidate described in
[`reports/GITHUB_RELEASE_AUDIT.md`](reports/GITHUB_RELEASE_AUDIT.md); use
`main` for the complete runnable source line. No frozen research artifact was
ever added or changed.

The complete release-candidate rationale, gates, exclusions, and publication
procedure are in [`docs/RELEASE_AND_VERSIONING.md`](docs/RELEASE_AND_VERSIONING.md).
Do not stage, commit, tag, push, or create a GitHub release before owner
approval.

## Related documents

- [`README.md`](README.md) — project entry point.
- [`CHANGELOG.md`](CHANGELOG.md) — release notes by version.
- [`docs/ARTIFACTS_AND_DATA_SETUP.md`](docs/ARTIFACTS_AND_DATA_SETUP.md) — excluded artifacts and setup.
- [`docs/00_DOCUMENTATION_INDEX.md`](docs/00_DOCUMENTATION_INDEX.md) — full documentation map.
- [`docs/RELEASE_AND_VERSIONING.md`](docs/RELEASE_AND_VERSIONING.md) — V4 release-candidate gates, tag policy, and publication procedure.
- [`reports/GITHUB_RELEASE_AUDIT.md`](reports/GITHUB_RELEASE_AUDIT.md) — local/remote Git and content audit.
- [`reports/GITHUB_PUBLICATION_REPORT.md`](reports/GITHUB_PUBLICATION_REPORT.md) — publication checklist and status.
