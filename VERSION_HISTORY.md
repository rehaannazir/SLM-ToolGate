# Version History

SLM-ToolGate is published with two annotated release tags on distinct,
validated commits:

| Release | Tag | Tag target | Role | Detailed overview |
|---|---|---|---|---|
| **V1.0.0** | `v1.0.0` | `bc5c9c16f7808bcfe73b635e3f5c89f0fcbce585` (`bc5c9c1`) | Research foundation: frozen Phase 1–5 research plus the first ToolGuard application, service layer, documentation, notebooks, tests, manifest, and validation reports | [`docs/version-1/V1_OVERVIEW.md`](docs/version-1/V1_OVERVIEW.md) |
| **V2.0.0** | `v2.0.0` | `bf304f3459b956eddd368ab7584287604f7a1e0a` (`bf304f3`) | Engineering and ToolGuard refinement: modular architecture, redesigned dark UI, label-safe interaction flow, real diagnostics, browser QA, screenshots, and expanded tests over the same frozen research | [`docs/version-2/V2_OVERVIEW.md`](docs/version-2/V2_OVERVIEW.md) |
| **V3.0.0** | local commits (no new remote tag) | `86b4e96` plus final audit and single-model Qwen finalization commits on `main` | Operational ML system on unchanged frozen research: Stage 3 repeated-split audit, exact 18-feature extraction (all 18 `COMPLETE` after recovering original V5.2 notebook formulas), single-model Qwen local-only adapter, adjudication infrastructure/UI, process-isolated allowlisted execution, immutable registry, monitoring, drift detection, security profiles, production inference service, Docker assets, expanded tests; final sprint added `DEFERRED` Llama scope, process-isolated handler execution with bounded output, fail-closed all-`COMPLETE` gate preservation, full-row feature verification, and all final verification reports | [`RESEARCH_COMPLETION_STATUS.md`](RESEARCH_COMPLETION_STATUS.md) · [`reports/FINAL_COMPLETION_AUDIT.md`](reports/FINAL_COMPLETION_AUDIT.md) · [`reports/FINAL_V3_EXECUTION_REPORT.md`](reports/FINAL_V3_EXECUTION_REPORT.md) |

See [`CHANGELOG.md`](CHANGELOG.md) for release-by-release changes, and the
prepared GitHub release descriptions in
[`docs/releases/V1_RELEASE_NOTES.md`](docs/releases/V1_RELEASE_NOTES.md) and
[`docs/releases/V2_RELEASE_NOTES.md`](docs/releases/V2_RELEASE_NOTES.md).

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
                                             └── final audit commit  Fix V3 gaps, add verification reports and manifest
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

## Frozen invariants across both releases

- Primary policy: `LightGBM Configuration C` → `Platt` → `group_crc_alpha_0.05`.
- `alpha = 0.05`; `lambda = 0.17501723653727247`; loss unit
  `near_duplicate_groups`; execute iff calibrated `p_fail <= lambda`.
- Frozen Phase 1–4 snapshot: **119 files** verified unchanged.
- No model retraining, calibrator refitting, threshold change, split change,
  label change, or rewrite of research evidence.
- `data/`, `models/`, and `results/` remain excluded from Git pending verified
  upstream BFCL/Gorilla redistribution permission.

## Publication metadata and tag policy

The annotated tags target the validated candidate commits listed above; neither
tag is moved after creation. Documentation-only publication files, including
this history, release notes, audit reports, and the upgraded README, are added
in the publication commit after the V2 candidate and do not change the frozen
research state. The publication commit also updates package/project metadata to
`2.0.0` for the current `main` line and fixes a packaging omission found during
the final Git audit: the V2 candidate's unanchored `data/` ignore rule had also
hidden `src/slm_toolgate/data/`. The publication commit anchors the ignore rules
to `/data/`, `/models/`, `/results/` and adds
`src/slm_toolgate/data/__init__.py` and
`src/slm_toolgate/data/data_repository.py`. No frozen research artifact is
added or changed. The V2 tag itself remains the validated engineering candidate
described in [`reports/GITHUB_RELEASE_AUDIT.md`](reports/GITHUB_RELEASE_AUDIT.md);
use `main` for the complete runnable source line.

## Related documents

- [`README.md`](README.md) — project entry point.
- [`CHANGELOG.md`](CHANGELOG.md) — release notes by version.
- [`docs/ARTIFACTS_AND_DATA_SETUP.md`](docs/ARTIFACTS_AND_DATA_SETUP.md) — excluded artifacts and setup.
- [`docs/00_DOCUMENTATION_INDEX.md`](docs/00_DOCUMENTATION_INDEX.md) — full documentation map.
- [`reports/GITHUB_RELEASE_AUDIT.md`](reports/GITHUB_RELEASE_AUDIT.md) — local/remote Git and content audit.
- [`reports/GITHUB_PUBLICATION_REPORT.md`](reports/GITHUB_PUBLICATION_REPORT.md) — publication checklist and status.
