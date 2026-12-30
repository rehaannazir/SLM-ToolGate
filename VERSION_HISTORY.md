# Version History

SLM-ToolGate is published with two annotated release tags on distinct,
validated commits:

| Release | Tag | Tag target | Role | Detailed overview |
|---|---|---|---|---|
| **V1.0.0** | `v1.0.0` | `bc5c9c16f7808bcfe73b635e3f5c89f0fcbce585` (`bc5c9c1`) | Research foundation: frozen Phase 1–5 research plus the first ToolGuard application, service layer, documentation, notebooks, tests, manifest, and validation reports | [`docs/version-1/V1_OVERVIEW.md`](docs/version-1/V1_OVERVIEW.md) |
| **V2.0.0** | `v2.0.0` | `bf304f3459b956eddd368ab7584287604f7a1e0a` (`bf304f3`) | Engineering and ToolGuard refinement: modular architecture, redesigned dark UI, label-safe interaction flow, real diagnostics, browser QA, screenshots, and expanded tests over the same frozen research | [`docs/version-2/V2_OVERVIEW.md`](docs/version-2/V2_OVERVIEW.md) |

See [`CHANGELOG.md`](CHANGELOG.md) for release-by-release changes, and the
prepared GitHub release descriptions in
[`docs/releases/V1_RELEASE_NOTES.md`](docs/releases/V1_RELEASE_NOTES.md) and
[`docs/releases/V2_RELEASE_NOTES.md`](docs/releases/V2_RELEASE_NOTES.md).

## Commit lineage and remote integration

Local source lineage:

```text
5022cb7  Baseline: frozen Phase 5 research repository and local configuration
   └── bc5c9c1  Add ToolGuard Streamlit app, service layer, docs, tests, manifest, and validation reports  [v1.0.0]
          └── bf304f3  Redesign ToolGuard UI and modularize application layer  [v2.0.0]
```

The existing GitHub `main` branch had an **unrelated** two-commit history:

```text
a787ac8  Initial commit
   └── d83ad2d  adding research paper of CRC by Angelogous, 2024  [origin/main]
```

Publication integration was performed on the separate branch
`release/v2.0.0-publication` with a merge commit (`36798ed`) that preserves both
local commits and both remote commits. Conflicting root files (`.gitignore`,
`README.md`, `requirements.txt`) were resolved in favor of the validated V2
source. The two early TODO notebooks from remote `main` were preserved under
[`archive/remote-main-20261112/notebooks/`](archive/remote-main-20261112/notebooks/),
while the remote `papers/` directory and tracked placeholder files were kept.
No history was rewritten and no force-push is used.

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
in commits after the V2 candidate and do not change the frozen research state.
The publication branch also updates package/project metadata to `2.0.0` for the
current `main` line and fixes a packaging omission found during the final Git
audit: the V2 candidate's unanchored `data/` ignore rule had also hidden
`src/slm_toolgate/data/`. The publication branch anchors the ignore rules to
`/data/`, `/models/`, `/results/` and adds
`src/slm_toolgate/data/__init__.py` and
`src/slm_toolgate/data/data_repository.py`. No frozen research artifact is
added or changed. The V2 tag itself remains the validated engineering candidate
described in [`reports/GITHUB_RELEASE_AUDIT.md`](reports/GITHUB_RELEASE_AUDIT.md);
use this branch or `main` for the complete runnable source line.

## Related documents

- [`README.md`](README.md) — project entry point.
- [`CHANGELOG.md`](CHANGELOG.md) — release notes by version.
- [`docs/ARTIFACTS_AND_DATA_SETUP.md`](docs/ARTIFACTS_AND_DATA_SETUP.md) — excluded artifacts and setup.
- [`docs/00_DOCUMENTATION_INDEX.md`](docs/00_DOCUMENTATION_INDEX.md) — full documentation map.
- [`reports/GITHUB_RELEASE_AUDIT.md`](reports/GITHUB_RELEASE_AUDIT.md) — local/remote Git and content audit.
- [`reports/GITHUB_PUBLICATION_REPORT.md`](reports/GITHUB_PUBLICATION_REPORT.md) — publication checklist and status.
