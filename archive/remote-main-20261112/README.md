# Preserved remote `main` starter files (2026-11-12)

When the SLM-ToolGate publication branch was integrated with the existing GitHub
`main` branch, the histories were unrelated. The remote branch contained two
early commits (`a787ac8` and `d83ad2d`) with starter notebooks and a paper
reading log.

To preserve that work without confusing the maintained ToolGuard notebooks,
the two initial TODO notebooks were moved here during the merge:

- `notebooks/01_bfcl_data_preparation.ipynb`
- `notebooks/02_qwen_inference.ipynb`

They are retained as historical project records and are **not** part of the
validated ToolGuard workflow. The `papers/` directory and tracked placeholder
files from remote `main` remain in their original locations. Git history for
both remote commits is preserved through the merge commit.

The current project entry point is [`../../README.md`](../../README.md).
