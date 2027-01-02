# Pandas Numpy Ml Pipelines

[![Skills Registry](https://img.shields.io/badge/Skills_Registry-DetectiveMound86%2Fpandas-numpy-ml-pipelines-0A66C2?logo=github)](https://skills.sh/DetectiveMound86/pandas-numpy-ml-pipelines)
[![Agent Skills Spec](https://img.shields.io/badge/Agent_Skills-v1.12-blue)](https://skills.sh/DetectiveMound86/pandas-numpy-ml-pipelines)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](./LICENSE)
[![Agents](https://img.shields.io/badge/Agents-Claude_Code_%7C_Cursor_%7C_Codex_%7C_Windsurf-6E56CF)](https://skills.sh/DetectiveMound86/pandas-numpy-ml-pipelines)

Production-ready AI coding agent skills for **Pandas Numpy Ml Pipelines** (`pandas`, `numpy`, `deep-learning`, `python`, `vector-database`, `image`), featuring deterministic workspace baseline diagnostics, architecture boundary rules, and pre-release verification checklists.

## Quick Install

Install any individual skill with the [`skills`](https://www.npmjs.com/package/skills) CLI:

```bash
npx skills add DetectiveMound86/pandas-numpy-ml-pipelines@pandas
```

Or install the complete repository pack:

```bash
npx skills add DetectiveMound86/pandas-numpy-ml-pipelines
npx skills add DetectiveMound86/pandas-numpy-ml-pipelines --skill pandas --skill numpy
```

## Included Skills (6)

| # | Skill | Domain | Diagnostic Script | Install Command | Summary |
| ---: | :--- | :--- | :--- | :--- | :--- |
| 1 | **[`pandas`](./skills/pandas/SKILL.md)** | Vector & ML Data | [`check-pandas.mjs`](./skills/pandas/scripts/check-pandas.mjs) | `npx skills add DetectiveMound86/pandas-numpy-ml-pipelines@pandas` | Production Pandas 2.x data engineering patterns covering Copy-on-Write hygiene, explicit PyArrow/nullable dtypes, p... |
| 2 | **[`numpy`](./skills/numpy/SKILL.md)** | Vector & ML Data | [`check-numpy.mjs`](./skills/numpy/scripts/check-numpy.mjs) | `npx skills add DetectiveMound86/pandas-numpy-ml-pipelines@numpy` | Production NumPy 2.x numerical computing patterns enforcing C-contiguous memory layouts, shape-safe broadcasting, N... |
| 3 | **[`deep-learning`](./skills/deep-learning/SKILL.md)** | Vector And ML Data | [`check-deep-learning.mjs`](./skills/deep-learning/scripts/check-deep-learning.mjs) | `npx skills add DetectiveMound86/pandas-numpy-ml-pipelines@deep-learning` | Production PyTorch deep learning engineering covering `bfloat16`/`fp16` mixed precision, `AdamW` no-decay parameter... |
| 4 | **[`python`](./skills/python/SKILL.md)** | Python Backend Engineering | [`check-python.mjs`](./skills/python/scripts/check-python.mjs) | `npx skills add DetectiveMound86/pandas-numpy-ml-pipelines@python` | Production Python 3.12+ backend architecture covering structured `asyncio.TaskGroup` concurrency, `asyncio.timeout`... |
| 5 | **[`vector-database`](./skills/vector-database/SKILL.md)** | Vector And ML Data | [`check-vector-database.mjs`](./skills/vector-database/scripts/check-vector-database.mjs) | `npx skills add DetectiveMound86/pandas-numpy-ml-pipelines@vector-database` | Production vector database engineering covering strict dimension/L2-norm validation, mandatory tenant/ACL pre-filte... |
| 6 | **[`image`](./skills/image/SKILL.md)** | AI Image Generation | [`check-image.mjs`](./skills/image/scripts/check-image.mjs) | `npx skills add DetectiveMound86/pandas-numpy-ml-pipelines@image` | Production image processing and media pipeline patterns covering magic-byte validation, decompression-bomb pixel ca... |

## Workspace Diagnostics

Each skill includes a read-only Node.js ESM workspace inspector under `skills/<slug>/scripts/check-<slug>.mjs` supporting `--json`, `--strict`, `--schema`, and `--cwd <dir>`:

```bash
node skills/pandas/scripts/check-pandas.mjs --json
node skills/pandas/scripts/check-pandas.mjs --schema
```

## License

MIT License — see [LICENSE](./LICENSE) for details.
