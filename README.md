# Pandas Numpy Ml Pipelines

[![Skills Registry](https://img.shields.io/badge/Skills_Registry-DetectiveMound86%2Fpandas-numpy-ml-pipelines-0A66C2?logo=github)](https://skills.sh/DetectiveMound86/pandas-numpy-ml-pipelines)
[![Agent Skills Spec](https://img.shields.io/badge/Agent_Skills-v1.12-blue)](https://skills.sh/DetectiveMound86/pandas-numpy-ml-pipelines)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](./LICENSE)
[![Agents](https://img.shields.io/badge/Agents-Claude_Code_%7C_Cursor_%7C_Codex_%7C_Windsurf-6E56CF)](https://skills.sh/DetectiveMound86/pandas-numpy-ml-pipelines)

Production-ready AI coding agent skills for **Pandas Numpy Ml Pipelines** (`deep-learning`, `image`, `numpy`, `pandas`, `python`, `vector-database`), featuring deterministic workspace baseline diagnostics, architecture boundary rules, and pre-release verification checklists.

## Quick Install & Baseline Verification

Install any skill with the [`skills`](https://www.npmjs.com/package/skills) CLI and run the bundled workspace baseline inspector:

```bash
npx -y skills add DetectiveMound86/pandas-numpy-ml-pipelines@deep-learning -y
node .agents/skills/deep-learning/scripts/check-deep-learning.mjs --json
```

Or install the complete repository pack:

```bash
npx -y skills add DetectiveMound86/pandas-numpy-ml-pipelines -y
node .agents/skills/deep-learning/scripts/check-deep-learning.mjs --json
```

## Included Skills (6)

| # | Skill | Domain | Diagnostic Script | Install Command | Summary |
| ---: | :--- | :--- | :--- | :--- | :--- |
| 1 | **[`deep-learning`](./skills/deep-learning/SKILL.md)** | Vector And ML Data | [`check-deep-learning.mjs`](./skills/deep-learning/scripts/check-deep-learning.mjs) | `npx -y skills add DetectiveMound86/pandas-numpy-ml-pipelines@deep-learning -y` | Production PyTorch deep learning engineering covering `bfloat16`/`fp16` mixed precision, `AdamW` no-decay parameter... |
| 2 | **[`image`](./skills/image/SKILL.md)** | AI Image Generation | [`check-image.mjs`](./skills/image/scripts/check-image.mjs) | `npx -y skills add DetectiveMound86/pandas-numpy-ml-pipelines@image -y` | Production image processing and media pipeline patterns covering magic-byte validation, decompression-bomb pixel ca... |
| 3 | **[`numpy`](./skills/numpy/SKILL.md)** | Vector & ML Data | [`check-numpy.mjs`](./skills/numpy/scripts/check-numpy.mjs) | `npx -y skills add DetectiveMound86/pandas-numpy-ml-pipelines@numpy -y` | Production NumPy 2.x numerical computing patterns enforcing C-contiguous memory layouts, shape-safe broadcasting, N... |
| 4 | **[`pandas`](./skills/pandas/SKILL.md)** | Vector & ML Data | [`check-pandas.mjs`](./skills/pandas/scripts/check-pandas.mjs) | `npx -y skills add DetectiveMound86/pandas-numpy-ml-pipelines@pandas -y` | Production Pandas 2.x data engineering patterns covering Copy-on-Write hygiene, explicit PyArrow/nullable dtypes, p... |
| 5 | **[`python`](./skills/python/SKILL.md)** | Python Backend Engineering | [`check-python.mjs`](./skills/python/scripts/check-python.mjs) | `npx -y skills add DetectiveMound86/pandas-numpy-ml-pipelines@python -y` | Production Python 3.12+ backend architecture covering structured `asyncio.TaskGroup` concurrency, `asyncio.timeout`... |
| 6 | **[`vector-database`](./skills/vector-database/SKILL.md)** | Vector And ML Data | [`check-vector-database.mjs`](./skills/vector-database/scripts/check-vector-database.mjs) | `npx -y skills add DetectiveMound86/pandas-numpy-ml-pipelines@vector-database -y` | Production vector database engineering covering strict dimension/L2-norm validation, mandatory tenant/ACL pre-filte... |

## Workspace Diagnostics

Each skill includes a read-only Node.js ESM workspace inspector under `skills/<slug>/scripts/check-<slug>.mjs` supporting `--json`, `--strict`, `--schema`, and `--cwd <dir>`:

```bash
node skills/deep-learning/scripts/check-deep-learning.mjs --json
node skills/deep-learning/scripts/check-deep-learning.mjs --schema
```

## License

MIT License — see [LICENSE](./LICENSE) for details.
