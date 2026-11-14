# Reproducible Tabular & Tensor Feature Pipelines with Pandas and NumPy

Reproducible Tabular & Tensor Feature Pipelines with Pandas and NumPy — production Agent Skills (pandas, numpy, deep-learning, python, vector-database) with zero-dependency Node.js workspace baseline diagnostics.

- **Repository**: `DetectiveMound86/pandas-numpy-ml-pipelines`
- **Skills**: 6 domain-native Agent Skills
- **Stacks**: Python / Hybrid Dense HNSW + Sparse BM25 Retrieval, Reciprocal Rank Fusion & ACL Pre-Filters (1), Python / NumPy 2.x Contiguous Vectorized Arrays (1), Python / Pandas 2.x Copy-on-Write & Arrow-Backed DataFrames (1), Python / PyTorch 2 AMP (bfloat16/fp16), AdamW Decay Split, Grad Clipping & Atomic Checkpoints (1), Python 3.12+ / Strict Typing, asyncio.TaskGroup, Protocols & Cancellation Safety (1), Streaming Image Pipeline (libvips / Sharp / AVIF & WebP) (1)
- **Diagnostic Runtime**: Node.js ESM built-ins only (`node:fs`, `node:path`) — zero external dependencies, zero network calls, zero subprocesses
- **License**: [MIT](./LICENSE)

## Quick Install

Install the full skill pack with the Agent Skills CLI:

```bash
npx skills add DetectiveMound86/pandas-numpy-ml-pipelines
```

List available skills or install specific skills selectively:

```bash
npx skills add DetectiveMound86/pandas-numpy-ml-pipelines --list
npx skills add DetectiveMound86/pandas-numpy-ml-pipelines --skill pandas
npx skills add DetectiveMound86/pandas-numpy-ml-pipelines --skill pandas --skill numpy
```

## Skills Catalog

| # | Skill | Title | Category | Stack Profile | Diagnostic Script | Install Command |
| ---: | :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | [`pandas`](./skills/pandas/SKILL.md) | Pandas | Vector & ML Data | Python / Pandas 2.x Copy-on-Write & Arrow-Backed DataFrames | [`check-pandas.mjs`](./skills/pandas/scripts/check-pandas.mjs) | `npx skills add DetectiveMound86/pandas-numpy-ml-pipelines --skill pandas` |
| 2 | [`numpy`](./skills/numpy/SKILL.md) | NumPy | Vector & ML Data | Python / NumPy 2.x Contiguous Vectorized Arrays | [`check-numpy.mjs`](./skills/numpy/scripts/check-numpy.mjs) | `npx skills add DetectiveMound86/pandas-numpy-ml-pipelines --skill numpy` |
| 3 | [`deep-learning`](./skills/deep-learning/SKILL.md) | Deep Learning | Vector And ML Data | Python / PyTorch 2 AMP (bfloat16/fp16), AdamW Decay Split, Grad Clipping & Atomic Checkpoints | [`check-deep-learning.mjs`](./skills/deep-learning/scripts/check-deep-learning.mjs) | `npx skills add DetectiveMound86/pandas-numpy-ml-pipelines --skill deep-learning` |
| 4 | [`python`](./skills/python/SKILL.md) | Python | Python Backend Engineering | Python 3.12+ / Strict Typing, asyncio.TaskGroup, Protocols & Cancellation Safety | [`check-python.mjs`](./skills/python/scripts/check-python.mjs) | `npx skills add DetectiveMound86/pandas-numpy-ml-pipelines --skill python` |
| 5 | [`vector-database`](./skills/vector-database/SKILL.md) | Vector Database | Vector And ML Data | Python / Hybrid Dense HNSW + Sparse BM25 Retrieval, Reciprocal Rank Fusion & ACL Pre-Filters | [`check-vector-database.mjs`](./skills/vector-database/scripts/check-vector-database.mjs) | `npx skills add DetectiveMound86/pandas-numpy-ml-pipelines --skill vector-database` |
| 6 | [`image`](./skills/image/SKILL.md) | Image | AI Image Generation | Streaming Image Pipeline (libvips / Sharp / AVIF & WebP) | [`check-image.mjs`](./skills/image/scripts/check-image.mjs) | `npx skills add DetectiveMound86/pandas-numpy-ml-pipelines --skill image` |

## Skill Summaries & References

| Skill | Summary | References |
| :--- | :--- | :--- |
| [`pandas`](./skills/pandas/SKILL.md) | Production Pandas 2.x data engineering patterns covering Copy-on-Write hygiene, explicit PyArrow/nullable dtypes, pure vectorized transforms, categorical bounds, and Parquet I/O. | [Architecture](./skills/pandas/references/architecture-rules.md) · [Checklist](./skills/pandas/references/verification-checklist.md) |
| [`numpy`](./skills/numpy/SKILL.md) | Production NumPy 2.x numerical computing patterns enforcing C-contiguous memory layouts, shape-safe broadcasting, NaN/Inf stability guards, pre-allocated buffers, and `Generator` PRNGs. | [Architecture](./skills/numpy/references/architecture-rules.md) · [Checklist](./skills/numpy/references/verification-checklist.md) |
| [`deep-learning`](./skills/deep-learning/SKILL.md) | Production PyTorch deep learning engineering covering `bfloat16`/`fp16` mixed precision, `AdamW` no-decay parameter splitting, unscaled gradient clipping, non-finite loss guards, and atomic checkpointing. | [Architecture](./skills/deep-learning/references/architecture-rules.md) · [Checklist](./skills/deep-learning/references/verification-checklist.md) |
| [`python`](./skills/python/SKILL.md) | Production Python 3.12+ backend architecture covering structured `asyncio.TaskGroup` concurrency, `asyncio.timeout` deadlines, structural `Protocol` contracts, and exception-group resilience. | [Architecture](./skills/python/references/architecture-rules.md) · [Checklist](./skills/python/references/verification-checklist.md) |
| [`vector-database`](./skills/vector-database/SKILL.md) | Production vector database engineering covering strict dimension/L2-norm validation, mandatory tenant/ACL pre-filtering, HNSW `ef_search` recall tuning, and deterministic Reciprocal Rank Fusion (RRF) hybrid search. | [Architecture](./skills/vector-database/references/architecture-rules.md) · [Checklist](./skills/vector-database/references/verification-checklist.md) |
| [`image`](./skills/image/SKILL.md) | Production image processing and media pipeline patterns covering magic-byte validation, decompression-bomb pixel caps, EXIF stripping, and bounded libvips streaming. | [Architecture](./skills/image/references/architecture-rules.md) · [Checklist](./skills/image/references/verification-checklist.md) |

## Repository Layout

Every skill lives under `skills/<slug>/` with five self-contained files:

```text
pandas-numpy-ml-pipelines/
├── README.md
├── LICENSE
├── .gitignore
└── skills/
    └── pandas/
        ├── SKILL.md
        ├── package.json
        ├── scripts/check-pandas.mjs
        └── references/
            ├── architecture-rules.md
            └── verification-checklist.md
```

## Local Verification

Every diagnostic script runs directly with Node.js (zero `npm install` required) and supports `--json`, `--strict`, `--schema`, and `--cwd <dir>`:

```bash
node --check skills/pandas/scripts/check-pandas.mjs
node skills/pandas/scripts/check-pandas.mjs --json --cwd .
node skills/pandas/scripts/check-pandas.mjs --schema --cwd .
```

## License

MIT — Copyright (c) Detective Mound. See [LICENSE](./LICENSE).
