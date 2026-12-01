<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/logo-dark.svg">
    <img src="docs/assets/logo.svg" alt="VoxNexus" width="360">
  </picture>
  <h1>Open VN</h1>
  <p>A multi-scenario Mandarin and English ASR benchmark, and the code to reproduce it.</p>
  <p>
    <a href="docs/open-vn.md"><img src="https://img.shields.io/badge/Benchmark-Open%20VN%20v1-5C6EF8" alt="Open VN v1"></a>
    <a href="https://huggingface.co/cybernexusai/VoxNexus-ASR-zh-28M-v1"><img src="https://img.shields.io/badge/%F0%9F%A4%97-VoxNexus--ASR--zh--28M--v1-FFD21E" alt="VoxNexus-ASR-zh-28M-v1"></a>
    <a href="https://huggingface.co/cybernexusai/VoxNexus-ASR-en-24M-v1"><img src="https://img.shields.io/badge/%F0%9F%A4%97-VoxNexus--ASR--en--24M--v1-FFD21E" alt="VoxNexus-ASR-en-24M-v1"></a>
    <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-blue" alt="Apache-2.0"></a>
  </p>
</div>

## Overview

**Open VN** is the benchmark of the *VoxNexus-ASR-v1* technical report. It tests speech recognition on what
on-device models find hard — conversations and meetings, far-field rooms, heavy accents, specialist vocabulary,
Mandarin–English code-switching, children and older adults — using **47 public test sets (≈1,246 h)**.

- **Fair scores.** Each component counts equally (macro average). Mandarin uses MER, English uses WER.
- **Nothing redistributed.** A script per corpus prepares *your* official download, and a fingerprint check
  confirms the data is identical before scoring.
- **Reproducible.** Every model is run from a pinned recipe, and each run records its environment.

## Benchmark

| Scenario | Open VN Mandarin | Open VN English |
|---|:---:|:---:|
| Read | 3 · 19.4 h | 3 · 12.5 h |
| Conversation | 8 · 98.9 h | 8 · 216.7 h |
| Accent | 1 · 24.9 h | 5 · 311.5 h |
| Domain-specific | 2 · 181.9 h | 4 · 170.3 h |
| Code-switching | 3 · 41.2 h | – |
| Child & senior | 3 · 13.6 h | – |
| Leaderboard-aligned | – | 7 · 154.6 h |
| **Total** | **20 · 380.0 h** | **27 · 865.6 h** |

Components · scored hours. The full list of corpora, how each one is processed and scored:
**[docs/open-vn.md](docs/open-vn.md)**.

## Results

Macro error rate (%), lower is better. Scores by scenario group: [docs/results.md](docs/results.md).

| Model | Params | Mode | Mandarin MER | English WER |
|---|---:|---|:---:|:---:|
| **VoxNexus-ASR-v1** (zh-28M / en-24M) | 25.8M / 23.5M | offline | **11.35** | **11.81** |
| **VoxNexus-ASR-v1** (zh-28M / en-24M) | 25.8M / 23.5M | streaming 0.96 s | **12.76** | **13.09** |
| Paraformer-zh | 220M | offline | 11.16 | – |
| SenseVoiceSmall | 234M | offline | 11.55 | 14.27 |
| Canary-180M-Flash | 182M | offline | – | 12.72 |
| Parakeet TDT-CTC 110M | 114M | offline | – | 13.16 |
| Paraformer-zh small (int8) | ≈80M | offline | 13.68 | – |
| Whisper small / small.en | 244M | offline | 34.49 | 15.34 |
| Xiaomi Zipformer Small | 35M | streaming 1.28 s | 16.39 | 22.59 |
| sherpa Zipformer Small CTC (zh) | ≈23M | streaming 0.64 s | 24.38 | – |

VoxNexus-ASR numbers are from the technical report; the other rows were produced with the recipes in
[`recipes/`](recipes).

## Quick start

```bash
pip install -r requirements.txt

# 1. prepare each corpus from its official download, then check it
python corpora/aishell4/prepare.py --src <downloaded files> --root <data root>
python -m bench verify --benchmark zh --data <data root>

# 2. run a model and score it
python -m bench run   --benchmark zh --data <data root> --recipe recipes/paraformer-zh.yaml --out runs/paraformer-zh
python -m bench score --benchmark zh --data <data root> --preds runs/paraformer-zh
```

To evaluate your own model, write a small adapter (`transcribe(audios, sampling_rate, lang) -> list[str]`) and a
recipe. Multi-GPU runs, adding a model and the scoring details: **[docs/usage.md](docs/usage.md)**.

## License

Code: [Apache-2.0](LICENSE); bundled third-party normalizers keep their own licenses ([NOTICE](NOTICE)).
The test sets are not included — each corpus has its own terms, listed in its `prepare.py`.
