<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/logo-dark.svg">
    <img src="docs/assets/logo.svg" alt="VoxNexus" width="360">
  </picture>
  <h1>Open VN</h1>
  <p>A multi-scenario Mandarin and English ASR benchmark, and the code to reproduce it.</p>
  <p>
    <a href="docs/open-vn.md"><img src="https://img.shields.io/badge/Benchmark-Open%20VN-5C6EF8" alt="Open VN"></a>
    <a href="https://huggingface.co/voxnexusai/VoxNexus-ASR-zh-28M-v1"><img src="https://img.shields.io/badge/%F0%9F%A4%97-VoxNexus--ASR--zh--28M--v1-FFD21E" alt="VoxNexus-ASR-zh-28M-v1"></a>
    <a href="https://huggingface.co/voxnexusai/VoxNexus-ASR-en-24M-v1"><img src="https://img.shields.io/badge/%F0%9F%A4%97-VoxNexus--ASR--en--24M--v1-FFD21E" alt="VoxNexus-ASR-en-24M-v1"></a>
    <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-blue" alt="Apache-2.0"></a>
  </p>
</div>

## Overview

**Open VN** is the benchmark of the *VoxNexus-ASR-v1* technical report. Most public ASR benchmarks cover English,
read speech, or offline recognition; on-device models instead face real conversations, noisy and far-field rooms,
heavy accents, Mandarin–English code-switching, and the voices of children and older adults. Open VN puts these
scenarios into one benchmark built from **47 public test sets (116 evaluation units, ≈1,246 h)**.

- **Fair scores.** Each component counts equally (macro average), so no single large corpus dominates.
  Mandarin uses character error rate (CER), English word error rate (WER).
- **Nothing redistributed.** A `prepare.py` per corpus converts *your* official download into 16 kHz FLAC and a
  manifest; every evaluation unit is pinned by a fingerprint (utterance count, duration, reference and audio hashes)
  that `verify` checks before scoring.
- **Reproducible.** A recipe pins each model's revision and decoding settings, every run records its environment,
  and `score` refuses incomplete predictions.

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

Components · scored hours.

**Mandarin corpora:** AISHELL-1, THCHS-30, FLEURS · WenetSpeech, MagicData-RAMC, AliMeeting, AISHELL-4, AISHELL-5 ·
Mandarin Heavy Accent · SpeechIO, GigaSpeechBench · CS-Dialogue, TALCS, ASCEND · ChildTalk, ChildMandarin, SeniorTalk

**English corpora:** LibriSpeech, FLEURS · Rev16, AppTek Call-Center, EdAcc, AMI, CHiME-6, MMCSG ·
AfriSpeech-Dialog, Svarah, ICNALE, CORAAL, GigaSpeechBench · Earnings-21, NPTEL2020 · the seven Open ASR
Leaderboard sets (AMI, Earnings-22, GigaSpeech, SPGISpeech, Voice Arena Monsoon en-IN, VoxPopuli, URGENT 2024)

Every corpus, its split, processing and license: **[docs/open-vn.md](docs/open-vn.md)**.

## Results

Macro error rate (%), lower is better. Scores by scenario group: [docs/results.md](docs/results.md).

| Model | Params | Mode | Mandarin CER | English WER |
|---|---:|---|:---:|:---:|
| **VoxNexus-ASR-v1** (zh-28M / en-24M) | 25.8M / 23.5M | offline | **11.35** | **11.81** |
| **VoxNexus-ASR-v1** (zh-28M / en-24M) | 25.8M / 23.5M | streaming 0.96 s | **12.76** | **13.09** |
| Paraformer-large | 220M | offline | 11.16 | – |
| SenseVoiceSmall | 234M | offline | 11.55 | 14.27 |
| Canary-180M-Flash | 182M | offline | – | 12.72 |
| Parakeet TDT-CTC 110M | 114M | offline | – | 13.16 |
| Paraformer | 71M | offline | 13.68 | – |
| Whisper small / small.en | 244M | offline | 34.49 | 15.34 |
| Xiaomi Zipformer Small | 35M | streaming 1.28 s | 16.39 | 22.59 |
| Zipformer Small CTC (zh) | ≈23M | streaming 0.64 s | 24.38 | – |

VoxNexus-ASR numbers are from the technical report; the other rows were produced with the recipes in
[`recipes/`](recipes) and agree with the report within 0.04. The technical report compares 38 Mandarin and 77 English
model configurations.

## VoxNexus-ASR models

Two open-weight streaming Zipformer transducers (stateless predictor + RNN-T) released with the technical report.
The same weights decode both in streaming mode and offline; both are published as FP32 and INT8 ONNX models for
[sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx).

| Model | Language | Inference params | ONNX FP32 / INT8 | Open ASR Leaderboard (7 sets) |
|---|---|---:|---:|:---:|
| [VoxNexus-ASR-zh-28M-v1](https://huggingface.co/voxnexusai/VoxNexus-ASR-zh-28M-v1) | Mandarin (incl. code-switching) | 25.81M | 99.6 MB / 28.3 MB | – |
| [VoxNexus-ASR-en-24M-v1](https://huggingface.co/voxnexusai/VoxNexus-ASR-en-24M-v1) | English | 23.51M | 90.8 MB / 26.0 MB | 7.98 offline / 8.94 streaming |

## Quick start

```bash
pip install -r requirements.txt                       # Python >= 3.10

# 1. prepare each corpus from its official download, then check it against the pinned fingerprints
python corpora/aishell4/prepare.py --src <downloaded files> --root <data root>
python -m bench verify --benchmark zh --data <data root> [--audio]

# 2. run a model recipe and score it
python -m bench run   --benchmark zh --data <data root> --recipe recipes/paraformer-zh.yaml --out runs/paraformer-zh
python -m bench score --benchmark zh --data <data root> --preds runs/paraformer-zh
```

`score` writes `report.zh.json` and `report.zh.md` with every unit, component and group. `run` can be split into
shards (`--shard i/N`) across GPUs and resumed after a crash. Some corpora need registration or an accepted license
first ([list](docs/open-vn.md#access)); each `prepare.py` says where to get its corpus.

## Evaluate your own model

Write an adapter that turns 16 kHz audio into raw text, and a recipe that pins its settings:

```python
# adapters/my_model.py
class Adapter:
    def __init__(self, model_path: str, device: str = "cuda:0"):
        self.model = load_my_model(model_path, device)

    def transcribe(self, audios, sampling_rate, lang):     # list of float32 arrays -> list of str
        return [self.model.recognize(a, language=lang) for a in audios]
```

```yaml
# recipes/my-model.yaml
model: my-model
adapter: my_model
args: {model_path: <path to the checkpoint>}
chunk_length_s: 30        # longer recordings are cut at silences into chunks of at most this length
batch_size: 16
langs: {en: {}, zh: {}}
```

Normalization happens at scoring time, identically for every model, so the adapter returns the model's raw output
(and raises for a language the model does not support). Ready-made adapters cover `transformers` (Whisper), NeMo, FunASR and sherpa-onnx.

## Scoring

- **English:** Whisper `EnglishTextNormalizer` (pinned to the Open ASR Leaderboard's 2025-09 version), word tokens,
  compound words merged during alignment (`white paper` = `whitepaper`).
- **Mandarin:** Fun-ASR mixed Chinese–English normalization (`2024` = `二零二四`, traditional → simplified); one
  token per Chinese character, per digit and per English word.
- **Not scored:** utterances with an empty normalized reference (3,742 English, 11 Mandarin) and audio under 50 ms.
- **Long recordings** are cut at the quietest point near the chunk limit, decoded chunk by chunk, and scored as one
  utterance.

## Documentation

| | |
|---|---|
| [docs/open-vn.md](docs/open-vn.md) | Benchmark definition: every component, data processing, metrics, versions, access |
| [docs/results.md](docs/results.md) | Scores by scenario group, run environment, expected run-to-run variation |
| [docs/usage.md](docs/usage.md) | Repository layout, multi-GPU runs, adding a model, scoring implementation and sources |

## License

Code: [Apache-2.0](LICENSE); bundled third-party normalizers keep their own licenses ([NOTICE](NOTICE)).
The test sets are not included — each corpus has its own terms, listed in its `prepare.py`.
