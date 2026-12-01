<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/logo-dark.svg">
    <img src="docs/assets/logo.svg" alt="VoxNexus" width="420">
  </picture>
  <h1>Open VN</h1>
  <p>
    <b>A multi-scenario Mandarin and English ASR benchmark, and the code to reproduce it</b><br>
    Benchmark of the <em>VoxNexus-ASR-v1: Low-Compute Streaming Speech Recognition</em> technical report
  </p>
  <p>
    <a href="docs/open-vn.md"><img src="https://img.shields.io/badge/Benchmark-Open%20VN%20v1-5C6EF8" alt="Open VN v1"></a>
    <a href="https://huggingface.co/cybernexusai/VoxNexus-ASR-zh-28M-v1"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Model-VoxNexus--ASR--zh--28M--v1-FFD21E" alt="VoxNexus-ASR-zh-28M-v1"></a>
    <a href="https://huggingface.co/cybernexusai/VoxNexus-ASR-en-24M-v1"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Model-VoxNexus--ASR--en--24M--v1-FFD21E" alt="VoxNexus-ASR-en-24M-v1"></a>
    <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-blue" alt="Apache-2.0"></a>
    <img src="https://img.shields.io/badge/Python-%E2%89%A53.10-3776AB" alt="Python >= 3.10">
  </p>
  <p>
    <b>2</b> languages · <b>47</b> components · <b>116</b> evaluation units · <b>≈1,246 h</b> · public test sets only
  </p>
</div>

## 🧭 Overview

**Open VN** measures speech recognition where on-device models actually struggle: real conversations, meetings and
far-field rooms, heavy accents, specialist vocabulary, Mandarin–English code-switching, and the voices of children and
older adults. Every test set is public; this repository holds everything needed to rebuild the benchmark from the
official downloads and to score any model on it the same way.

- 🗣️ **Two benchmarks.** Open VN Mandarin (`zh`, 20 components, 380.0 h) and Open VN English (`en`, 27 components,
  865.6 h), organised into scenario groups.
- ⚖️ **Macro-averaged.** Every component counts equally, so no single large corpus dominates the score.
  Mandarin is scored by mixed error rate (MER), English by word error rate (WER).
- 🔒 **Nothing redistributed, everything pinned.** A `prepare.py` per corpus converts *your* official download;
  every evaluation unit is pinned by a fingerprint (utterance count, duration, reference hash, audio hash) that
  `verify` checks before scoring.
- 🔁 **Reproducible runs.** A recipe pins a model's revision and settings, each run records its environment, and
  `score` refuses incomplete predictions.

The full definition (composition, data processing, metrics, versions) is in **[`docs/open-vn.md`](docs/open-vn.md)**.

## 🤖 VoxNexus-ASR models

Two open-weight streaming Zipformer transducers released with the technical report. Each one decodes both causally
(streaming) and offline from the same weights, and ships as FP32 and INT8 ONNX models for
[sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx).

| | 🤗 [VoxNexus-ASR-zh-28M-v1](https://huggingface.co/cybernexusai/VoxNexus-ASR-zh-28M-v1) | 🤗 [VoxNexus-ASR-en-24M-v1](https://huggingface.co/cybernexusai/VoxNexus-ASR-en-24M-v1) |
|---|---|---|
| Language | Mandarin (incl. code-switching) | English |
| Architecture | streaming Zipformer + stateless predictor + RNN-T | same |
| Inference parameters | 25.81M | 23.51M |
| ONNX size (FP32 / INT8) | 99.6 MB / 28.3 MB | 90.8 MB / 26.0 MB |
| Open VN, streaming (0.96 s chunk) | **12.76** MER | **13.09** WER |
| Open VN, offline | **11.35** MER | **11.81** WER |
| Open ASR Leaderboard, 7 sets (offline / streaming) | – | **7.98** / **8.94** WER |

## 🗂️ Benchmark

| Scenario | Open VN Mandarin (`zh`) | Open VN English (`en`) |
|---|---|---|
| 📖 **Read** | AISHELL-1, THCHS-30, FLEURS · 19.4 h | LibriSpeech test-clean / test-other, FLEURS · 12.5 h |
| 💬 **Conversation** | WenetSpeech net / meeting, MagicData-RAMC, AliMeeting near / far, AISHELL-4, AISHELL-5 near / far · 98.9 h | Rev16, AppTek Call-Center, EdAcc, AMI ihm / sdm, CHiME-6, MMCSG wearer / partner · 216.7 h |
| 🌏 **Accent** | Mandarin Heavy Accent · 24.9 h | AfriSpeech-Dialog general, Svarah, ICNALE, CORAAL, GigaSpeechBench locales · 311.5 h |
| 🧪 **Domain-specific** | SpeechIO (26 sets), GigaSpeechBench domains · 181.9 h | Earnings-21, NPTEL2020, AfriSpeech-Dialog medical, GigaSpeechBench domains · 170.3 h |
| 🔀 **Code-switching** | CS-Dialogue, TALCS, ASCEND · 41.2 h | |
| 👶 **Child & senior** | ChildTalk, ChildMandarin, SeniorTalk · 13.6 h | |
| 🏁 **Leaderboard-aligned** | | the 7 Open ASR Leaderboard sets: AMI, Earnings-22, GigaSpeech, SPGISpeech, Monsoon en-IN, VoxPopuli, URGENT 2024 · 154.6 h |
| **Total** | **20 components · 56 units · 286,255 utterances · 380.0 h** | **27 components · 60 units · 249,086 utterances · 865.6 h** |

Hours and utterances count scored utterances only. Some components average several units (SpeechIO 26 sets,
GigaSpeechBench 12 domains / 6 locales, ICNALE 11 regions, CORAAL 8 locales). The score of a benchmark is the
unweighted mean of its components; a group score is the mean of the group's components.

## 📊 Results

Error rates (%), lower is better. The VoxNexus-ASR rows are from the technical report; the other rows were produced
with the recipes in [`recipes/`](recipes) and this harness.

**Open VN Mandarin** (MER)

| Model | Params | Mode | **MER** | Read | Conversation | Accent | Domain-specific | Code-switching | Child & senior |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 🟣 **VoxNexus-ASR-zh-28M-v1** | 25.8M | offline | **11.35** | 5.42 | 15.16 | 9.81 | 6.37 | 8.79 | 13.53 |
| 🟣 **VoxNexus-ASR-zh-28M-v1** | 25.8M | streaming 0.96 s | **12.76** | 6.32 | 17.01 | 10.73 | 7.33 | 9.75 | 15.20 |
| `paraformer-zh` | 220M | offline | 11.16 | 3.66 | 15.86 | 9.35 | 4.55 | 9.60 | 12.72 |
| `sensevoice-small` | 234M | offline | 11.55 | 4.30 | 16.25 | 9.49 | 5.38 | 9.37 | 13.23 |
| `paraformer-zh-small-int8` | ≈80M | offline | 13.68 | 5.57 | 18.63 | 11.04 | 6.80 | 12.68 | 15.02 |
| `xiaomi-zipformer-small-streaming-c64` | 35M | streaming 1.28 s | 16.39 | 7.29 | 21.97 | 14.55 | 9.05 | 12.37 | 20.17 |
| `sherpa-zipformer-small-ctc-zh-streaming` | ≈23M | streaming 0.64 s | 24.38 | 9.11 | 29.78 | 21.13 | 12.01 | 27.25 | 31.70 |
| `whisper-small` | 244M | offline | 34.49 | 11.45 | 40.83 | 33.01 | 16.32 | 41.14 | 46.58 |

**Open VN English** (WER)

| Model | Params | Mode | **WER** | Read | Conversation | Accent | Domain-specific | Leaderboard-aligned |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| 🟣 **VoxNexus-ASR-en-24M-v1** | 23.5M | offline | **11.81** | 5.74 | 16.21 | 14.27 | 10.69 | 8.25 |
| 🟣 **VoxNexus-ASR-en-24M-v1** | 23.5M | streaming 0.96 s | **13.09** | 6.76 | 17.75 | 16.48 | 11.13 | 9.18 |
| `canary-180m-flash` | 182M | offline | 12.72 | 3.27 | 19.44 | 14.90 | 11.96 | 7.96 |
| `parakeet-tdt_ctc-110m` | 114M | offline | 13.16 | 4.10 | 19.62 | 15.71 | 12.03 | 8.48 |
| `sensevoice-small` | 234M | offline | 14.27 | 5.37 | 18.95 | 18.19 | 15.74 | 9.07 |
| `whisper-small.en` | 244M | offline | 15.34 | 4.94 | 22.45 | 18.54 | 14.63 | 9.79 |
| `xiaomi-zipformer-small-streaming-c64` | 35M | streaming 1.28 s | 22.59 | 12.44 | 27.21 | 29.95 | 24.55 | 15.29 |

The technical report compares 38 Mandarin and 77 English model configurations on Open VN.

<details>
<summary>How the recipe rows were produced, and how much a rerun may differ</summary>

Model files at the revision in each recipe's `source`, the recipe's chunk length and batch size, 16-32 shards over
8 NVIDIA L20 GPUs. One container per runtime (Python 3.11 unless noted):

| recipes | packages |
|---|---|
| `canary-180m-flash`, `parakeet-tdt_ctc-110m` | Python 3.12, nemo_toolkit 2.6.0rc0, torch 2.9.0 (NVIDIA NGC build, CUDA 13.0), transformers 4.57.3, lhotse 1.32.1 |
| `whisper-small.en`, `whisper-small` | torch 2.13.0 (CUDA 13.0), transformers 4.57.6 |
| `paraformer-zh`, `sensevoice-small` | funasr 1.4.16, torch 2.11.0 (CUDA 13.0) |
| `xiaomi-zipformer-small-streaming-c64`, `sherpa-zipformer-small-ctc-zh-streaming`, `paraformer-zh-small-int8` | sherpa-onnx 1.13.4 GPU build with a patched memory arena (allocation only; the official 1.13.4 GPU wheel is expected to give the same transcripts, not checked on GPU) |

Batched GPU inference is not bit-exact, so a different number of shards, batch composition, GPU or package version
moves a leaf by a few tenths at most and the global score by a few hundredths. Measured here: two independent runs
of each recipe (another harness and this one, same containers, different sharding) differ by at most 0.04 globally,
0.14 in a group and 0.38 in a leaf (a small ICNALE region). A larger gap usually means different data (run
`verify --audio`), a different model revision, or a different recipe.

The Mandarin numbers in the technical report were computed on a snapshot that differs from v1 in 18 SpeechIO
utterances, which moves the Mandarin macro average by about 0.001.
</details>

## 🚀 Quick start

```bash
pip install -r requirements.txt                                                       # Python >= 3.10

# 1. prepare: one script per corpus, run on the files you downloaded from the official source
python corpora/aishell4/prepare.py --src <unpacked test.tar.gz> --root <data root>

# 2. verify: compare every unit with its pinned fingerprint (--audio also hashes the decoded audio)
python -m bench verify --benchmark zh --data <data root> [--audio]

# 3. run a model recipe, then score
python -m bench run   --benchmark zh --data <data root> --recipe recipes/paraformer-zh.yaml --out runs/paraformer-zh
python -m bench score --benchmark zh --data <data root> --preds runs/paraformer-zh
```

`score` writes `report.zh.json` (every leaf, component and group, plus the recipe and the recorded environment) and
a Markdown summary `report.zh.md` to the predictions directory. Each `prepare.py` docstring says where to get the corpus, what the script reads and what
it needs beyond `requirements.txt` (AfriSpeech-Dialog needs `ffmpeg`).

🔑 Most corpora are free downloads. These need an account, an accepted agreement or a request first: ChildMandarin,
SeniorTalk, CS-Dialogue and Svarah (gated on Hugging Face), WenetSpeech (password from the authors), ICNALE
(registration), MMCSG (Meta's license agreement), Mandarin Heavy Accent (MagicHub account), and the GigaSpeech /
SPGISpeech parts of the Open ASR Leaderboard sets (their own terms).

<details>
<summary>Multiple GPUs, resuming, and what <code>verify</code> checks</summary>

`run` writes one file per leaf and shard and skips finished ones, so it can be resumed (run the same command again)
and spread over processes. To use several GPUs, start one process per shard and pin each to a GPU:

```bash
N=16; GPUS=8                                                    # 16 shards, 2 processes per GPU
for i in $(seq 0 $((N - 1))); do
  CUDA_VISIBLE_DEVICES=$((i % GPUS)) python -m bench run --benchmark zh --data <data root> \
    --recipe recipes/paraformer-zh.yaml --out runs/paraformer-zh --shard $i/$N > runs/paraformer-zh.$i.log 2>&1 &
done
wait
python -m bench score --benchmark zh --data <data root> --preds runs/paraformer-zh
```

Adapters default to `device: cuda:0`; `CUDA_VISIBLE_DEVICES` decides which physical GPU that is. `score` refuses to
score if a shard or an utterance is missing (a crashed shard shows up there; rerun its command). The first `run`
pins the resolved recipe in `<out>/recipe.<lang>.json` and later processes with different settings are refused, so
one output directory never mixes predictions from two configurations. Every process also records its environment
(Python, package versions, repository commit, GPUs) under `<out>/env/`; `score` copies the recipe and these records
into `report.<benchmark>.json`.

`verify` compares each leaf with the fingerprint pinned in the benchmark: number of utterances, total duration, a hash
of the references and, with `--audio`, a hash of the decoded 16-bit samples, so a mistake anywhere between the
download and the FLAC files shows up. Some corpora are resampled or decoded by libraries whose output can change by
a sample between versions (eight English corpora, and WenetSpeech's Opus audio in Mandarin; listed under
`audio_tool_dependent` in `benchmarks/<lang>.yaml`, with the versions the pinned data was built with); an audio
mismatch there is a warning, not an error.
</details>

## 🧩 Add your model

The adapters here are worked examples for four common runtimes, not a model zoo:

| adapter | recipes | runtime |
|---|---|---|
| `whisper` | `whisper-small.en`, `whisper-small` | `transformers` |
| `nemo` | `canary-180m-flash`, `parakeet-tdt_ctc-110m` | `nemo_toolkit[asr]` |
| `funasr` | `paraformer-zh`, `sensevoice-small` | `funasr` |
| `sherpa_onnx` | `xiaomi-zipformer-small-streaming-c64`, `sherpa-zipformer-small-ctc-zh-streaming`, `paraformer-zh-small-int8`; offline transducers use `mode: offline` | `sherpa-onnx` (GPU build for `provider: cuda`) |

A new model needs one adapter and one recipe. The adapter gets a list of mono float32 arrays at 16 kHz (recordings
longer than the recipe's `chunk_length_s` are already cut into chunks) and returns one raw transcript per array:

```python
# adapters/my_model.py
import numpy as np


class Adapter:
    def __init__(self, model_path: str, device: str = "cuda:0"):
        from my_asr import load                      # the model's own package
        self.model = load(model_path, device=device)

    def transcribe(self, audios, sampling_rate, lang):
        if lang not in ("en", "zh"):
            raise ValueError(f"unsupported language {lang!r}")    # never fall back to another language
        return [self.model.recognize(np.asarray(a, dtype=np.float32), language=lang) for a in audios]
```

```yaml
# recipes/my-model.yaml
model: my-model
adapter: my_model                 # module name under adapters/
args: {model_path: <path to the checkpoint>}
chunk_length_s: 30                # long-form chunk length; the best value depends on the model
batch_size: 16                    # audios per transcribe() call (also capped by max_batch_audio_s, default 480 s)
langs:                            # languages the recipe supports; per-language keys override the ones above
  en: {}
  zh: {args: {model_path: <path to the Chinese checkpoint>}}
```

Rules: return the model's raw text (normalization happens at scoring time, identically for every model); raise for a
language the model does not support; if the output of a model depends on what else is in the batch (zero padding
changes the decoding), set `batch_size: 1`. A recipe also records (`source`) the Hugging Face revision of the model
files; model paths are left for you to fill in.

## 📏 Scoring

The error rate is `100 · (S + D + I) / N` per evaluation unit; component = mean of its units, group = mean of its
components, benchmark = mean of **all** components, each rounded to 2 decimals before averaging further.

| step | English (`bench/langs/en.py`) | Mandarin (`bench/langs/zh.py`) |
|---|---|---|
| normalizer | Whisper `EnglishTextNormalizer`, as in the Open ASR Leaderboard (2025-09 version) | Fun-ASR mixed Chinese–English TN + ITN (`2024` = `二零二四`), traditional → simplified |
| token | word | one Chinese character, or one run of Latin letters / digits |
| alignment | kaldialign, compound words merged (`white paper` = `whitepaper`) | plain Levenshtein |
| metric | WER | MER (equals CER on text without Latin words) |
| not scored | empty normalized reference; audio < 50 ms | same |

<details>
<summary>Sources of each step and deliberate differences from the Open ASR Leaderboard</summary>

| step | English | Mandarin | source |
|---|---|---|---|
| bracket guard | unbalanced or > 10-word `(`/`[`/`<` spans: only the bracket is removed | same | ours (`bench/text.py`): the Whisper regexes would otherwise delete everything up to the next `)`, which on long-form can be hours of text |
| normalizer | Whisper `EnglishTextNormalizer` (spelling map, numbers to digits, fillers, punctuation) | Fun-ASR `whisper_mix_normalize`: Latin segments through Whisper's English/basic normalizer; Chinese segments TN (`cn_tn.py`, Zhiyang Zhou / Jiayu Du) then ITN (`format5res.py`, Mengze Chen); traditional -> simplified (`zhconv`) | [huggingface/open_asr_leaderboard](https://github.com/huggingface/open_asr_leaderboard) `normalizer/` (Apache-2.0; itself copied from [openai/whisper](https://github.com/openai/whisper), MIT), frozen at its 2025-09 state; [QwenAudio/Fun-ASR](https://github.com/QwenAudio/Fun-ASR) `tools/` (Apache-2.0) as of 2026-09-07. Copies in `bench/langs/vendor/` |
| tokens | words | NFKC, lower-case, punctuation dropped, every CJK character one token, a run of Latin letters/digits one token | Chinese token step is ours (Fun-ASR's pipeline keeps punctuation) |
| alignment | kaldialign 0.12.0 `edit_distance(merge_compounds=True)` | plain Levenshtein (rapidfuzz), no compound merging | English: same as the Open ASR Leaderboard's `score_results` |
| rate | corpus-level: errors / reference tokens | same | |
| exclusions | utterances whose normalized reference is empty; audio < 50 ms | same | the empty-reference rule follows the leaderboard; the 50 ms rule is ours |

Deliberate differences from the current Open ASR Leaderboard code: its English normalizer gained a filler-word table,
`ok` -> `okay` and acronym/name tables in 2026-04 … 2026-07, which lower WER by about 0.4 on conversational sets; v1 of
both benchmarks keeps the 2025-09 normalizer. The leaderboard merges compounds for every language; here only English
does (Chinese is scored per character anyway). No punctuation metrics.

Long-form English: compound merging is an O(N*M) dynamic programme (about 280 s for one Earnings-21 call). By default
long pairs are split at runs of >= 32 identical tokens and aligned piecewise. That can only over-count, and merging
compounds can only lower the count below the plain Levenshtein distance, so any piecewise result above the plain
distance is provably wrong and is recomputed exactly. `--exact` turns the shortcut off; on 73 units of a full English
run both give identical numbers (200 s vs 1,225 s).
</details>

## 📁 Repository layout

```
corpora/<corpus>/prepare.py     official download -> <root>/<corpus>/<lang>/<leaf>/{manifest.jsonl, audio/}
benchmarks/<lang>.yaml          groups -> components -> leaves, plus a fingerprint per leaf
docs/open-vn.md                 benchmark definition: composition, data processing, metrics
bench/                          harness; knows nothing about specific languages
bench/langs/<lang>.py           language plugin: normalizer, token unit, compound merging
bench/langs/vendor/             third-party normalizers, pinned (see its README)
adapters/<name>.py              one per model family: transcribe(audios, sr, lang) -> list[str]
recipes/<model>.yaml            exact settings for one model
```

A manifest row is one utterance: `id`, `audio_filepath`, `duration`, `text` (the reference).

**Status:** both benchmarks are complete. Every leaf has a `prepare.py` and a pinned fingerprint (references and
audio), `verify --audio` passes on data built from the official downloads, and every recipe in `recipes/` has been
run end to end over its benchmark(s) with this harness.

## 📜 License

Apache License 2.0 (`LICENSE`). Third-party code under `bench/langs/vendor/` keeps its own license (Apache-2.0, and MIT
for the parts taken from openai/whisper); see `NOTICE`. The test sets are not part of this repository: each corpus has
its own license and terms of use (several are non-commercial or need registration), stated in the docstring of its
`corpora/<corpus>/prepare.py`; obtain it from the publisher and follow those terms. The VoxNexus-ASR models are
distributed under the licenses stated in their Hugging Face repositories.
