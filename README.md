# voxnexus-asr-bench

Reproducible ASR evaluation on **Open VN**, the benchmark of the VoxNexus-ASR technical report: Open VN English
(`en`, 27 components) and Open VN Mandarin (`zh`, 20 components), built only from public test sets. What is in
it, how each corpus is turned into evaluation data and how it is scored is described in [`docs/open-vn.md`](docs/open-vn.md).
The repository has three parts:

1. **data**: one `prepare.py` per corpus turns the files *you* downloaded from the official source into
   evaluation data (16 kHz mono FLAC + `manifest.jsonl`). No audio or text is redistributed here.
2. **inference**: `python -m bench run` runs a model recipe over a benchmark and stores raw transcripts.
3. **scoring**: `python -m bench score` normalizes, scores and aggregates. No punctuation metrics.

```
corpora/<corpus>/prepare.py     official download -> <root>/<corpus>/<lang>/<leaf>/{manifest.jsonl, audio/}
benchmarks/<lang>.yaml         groups -> components -> leaves, plus a fingerprint per leaf
docs/open-vn.md                 benchmark definition: composition, data processing, metrics
bench/                          harness; knows nothing about specific languages
bench/langs/<lang>.py           language plugin: normalizer, token unit, compound merging
bench/langs/vendor/             third-party normalizers, pinned (see its README)
adapters/<name>.py              one per model family: transcribe(audios, sr, lang) -> list[str]
recipes/<model>.yaml            exact settings for one model
```

A manifest row is one utterance: `id`, `audio_filepath`, `duration`, `text` (the reference).

## Usage

```bash
pip install -r requirements.txt            # scoring + the common prepare dependencies
python corpora/aishell4/prepare.py --src <unpacked test.tar.gz> --root <data root>    # for every corpus
python -m bench verify --benchmark zh --data <data root>                               # check fingerprints
python -m bench verify --benchmark zh --data <data root> --audio                       # ... and every audio sample (slower)
python -m bench run    --benchmark zh --data <data root> --recipe recipes/paraformer-zh.yaml --out runs/paraformer-zh [--shard i/N]
python -m bench score  --benchmark zh --data <data root> --preds runs/paraformer-zh
```

Python >= 3.10.

`verify` compares each leaf with the fingerprint pinned in the benchmark: number of utterances, total duration, a hash
of the references and, with `--audio`, a hash of the decoded 16-bit samples, so a mistake anywhere between the
download and the FLAC files shows up. Some corpora are resampled or decoded by libraries whose output can change by
a sample between versions (eight English corpora, and WenetSpeech's Opus audio in Mandarin; listed under
`audio_tool_dependent` in `benchmarks/<lang>.yaml`, with the versions the pinned data was built with); an audio
mismatch there is a warning, not an error.

`run` writes one file per leaf and shard and skips finished ones, so it can be resumed (run the same command
again) and spread over processes. To use several GPUs, start one process per shard and pin each to a GPU:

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
score if a shard or an utterance is missing (a crashed shard shows up there; rerun its command). The first
`run` pins the resolved recipe in `<out>/recipe.<lang>.json` and later processes with different settings are
refused, so one output directory never mixes predictions from two configurations. Every process also records
its environment (Python, package versions, repository commit, GPUs) under `<out>/env/`; `score` copies the
recipe and these records into `report.<benchmark>.json`.

Some `prepare.py` scripts need more than `requirements.txt`: `ffmpeg` on the path (AfriSpeech-Dialog).
Each script's docstring says what it reads and needs.

### Adapters

The adapters here are worked examples for four common runtimes, not a model zoo; each has one or more recipes.

| adapter | recipes | runtime |
|---|---|---|
| `whisper` | `whisper-small.en`, `whisper-small` (attention encoder-decoder) | `transformers` |
| `nemo` | `canary-180m-flash` (multitask AED), `parakeet-tdt_ctc-110m` (TDT/CTC hybrid) | `nemo_toolkit[asr]` |
| `funasr` | `paraformer-zh`, `sensevoice-small` | `funasr` |
| `sherpa_onnx` | `xiaomi-zipformer-small-streaming-c64` (streaming transducer), `sherpa-zipformer-small-ctc-zh-streaming` (streaming CTC), `paraformer-zh-small-int8` (offline Paraformer ONNX); offline transducers use the same adapter with `mode: offline` | `sherpa-onnx` (GPU build for `provider: cuda`) |

A recipe pins the adapter arguments, chunk length and batch size, and (`source`) the Hugging Face revision of the model
files the reference results below were produced with; model paths are left for you to fill in.

### Adding a model

Write `adapters/<name>.py` with a class `Adapter`: the constructor takes the recipe's `args`, and
`transcribe(audios, sampling_rate, lang)` gets a list of mono float32 arrays at 16 kHz (recordings longer than
the recipe's `chunk_length_s` are already cut into chunks) and returns one raw transcript per array, in order.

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

Rules: return the model's raw text (normalization happens at scoring time, identically for every model); raise
for a language the model does not support; if the output of a model depends on what else is in the batch
(zero padding changes the decoding), set `batch_size: 1`.

## Scoring

What is ours and what is taken from elsewhere:

| step | English (`bench/langs/en.py`) | Chinese (`bench/langs/zh.py`) | source |
|---|---|---|---|
| bracket guard | unbalanced or > 10-word `(`/`[`/`<` spans: only the bracket is removed | same | ours (`bench/text.py`): the Whisper regexes would otherwise delete everything up to the next `)`, which on long-form can be hours of text |
| normalizer | Whisper `EnglishTextNormalizer` (spelling map, numbers to digits, fillers, punctuation) | Fun-ASR `whisper_mix_normalize`: Latin segments through Whisper's English/basic normalizer; Chinese segments TN (`cn_tn.py`, Zhiyang Zhou / Jiayu Du) then ITN (`format5res.py`, Mengze Chen), so `2024` and `二零二四` match; traditional -> simplified (`zhconv`) | [huggingface/open_asr_leaderboard](https://github.com/huggingface/open_asr_leaderboard) `normalizer/` (Apache-2.0; itself copied from [openai/whisper](https://github.com/openai/whisper), MIT), frozen at its 2025-09 state; [QwenAudio/Fun-ASR](https://github.com/QwenAudio/Fun-ASR) `tools/` (Apache-2.0) as of 2026-09-07. Copies in `bench/langs/vendor/` |
| tokens | words | NFKC, lower-case, punctuation dropped, every CJK character one token, a run of Latin letters/digits one token | Chinese token step is ours (Fun-ASR's pipeline keeps punctuation) |
| alignment | kaldialign 0.12.0 `edit_distance(merge_compounds=True)`: `white paper` = `whitepaper` | plain Levenshtein (rapidfuzz), no compound merging | English: same as the Open ASR Leaderboard's `score_results`; Chinese: mixed error rate (MER), which equals the character error rate on text without Latin words |
| rate | corpus-level: errors / reference tokens | same | |
| exclusions | utterances whose normalized reference is empty; audio < 50 ms | same | the empty-reference rule follows the leaderboard; the 50 ms rule is ours |

Deliberate differences from the current Open ASR Leaderboard code: its English normalizer gained a
filler-word table, `ok` -> `okay` and acronym/name tables in 2026-04 … 2026-07, which lower WER by about
0.4 on conversational sets; v1 of both benchmarks keeps the 2025-09 normalizer. The leaderboard merges compounds
for every language; here only English does (Chinese is scored per character anyway).

Long-form English: compound merging is an O(N*M) dynamic programme (about 280 s for one Earnings-21 call).
By default long pairs are split at runs of >= 32 identical tokens and aligned piecewise. That can only
over-count, and merging compounds can only lower the count below the plain Levenshtein distance, so any
piecewise result above the plain distance is provably wrong and is recomputed exactly. `--exact` turns the
shortcut off; on 73 units of a full English run both give identical numbers (200 s vs 1,225 s).

Aggregation: component = mean of its leaves, group = mean of its components, global = mean of **all**
components, each rounded to 2 decimals before averaging further.

## Status

`en` (Open VN English: 27 components, 60 leaves, 249,086 scored utterances, 865.6 h) and `zh` (Open VN Mandarin: 20
components, 56 leaves, 286,255 scored utterances, 380.0 h) are complete: every leaf has a `prepare.py` and a pinned fingerprint (references and audio), and `verify --audio` passes
on data built from the official downloads. Every recipe in `recipes/` has been run end to end over its benchmark(s) with this harness.

Run-to-run differences to expect: batched inference is not bit-exact, so changing the number of shards or the
batch size moves a leaf by up to about 0.1 and the global score by a few hundredths.

## Reference results

Scores of the recipes in `recipes/` on `en` / `zh` v1, produced with this repository (model files at the revision in
each recipe's `source`, the recipe's chunk length and batch size, 16-32 shards over 8 NVIDIA L20 GPUs). A full
report per leaf is what `score` writes; these are the global score and the group means.

`en` (WER %, lower is better):

| recipe | WER | read | conversation | accent | domain-specific | leaderboard-aligned |
|---|---:|---:|---:|---:|---:|---:|
| `canary-180m-flash` | **12.72** | 3.27 | 19.44 | 14.90 | 11.96 | 7.96 |
| `parakeet-tdt_ctc-110m` | **13.16** | 4.10 | 19.62 | 15.71 | 12.03 | 8.48 |
| `sensevoice-small` | **14.27** | 5.37 | 18.95 | 18.19 | 15.74 | 9.07 |
| `whisper-small.en` | **15.34** | 4.94 | 22.45 | 18.54 | 14.63 | 9.79 |
| `xiaomi-zipformer-small-streaming-c64` | **22.59** | 12.44 | 27.21 | 29.95 | 24.55 | 15.29 |

`zh` (MER %, lower is better):

| recipe | MER | read | conversation | accent | domain-specific | code-switching | child-senior |
|---|---:|---:|---:|---:|---:|---:|---:|
| `paraformer-zh` | **11.16** | 3.66 | 15.86 | 9.35 | 4.55 | 9.60 | 12.72 |
| `sensevoice-small` | **11.55** | 4.30 | 16.25 | 9.49 | 5.38 | 9.37 | 13.23 |
| `paraformer-zh-small-int8` | **13.68** | 5.57 | 18.63 | 11.04 | 6.80 | 12.68 | 15.02 |
| `xiaomi-zipformer-small-streaming-c64` | **16.39** | 7.29 | 21.97 | 14.55 | 9.05 | 12.37 | 20.17 |
| `sherpa-zipformer-small-ctc-zh-streaming` | **24.38** | 9.11 | 29.78 | 21.13 | 12.01 | 27.25 | 31.70 |
| `whisper-small` | **34.49** | 11.45 | 40.83 | 33.01 | 16.32 | 41.14 | 46.58 |

Environment of these runs (one container per runtime; Python 3.11 unless noted):

| recipes | packages |
|---|---|
| `canary-180m-flash`, `parakeet-tdt_ctc-110m` | Python 3.12, nemo_toolkit 2.6.0rc0, torch 2.9.0 (NVIDIA NGC build, CUDA 13.0), transformers 4.57.3, lhotse 1.32.1 |
| `whisper-small.en`, `whisper-small` | torch 2.13.0 (CUDA 13.0), transformers 4.57.6 |
| `paraformer-zh`, `sensevoice-small` | funasr 1.4.16, torch 2.11.0 (CUDA 13.0) |
| `xiaomi-zipformer-small-streaming-c64`, `sherpa-zipformer-small-ctc-zh-streaming`, `paraformer-zh-small-int8` | sherpa-onnx 1.13.4 GPU build with a patched memory arena (allocation only; the official 1.13.4 GPU wheel is expected to give the same transcripts, not checked on GPU) |

What to expect when you rerun a recipe: batched GPU inference is not bit-exact, so a different number of shards, batch
composition, GPU or package version moves a leaf by a few tenths at most and the global score by a few hundredths.
Measured here: two independent runs of each recipe (another harness and this one, same containers, different
sharding) differ by at most 0.04 globally, 0.14 in a group and 0.38 in a leaf (a small ICNALE region). A larger gap
usually means different data (run `verify --audio`), a different model revision, or a different recipe.

Access: most corpora are free downloads. These need an account, an accepted agreement or a request first: ChildMandarin,
SeniorTalk, CS-Dialogue and Svarah (gated on Hugging Face), WenetSpeech (password from the authors),
ICNALE (registration), MMCSG (Meta's license agreement), Mandarin Heavy Accent (MagicHub account), and the
GigaSpeech / SPGISpeech parts of the Open ASR Leaderboard sets (their own terms). Each `prepare.py` says where to get it.

## License

Apache License 2.0 (`LICENSE`). Third-party code under `bench/langs/vendor/` keeps its own license (Apache-2.0, and MIT for the parts taken from openai/whisper); see `NOTICE`. The test sets are not part of this repository: each corpus has its own license and terms of use (several are non-commercial or need registration), stated in the docstring of its `corpora/<corpus>/prepare.py`; obtain it from the publisher and follow those terms.
