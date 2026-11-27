# voxnexus-asr-bench

Reproducible ASR evaluation on public test sets: English (`en`, 27 components) and Mandarin
Chinese (`zh`, 20 components). The repository has three parts:

1. **data**: one `prepare.py` per corpus turns the files *you* downloaded from the official source into
   evaluation data (16 kHz mono FLAC + `manifest.jsonl`). No audio or text is redistributed here.
2. **inference**: `python -m bench run` runs a model recipe over a benchmark and stores raw transcripts.
3. **scoring**: `python -m bench score` normalizes, scores and aggregates. No punctuation metrics.

```
corpora/<corpus>/prepare.py     official download -> <root>/<corpus>/<lang>/<leaf>/{manifest.jsonl, audio/}
benchmarks/<lang>.yaml         groups -> components -> leaves, plus a fingerprint per leaf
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
download and the FLAC files shows up. A few English corpora are resampled or decoded by libraries whose output can
change by a sample between versions (listed under `audio_tool_dependent` in `benchmarks/en.yaml`, with the versions
the pinned data was built with); an audio mismatch there is a warning, not an error.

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

A recipe pins the adapter arguments, chunk length and batch size; model paths are left for you to fill in.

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
| alignment | kaldialign 0.12.0 `edit_distance(merge_compounds=True)`: `white paper` = `whitepaper` | plain Levenshtein (rapidfuzz), no compound merging | English: same as the Open ASR Leaderboard's `score_results`; Chinese: standard character error rate (mixed error rate on code-switched text) |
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

`en` (27 components, 60 leaves, 866 h) and `zh` (20 components, 56 leaves, 380 h) are
complete: every leaf has a `prepare.py` and a pinned fingerprint (references and audio), and `verify --audio` passes
on data built from the official downloads. Every recipe in `recipes/` has been run end to end over its benchmark(s) with this harness.

Run-to-run differences to expect: batched inference is not bit-exact, so changing the number of shards or the
batch size moves a leaf by up to about 0.1 and the global score by a few hundredths.

## License

Apache License 2.0 (`LICENSE`). Third-party code under `bench/langs/vendor/` keeps its own license (Apache-2.0, and MIT for the parts taken from openai/whisper); see `NOTICE`. The test sets are not part of this repository: each corpus has its own license and terms of use (several are non-commercial or need registration), stated in the docstring of its `corpora/<corpus>/prepare.py`; obtain it from the publisher and follow those terms.
