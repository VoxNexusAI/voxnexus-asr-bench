# Using the harness

- [Repository layout](#repository-layout)
- [Prepare and verify the data](#prepare-and-verify-the-data)
- [Run and score](#run-and-score)
- [Adding a model](#adding-a-model)
- [Scoring implementation](#scoring-implementation)

The benchmark itself (components, metrics, data processing) is defined in [`open-vn.md`](open-vn.md).

## Repository layout

```
corpora/<corpus>/prepare.py     official download -> <root>/<corpus>/<lang>/<leaf>/{manifest.jsonl, audio/}
benchmarks/<lang>.yaml          groups -> components -> leaves, plus a fingerprint per leaf
docs/                           benchmark definition, usage, results
bench/                          harness; knows nothing about specific languages
bench/langs/<lang>.py           language plugin: normalizer, token unit, compound merging
bench/langs/vendor/             third-party normalizers, pinned (see its README)
adapters/<name>.py              one per model family: transcribe(audios, sr, lang) -> list[str]
recipes/<model>.yaml            exact settings for one model
```

A manifest row is one utterance: `id`, `audio_filepath`, `duration`, `text` (the reference).

## Prepare and verify the data

```bash
pip install -r requirements.txt            # scoring + the common prepare dependencies (Python >= 3.10)
python corpora/aishell4/prepare.py --src <unpacked test.tar.gz> --root <data root>    # for every corpus
python -m bench verify --benchmark zh --data <data root>                               # check fingerprints
python -m bench verify --benchmark zh --data <data root> --audio                       # ... and every audio sample (slower)
```

Each `prepare.py` docstring says where to get the corpus, what the script reads and what it needs beyond
`requirements.txt` (AfriSpeech-Dialog needs `ffmpeg` on the path). Corpora that need an account or an agreement
first are listed in [`open-vn.md`](open-vn.md#access).

`verify` compares each leaf with the fingerprint pinned in the benchmark: number of utterances, total duration, a hash
of the references and, with `--audio`, a hash of the decoded 16-bit samples, so a mistake anywhere between the
download and the FLAC files shows up. Some corpora are resampled or decoded by libraries whose output can change by
a sample between versions (eight English corpora, and WenetSpeech's Opus audio in Mandarin; listed under
`audio_tool_dependent` in `benchmarks/<lang>.yaml`, with the versions the pinned data was built with); an audio
mismatch there is a warning, not an error.

## Run and score

```bash
python -m bench run   --benchmark zh --data <data root> --recipe recipes/paraformer-zh.yaml --out runs/paraformer-zh [--shard i/N]
python -m bench score --benchmark zh --data <data root> --preds runs/paraformer-zh
```

`score` writes `report.zh.json` (every leaf, component and group, plus the recipe and the recorded environment) and a
Markdown summary `report.zh.md` to the predictions directory.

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

## Adding a model

The adapters here are worked examples for four common runtimes, not a model zoo:

| adapter | recipes | runtime |
|---|---|---|
| `whisper` | `whisper-small.en`, `whisper-small` | `transformers` |
| `nemo` | `canary-180m-flash`, `parakeet-tdt_ctc-110m` | `nemo_toolkit[asr]` |
| `funasr` | `paraformer-zh`, `sensevoice-small` | `funasr` |
| `sherpa_onnx` | `xiaomi-zipformer-small-streaming-c64`, `sherpa-zipformer-small-ctc-zh-streaming`, `paraformer-zh-small-int8`; offline transducers use `mode: offline` | `sherpa-onnx` (GPU build for `provider: cuda`) |

A new model needs one adapter and one recipe. The adapter's constructor takes the recipe's `args`;
`transcribe(audios, sampling_rate, lang)` gets a list of mono float32 arrays at 16 kHz (recordings longer than the
recipe's `chunk_length_s` are already cut into chunks) and returns one raw transcript per array, in order.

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

## Scoring implementation

What is ours and what is taken from elsewhere:

| step | English (`bench/langs/en.py`) | Mandarin (`bench/langs/zh.py`) | source |
|---|---|---|---|
| bracket guard | unbalanced or > 10-word `(`/`[`/`<` spans: only the bracket is removed | same | ours (`bench/text.py`): the Whisper regexes would otherwise delete everything up to the next `)`, which on long-form can be hours of text |
| normalizer | Whisper `EnglishTextNormalizer` (spelling map, numbers to digits, fillers, punctuation) | Fun-ASR `whisper_mix_normalize`: Latin segments through Whisper's English/basic normalizer; Chinese segments TN (`cn_tn.py`, Zhiyang Zhou / Jiayu Du) then ITN (`format5res.py`, Mengze Chen), so `2024` and `二零二四` match; traditional -> simplified (`zhconv`) | [huggingface/open_asr_leaderboard](https://github.com/huggingface/open_asr_leaderboard) `normalizer/` (Apache-2.0; itself copied from [openai/whisper](https://github.com/openai/whisper), MIT), frozen at its 2025-09 state; [QwenAudio/Fun-ASR](https://github.com/QwenAudio/Fun-ASR) `tools/` (Apache-2.0) as of 2026-09-07. Copies in `bench/langs/vendor/` |
| tokens | words | NFKC, lower-case, punctuation dropped, every CJK character one token, every digit one token (the Fun-ASR pipeline splits digits), an English word one token | Chinese token step is ours (Fun-ASR's pipeline keeps punctuation) |
| alignment | kaldialign 0.12.0 `edit_distance(merge_compounds=True)`: `white paper` = `whitepaper` | plain Levenshtein (rapidfuzz), no compound merging | English: same as the Open ASR Leaderboard's `score_results`; Mandarin: character error rate (CER), English words in code-switched speech counted as one token each |
| rate | corpus-level: errors / reference tokens | same | |
| exclusions | utterances whose normalized reference is empty; audio < 50 ms | same | the empty-reference rule follows the leaderboard; the 50 ms rule is ours |

Deliberate differences from the current Open ASR Leaderboard code: its English normalizer gained a filler-word table,
`ok` -> `okay` and acronym/name tables in 2026-04 … 2026-07, which lower WER by about 0.4 on conversational sets; v1 of
both benchmarks keeps the 2025-09 normalizer. The leaderboard merges compounds for every language; here only English
does (Mandarin is scored per character anyway). No punctuation metrics.

Long-form English: compound merging is an O(N*M) dynamic programme (about 280 s for one Earnings-21 call). By default
long pairs are split at runs of >= 32 identical tokens and aligned piecewise. That can only over-count, and merging
compounds can only lower the count below the plain Levenshtein distance, so any piecewise result above the plain
distance is provably wrong and is recomputed exactly. `--exact` turns the shortcut off; on 73 units of a full English
run both give identical numbers (200 s vs 1,225 s).

Aggregation: component = mean of its leaves, group = mean of its components, global = mean of **all** components,
each rounded to 2 decimals before averaging further.
