# Results on Open VN v1

Error rates (%), lower is better: the benchmark score (macro average over all components) and the mean of each
scenario group. Rows marked **VoxNexus-ASR** are from the technical report; the other rows were produced with the
recipes in [`recipes/`](../recipes) and this harness. The technical report covers 38 Mandarin and 77 English model
configurations.

## Open VN Mandarin (MER)

| Model | Params | Mode | **MER** | Read | Conversation | Accent | Domain-specific | Code-switching | Child & senior |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| **VoxNexus-ASR-zh-28M-v1** | 25.8M | offline | **11.35** | 5.42 | 15.16 | 9.81 | 6.37 | 8.79 | 13.53 |
| **VoxNexus-ASR-zh-28M-v1** | 25.8M | streaming 0.96 s | **12.76** | 6.32 | 17.01 | 10.73 | 7.33 | 9.75 | 15.20 |
| `paraformer-zh` | 220M | offline | 11.16 | 3.66 | 15.86 | 9.35 | 4.55 | 9.60 | 12.72 |
| `sensevoice-small` | 234M | offline | 11.55 | 4.30 | 16.25 | 9.49 | 5.38 | 9.37 | 13.23 |
| `paraformer-zh-small-int8` | ≈80M | offline | 13.68 | 5.57 | 18.63 | 11.04 | 6.80 | 12.68 | 15.02 |
| `xiaomi-zipformer-small-streaming-c64` | 35M | streaming 1.28 s | 16.39 | 7.29 | 21.97 | 14.55 | 9.05 | 12.37 | 20.17 |
| `sherpa-zipformer-small-ctc-zh-streaming` | ≈23M | streaming 0.64 s | 24.38 | 9.11 | 29.78 | 21.13 | 12.01 | 27.25 | 31.70 |
| `whisper-small` | 244M | offline | 34.49 | 11.45 | 40.83 | 33.01 | 16.32 | 41.14 | 46.58 |

## Open VN English (WER)

| Model | Params | Mode | **WER** | Read | Conversation | Accent | Domain-specific | Leaderboard-aligned |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| **VoxNexus-ASR-en-24M-v1** | 23.5M | offline | **11.81** | 5.74 | 16.21 | 14.27 | 10.69 | 8.25 |
| **VoxNexus-ASR-en-24M-v1** | 23.5M | streaming 0.96 s | **13.09** | 6.76 | 17.75 | 16.48 | 11.13 | 9.18 |
| `canary-180m-flash` | 182M | offline | 12.72 | 3.27 | 19.44 | 14.90 | 11.96 | 7.96 |
| `parakeet-tdt_ctc-110m` | 114M | offline | 13.16 | 4.10 | 19.62 | 15.71 | 12.03 | 8.48 |
| `sensevoice-small` | 234M | offline | 14.27 | 5.37 | 18.95 | 18.19 | 15.74 | 9.07 |
| `whisper-small.en` | 244M | offline | 15.34 | 4.94 | 22.45 | 18.54 | 14.63 | 9.79 |
| `xiaomi-zipformer-small-streaming-c64` | 35M | streaming 1.28 s | 22.59 | 12.44 | 27.21 | 29.95 | 24.55 | 15.29 |

The Mandarin numbers in the technical report were computed on a snapshot that differs from v1 in 18 SpeechIO
utterances, which moves the Mandarin macro average by about 0.001.

## How the recipe rows were produced

Model files at the revision in each recipe's `source`, the recipe's chunk length and batch size, 16-32 shards over
8 NVIDIA L20 GPUs. One container per runtime (Python 3.11 unless noted):

| recipes | packages |
|---|---|
| `canary-180m-flash`, `parakeet-tdt_ctc-110m` | Python 3.12, nemo_toolkit 2.6.0rc0, torch 2.9.0 (NVIDIA NGC build, CUDA 13.0), transformers 4.57.3, lhotse 1.32.1 |
| `whisper-small.en`, `whisper-small` | torch 2.13.0 (CUDA 13.0), transformers 4.57.6 |
| `paraformer-zh`, `sensevoice-small` | funasr 1.4.16, torch 2.11.0 (CUDA 13.0) |
| `xiaomi-zipformer-small-streaming-c64`, `sherpa-zipformer-small-ctc-zh-streaming`, `paraformer-zh-small-int8` | sherpa-onnx 1.13.4 GPU build with a patched memory arena (allocation only; the official 1.13.4 GPU wheel is expected to give the same transcripts, not checked on GPU) |

## What to expect when you rerun

Batched GPU inference is not bit-exact, so a different number of shards, batch composition, GPU or package version
moves a leaf by a few tenths at most and the global score by a few hundredths. Measured here: two independent runs
of each recipe (another harness and this one, same containers, different sharding) differ by at most 0.04 globally,
0.14 in a group and 0.38 in a leaf (a small ICNALE region). A larger gap usually means different data (run
`verify --audio`), a different model revision, or a different recipe.
