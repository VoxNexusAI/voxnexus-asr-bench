# Vendored normalizers

Copied verbatim; do not edit except where listed. Upgrading any of these changes scores and needs a new benchmark version.
Each directory keeps the upstream license text (`LICENSE`; `whisper_en/` also `LICENSE.openai-whisper`); see `NOTICE` at the repository root.

| dir | upstream | pinned at | local changes |
|---|---|---|---|
| `whisper_en/` | `normalizer/normalizer.py` + `english_abbreviations.py` of [huggingface/open_asr_leaderboard](https://github.com/huggingface/open_asr_leaderboard) (Whisper `EnglishTextNormalizer`, Apache-2.0) | upstream state of 2025-09 (fork points `0402d4b` / `6a3e6d4`) | none |
| `funasr/` | `tools/whisper_mix_normalize.py`, `cn_tn.py`, `format5res.py` of [QwenAudio/Fun-ASR](https://github.com/QwenAudio/Fun-ASR) | main as of 2026-09-07 | `pyopenjtalk` (Japanese g2p only) removed; `whisper_normalizer` import pointed at `../whisper_en`; package-relative imports; added `normalize_line()`, a string-in/string-out copy of the per-line loop of `normalize_text` (all in `whisper_mix_normalize.py`, listed at its top; `cn_tn.py` and `format5res.py` unmodified) |

The English normalizer is intentionally **not** the upstream leaderboard's current version: upstream later added a filler-word table and
acronym/name tables (2026-04 … 2026-07), which lowers WER by about 0.4 on conversational sets. v1 of both benchmarks uses the 2025-09 state.
