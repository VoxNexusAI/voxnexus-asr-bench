"""Earnings-21 (Open ASR Leaderboard long-form) -> leaf `asr-leaderboard-longform/en/earnings21` (44 whole calls).

Source: Hugging Face `hf-audio/asr-leaderboard-longform` at revision d6797370d3189c618e722721ab5b6c9be78c022c,
files `earnings21/test-000NN-of-00010.parquet` (16 kHz mono WAV per call; Earnings-21 transcripts CC BY-SA 4.0).

Rules:
* one utterance per call, audio as published; reference = `text`, unchanged;
* id = the audio file stem (the call id, e.g. 4320211).

Usage: python corpora/asr-leaderboard-longform/prepare.py --src <dir with earnings21/> --root <data root>
"""
import argparse
import glob
import io
import os
import sys

import soundfile as sf

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from bench.prep import SR, leaf_path, write_flac, write_manifest  # noqa: E402


def main():
    import pyarrow.parquet as pq
    ap = argparse.ArgumentParser(); ap.add_argument("--src", required=True); ap.add_argument("--root", required=True)
    a = ap.parse_args()
    leaf, rows = leaf_path(a.root, "asr-leaderboard-longform/en/earnings21"), []
    for f in sorted(glob.glob(os.path.join(a.src, "earnings21", "test-*.parquet"))):
        for batch in pq.ParquetFile(f).iter_batches(batch_size=1, columns=["audio", "text", "company_name"]):
            r = batch.to_pylist()[0]
            pcm, sr = sf.read(io.BytesIO(r["audio"]["bytes"]), dtype="int16")
            assert sr == SR and pcm.ndim == 1, r["audio"]["path"]
            rid = os.path.splitext(r["audio"]["path"])[0]
            rel = f"audio/{rid}.flac"; write_flac(os.path.join(leaf, rel), pcm)
            rows.append({"id": rid, "audio_filepath": rel, "duration": len(pcm) / SR, "text": r["text"], "lang": "en",
                         "company": r.get("company_name")})
    write_manifest(leaf, rows)


if __name__ == "__main__":
    main()
