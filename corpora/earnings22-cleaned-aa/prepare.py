"""Earnings22-Cleaned-AA -> leaf `earnings22-cleaned-aa/en/test` (6 whole earnings calls, long-form).

Sources (Apache-2.0 as published by Artificial Analysis; the original Earnings-22 transcripts are CC BY-SA 4.0):
* Hugging Face `ArtificialAnalysis/Earnings22-Cleaned-AA` at revision 5999936ee3d8d3cde160e3c65a8cc6ff5b7c5276:
  `earnings22_cleaned_aa_v1.jsonl` gives the hand-corrected whole-call `transcript`;
* Hugging Face `ArtificialAnalysis/Earnings22-Cleaned-AA-chunked` at revision 27f7d0056d593231974a752ce03c1e965da69b3f:
  `earnings22_cleaned_aa_chunked_v1.jsonl` + `audio/*.wav`, the 341 chunks (16 kHz mono) of the six calls.

Rules:
* one utterance per call; audio = its chunks concatenated in `chunk_index` order (they are contiguous, no gap or
  overlap, and add up to the full call), re-quantized to 16-bit through float32 (identical samples);
* reference = the call's `transcript` from the first repository, surrounding white space stripped;
* the call is decoded as long-form (the harness chunks it at silences), not along the published chunk boundaries,
  so numbers are not identical to the leaderboard's chunked column;
* id = the call id (e.g. 4483046, 4468919_trimmed).

Usage: python corpora/earnings22-cleaned-aa/prepare.py --transcripts <Earnings22-Cleaned-AA snapshot>
       --chunks <Earnings22-Cleaned-AA-chunked snapshot> --root <data root>
"""
import argparse
import collections
import glob
import io
import json
import os
import sys

import numpy as np
import soundfile as sf

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from bench.prep import SR, leaf_path, write_flac, write_manifest  # noqa: E402

N_CALLS = 6


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--transcripts", required=True); ap.add_argument("--chunks", required=True)
    ap.add_argument("--root", required=True); a = ap.parse_args()
    (pj,), (cj,) = glob.glob(os.path.join(a.transcripts, "*.jsonl")), glob.glob(os.path.join(a.chunks, "*.jsonl"))
    parent = {r["id"]: r for r in map(json.loads, filter(str.strip, open(pj, encoding="utf-8")))}
    by = collections.defaultdict(list)
    for r in map(json.loads, filter(str.strip, open(cj, encoding="utf-8"))):
        by[r["parent_id"]].append(r)
    leaf, rows = leaf_path(a.root, "earnings22-cleaned-aa/en/test"), []
    for pid in sorted(by):
        ch = sorted(by[pid], key=lambda r: r["chunk_index"])
        assert [r["chunk_index"] for r in ch] == list(range(len(ch))), pid
        pieces = []
        for r in ch:
            x, sr = sf.read(os.path.join(a.chunks, "audio", r["file_name"]), dtype="float32")
            assert sr == SR and x.ndim == 1, r["file_name"]
            assert abs(len(x) / sr - (float(r["chunk_end_seconds"]) - float(r["chunk_start_seconds"]))) < 0.05, r["file_name"]
            pieces.append(x)
        x = np.concatenate(pieces)
        buf = io.BytesIO(); sf.write(buf, np.clip(x, -1.0, 1.0), SR, format="WAV", subtype="PCM_16"); buf.seek(0)
        pcm, _ = sf.read(buf, dtype="int16")
        rel = f"audio/{pid}.flac"; write_flac(os.path.join(leaf, rel), pcm)
        rows.append({"id": pid, "audio_filepath": rel, "duration": len(pcm) / SR, "lang": "en",
                     "text": parent[pid]["transcript"].strip(), "n_chunks": len(ch)})
    write_manifest(leaf, rows, N_CALLS)


if __name__ == "__main__":
    main()
