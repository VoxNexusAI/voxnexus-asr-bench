"""Svarah -> leaf `svarah/en/test`.

Source: Hugging Face `ai4bharat/Svarah` at revision ebbf7777fe771490696a3f7b007097606fa8c924 (CC BY 4.0; gated: accept the
conditions on the dataset page first), files `data/test-0000{0,1,2}-of-00003.parquet`; Indian-accented
English (read and spontaneous) from 117 speakers across 65 districts.

Rules:
* one utterance per row (6,656), audio as published (16 kHz mono 16-bit), nothing removed;
* reference = `text`, with one deterministic fix: a missing space after a comma, semicolon or colon between two
  letters is inserted (`age,like` -> `age, like`; 5 rows; digits like `3,000` are untouched);
* id = the audio file stem (e.g. 281474976879627_f1171_chunk_0).

Usage: python corpora/svarah/prepare.py --src <dir with the test parquets> --root <data root>
"""
import argparse
import glob
import io
import os
import re
import sys

import soundfile as sf

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from bench.prep import SR, leaf_path, write_flac, write_manifest  # noqa: E402

PUNCT_NOSPACE = re.compile(r"([A-Za-z])([,;:])([A-Za-z])")
META = ("gender", "age-group", "primary_language", "native_place_state", "native_place_district")
N_TEST = 6656


def main():
    import pyarrow.parquet as pq
    ap = argparse.ArgumentParser(); ap.add_argument("--src", required=True); ap.add_argument("--root", required=True)
    a = ap.parse_args()
    leaf, rows = leaf_path(a.root, "svarah/en/test"), []
    for f in sorted(glob.glob(os.path.join(a.src, "test-*.parquet"))):
        for r in pq.read_table(f).to_pylist():
            uid = r["audio_filepath"]["path"][:-4]
            pcm, sr = sf.read(io.BytesIO(r["audio_filepath"]["bytes"]), dtype="int16")
            assert sr == SR and pcm.ndim == 1, uid
            rel = f"audio/{uid}.flac"; write_flac(os.path.join(leaf, rel), pcm)
            rows.append({"id": uid, "audio_filepath": rel, "duration": len(pcm) / SR, "lang": "en",
                         "text": PUNCT_NOSPACE.sub(r"\1\2 \3", r["text"] or ""), **{k: r.get(k) for k in META}})
    write_manifest(leaf, rows, N_TEST)


if __name__ == "__main__":
    main()
