"""AMI meeting corpus test -> leaves `ami/en/test/ihm` (each speaker's headset) and `ami/en/test/sdm` (Array1-01).

Source: Hugging Face `edinburghcstr/ami` at revision 46f28f2503e2ec48f8867a84eef356c70476beab (CC BY 4.0), the
segmented configs `ihm/test-*.parquet` and `sdm/test-*.parquet` (official manual segments, already cut).

Rules:
* one utterance per official segment present in both the ihm and the sdm config, paired on
  (meeting, speaker, start, end) from `audio_id` (`AMI_<meeting>_<mic>_<speaker>_<start>_<end>`); all of them,
  no filtering by overlap or duration;
* not used (in both views): segments with empty text, and segments with less than 0.1 s of audio in either view;
* reference = the ihm row's `text`, unchanged;
* audio = the published segment as float32 (channels averaged if any), clipped and written as 16-bit;
* id = `<meeting>_<speaker>_<start>_<end>` (same id in both views).

Usage: python corpora/ami/prepare.py --src <snapshot dir with ihm/ and sdm/> --root <data root>
"""
import argparse
import glob
import io
import os
import re
import sys

import numpy as np
import soundfile as sf

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from bench.prep import SR, leaf_path, write_flac, write_manifest  # noqa: E402

AID = re.compile(r"^AMI_(?P<m>[^_]+)_(?P<mic>[^_]+)_(?P<spk>[^_]+)_(?P<s>\d+)_(?P<e>\d+)$")
VIEWS = ("ihm", "sdm")


def pcm16(raw):
    x, sr = sf.read(io.BytesIO(raw), dtype="float32", always_2d=True)
    assert sr == SR, sr
    if x.shape[1] != 1:
        x = x.mean(axis=1, keepdims=True)
    buf = io.BytesIO(); sf.write(buf, np.clip(x, -1, 1), SR, format="FLAC", subtype="PCM_16"); buf.seek(0)
    return sf.read(buf, dtype="int16")[0]


def main():
    import pyarrow.parquet as pq
    ap = argparse.ArgumentParser(); ap.add_argument("--src", required=True); ap.add_argument("--root", required=True)
    a = ap.parse_args()
    recs = {}
    for v in VIEWS:
        recs[v] = {}
        for f in sorted(glob.glob(os.path.join(a.src, v, "test-*.parquet"))):
            for r in pq.read_table(f, columns=["audio_id", "begin_time", "end_time", "text", "audio"]).to_pylist():
                g = AID.match(r["audio_id"])
                recs[v][(g["m"], g["spk"], g["s"], g["e"])] = r
    rows = {v: [] for v in VIEWS}
    for k in sorted(set(recs["ihm"]) & set(recs["sdm"])):
        text = recs["ihm"][k]["text"]
        if not (text or "").strip():
            continue
        audio = {v: pcm16(recs[v][k]["audio"]["bytes"]) for v in VIEWS}
        if any(len(x) < 0.1 * SR for x in audio.values()):
            continue
        rid = "_".join(k)
        for v in VIEWS:
            rel = f"audio/{rid}.flac"; write_flac(os.path.join(leaf_path(a.root, f"ami/en/test/{v}"), rel), audio[v])
            rows[v].append({"id": rid, "audio_filepath": rel, "duration": len(audio[v]) / SR, "text": text, "lang": "en",
                            "meeting": k[0], "speaker": k[1], "start": round(recs["ihm"][k]["begin_time"], 3),
                            "end": round(recs["ihm"][k]["end_time"], 3)})
    assert len(rows["ihm"]) == len(rows["sdm"])
    for v in VIEWS:
        write_manifest(leaf_path(a.root, f"ami/en/test/{v}"), rows[v])


if __name__ == "__main__":
    main()
