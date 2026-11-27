"""SeniorTalk test -> leaf `seniortalk/zh/test`.

Source: Hugging Face `BAAI/SeniorTalk` at revision d1ddfa691c4b9f434a5e6abb5103e68e1c7280cb (gated), files
`dialogue_data/test-0000{0,1,2}-of-00003.parquet`: 10 conversations of speakers aged 75+, each row one whole
recording (2 channels) plus its time-stamped transcript (`start<TAB>end<TAB>speaker<TAB>gender<TAB>region<TAB>accent<TAB>text`).
License: CC BY-NC-SA 4.0 (dataset card; non-commercial).

Rules (the publisher's own sentence-set rules applied to the test conversations):
* one utterance per transcript line, cut at the line's start/end: samples [round(start*16000), round(end*16000))
  of channel 0 (both channels carry the same talk; on the iPhone recordings they are sample-identical);
* not used: lines whose speaker is `-` (noise / silence), lines containing `[+]` (overlap) or any other square
  bracket (incl. two lines with a stray `]`), the one line without `[+]` that writes the other speaker's
  interjection in parentheses, lines with no word characters, and segments shorter than 0.1 s. 6,040 utterances;
* reference = the line text unchanged; one line separates speaker and gender with a space instead of a tab and
  is split on white space;
* id = `S<session>_<speaker>_<start/16, 7 digits>_<end/16, 7 digits>` (start/end in samples; session = the
  file stem before the first `-`, with `&` replaced by `_`).

Usage: python corpora/seniortalk/prepare.py --src <dir with the test parquets> --root <data root>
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

MIN_DUR = 0.1
N_TEST = 6040


def main():
    import pyarrow.parquet as pq
    ap = argparse.ArgumentParser(); ap.add_argument("--src", required=True); ap.add_argument("--root", required=True)
    a = ap.parse_args()
    recs = [r for f in sorted(glob.glob(os.path.join(a.src, "test-*.parquet"))) for r in pq.read_table(f).to_pylist()]
    assert len(recs) == 10, len(recs)
    leaf, rows = leaf_path(a.root, "seniortalk/zh/test"), []
    for r in sorted(recs, key=lambda r: r["path"]["path"]):
        stem = os.path.splitext(r["path"]["path"])[0]
        x, sr = sf.read(io.BytesIO(r["path"]["bytes"]), dtype="int16", always_2d=True)
        assert sr == SR and x.shape[1] == 2, (stem, sr, x.shape)
        x = x[:, 0]
        sess = "S" + stem.split("-")[0].replace("&", "_")
        for ln in r["text"].strip().split("\n"):
            if not ln.strip():
                continue
            p = ln.split("\t")
            if len(p) == 6 and len(p[2].split()) == 2:
                p = p[:2] + p[2].split() + p[3:]
            assert len(p) == 7, (stem, ln)
            s, e, spk, t = float(p[0]), float(p[1]), p[2], p[6]
            if spk == "-" or "[+]" in t or re.search(r"[\[\]]", t.replace("[+]", "")) or re.search(r"[（）()]", t):
                continue
            if not re.sub(r"\[[^\]]*\]|[\W_]+", "", t):
                continue
            i0, i1 = int(round(s * SR)), int(round(e * SR))
            seg = x[i0:i1]
            if len(seg) < MIN_DUR * SR:
                continue
            rid = f"{sess}_{spk}_{i0 // 16:07d}_{i1 // 16:07d}"
            rel = f"audio/{rid}.flac"; write_flac(os.path.join(leaf, rel), seg.copy())
            rows.append({"id": rid, "audio_filepath": rel, "duration": len(seg) / SR, "text": t, "lang": "zh",
                         "speaker": spk, "gender": p[3], "region": p[4], "accent": p[5], "recording": stem,
                         "offset": round(s, 3)})
    write_manifest(leaf, rows, N_TEST)


if __name__ == "__main__":
    main()
