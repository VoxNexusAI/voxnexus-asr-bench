"""FLEURS test -> leaves `fleurs/en/test` (config en_us) and `fleurs/zh/test` (config cmn_hans_cn).

Source: Hugging Face `google/fleurs` at revision 70bb2e84b976b7e960aa89f1c648e09c59f894dd (CC BY 4.0), files
`data/<config>/test.tsv` and `data/<config>/audio/test.tar.gz`; read as published, no need to unpack.

Rules:
* one utterance per tsv row (read FLoRes sentences, whole file); rows whose audio is missing, shorter than
  50 ms, or whose transcription is empty would not be used (there are none in en_us / cmn_hans_cn test);
* reference = the `transcription` column (Google's normalized form: lower-case, no punctuation, bracket symbols
  removed but their content kept; readers do read the bracketed words), not `raw_transcription`;
* audio = the 32-bit float source clipped to [-1, 1] and quantized to 16-bit PCM;
* id = `<lang>_<sentence id>_<wav stem>` (readings of the same sentence share the sentence id).

Usage: python corpora/fleurs/prepare.py --src <snapshot dir with data/<config>/> --root <data root> [--langs en zh]
"""
import argparse
import io
import os
import sys
import tarfile

import numpy as np
import soundfile as sf

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from bench.prep import SR, leaf_path, write_flac, write_manifest  # noqa: E402

CONFIGS = {"en": "en_us", "zh": "cmn_hans_cn"}
MIN_DUR = 0.05


def build(src, root, lang):
    cfg = CONFIGS[lang]
    rows_tsv = []
    for ln in open(os.path.join(src, "data", cfg, "test.tsv"), encoding="utf-8"):
        f = ln.rstrip("\n").split("\t")
        assert len(f) == 7, ln[:80]
        rows_tsv.append({"sid": int(f[0]), "file": f[1], "raw": f[2], "text": f[3], "gender": f[6]})
    wavs = {}
    with tarfile.open(os.path.join(src, "data", cfg, "audio", "test.tar.gz")) as tf:
        for m in tf:
            if m.isfile() and m.name.endswith(".wav"):
                wavs[os.path.basename(m.name)] = tf.extractfile(m).read()
    leaf, rows = leaf_path(root, f"fleurs/{lang}/test"), []
    for r in rows_tsv:
        if r["file"] not in wavs or not r["text"].strip():
            continue
        x, sr = sf.read(io.BytesIO(wavs[r["file"]]), dtype="float32", always_2d=True)
        assert sr == SR and x.shape[1] == 1, r["file"]
        x = x[:, 0]
        if len(x) < MIN_DUR * SR:
            continue
        buf = io.BytesIO(); sf.write(buf, np.clip(x, -1.0, 1.0), SR, format="WAV", subtype="PCM_16"); buf.seek(0)
        pcm, _ = sf.read(buf, dtype="int16")
        rid = f"{lang}_{r['sid']}_{os.path.splitext(r['file'])[0]}"
        rel = f"audio/{rid}.flac"; write_flac(os.path.join(leaf, rel), pcm)
        rows.append({"id": rid, "audio_filepath": rel, "duration": len(pcm) / SR, "text": r["text"], "lang": lang,
                     "raw_text": r["raw"], "gender": r["gender"]})
    write_manifest(leaf, rows)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--src", required=True); ap.add_argument("--root", required=True)
    ap.add_argument("--langs", nargs="*", default=list(CONFIGS)); a = ap.parse_args()
    for lang in a.langs:
        build(a.src, a.root, lang)


if __name__ == "__main__":
    main()
