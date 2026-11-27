"""GigaSpeechBench -> leaves `gigaspeechbench/en/test/locale/<x>` (6), `gigaspeechbench/en/test/domain/<x>` (12)
and `gigaspeechbench/zh/test/domain/<x>` (12).

Source: Hugging Face `speechcolab/GigaSpeechBench` at revision 680d3057641b7507a1ef14974407c7b0a7964e64 (no license
stated). Per test set code there is `<module>/data/<CODE>/{metadata.json, audio.tar.gz}`; this script reads them as
published, no need to unpack. Used here:
* English accents (module CH-EN-Dialects): CHN-EN IND-EN JPN-EN PHL-EN SCT-EN SGP-EN -> en/test/locale/<chn|ind|...>
* domains (module Vertical-Domain): AGR AIT ART BIO ECM ENG ENT FIN HUM LAW MED MIL, `-EN` -> en/test/domain/<x>,
  `-CH` -> zh/test/domain/<x>

Rules (the official segment-level protocol):
* one utterance per official segment (begin/end from metadata.json) with duration > 0.5 s (the official
  `filter_duration.py`);
* reference = segment text with the annotation marks removed: `[...]` (paralinguistic: laugh, breath, ...),
  `<...>`, `(...)` / `（...）` of at most 30 characters, and the filler prefix `#` (the filler word itself is kept);
  white space collapsed. Segments left with no word character are not used;
* audio = samples [round(begin*16000), round(end*16000)) of the recording, re-quantized to 16-bit through float32
  (identical to the source samples); segments shorter than 50 ms after cutting are not used;
* id = the official `sid` (`CODE#aid#begin#end`), the key of the official result files.

Usage: python corpora/gigaspeechbench/prepare.py --src <snapshot dir with CH-EN-Dialects/ and Vertical-Domain/> --root <data root>
"""
import argparse
import io
import json
import os
import re
import sys
import tarfile

import numpy as np
import soundfile as sf

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from bench.prep import SR, leaf_path, write_flac, write_manifest  # noqa: E402

MIN_DUR = 0.5
DOMAINS = "AGR AIT ART BIO ECM ENG ENT FIN HUM LAW MED MIL".split()
CODES = ([("CH-EN-Dialects", f"{c}-EN", f"gigaspeechbench/en/test/locale/{c.lower()}") for c in "CHN IND JPN PHL SCT SGP".split()]
         + [("Vertical-Domain", f"{d}-EN", f"gigaspeechbench/en/test/domain/{d.lower()}") for d in DOMAINS]
         + [("Vertical-Domain", f"{d}-CH", f"gigaspeechbench/zh/test/domain/{d.lower()}") for d in DOMAINS])
TAGS = re.compile(r"\[[^\]]*\]|<[^>]*>|\([^)]{0,30}\)|（[^）]{0,30}）")


def strip_tags(t):
    return re.sub(r"\s+", " ", TAGS.sub(" ", t).replace("#", " ")).strip()


def build(src, root, module, code, leaf_id):
    d = os.path.join(src, module, "data", code)
    audios = json.load(open(os.path.join(d, "metadata.json"), encoding="utf-8"))["audios"]
    wavs = {}
    with tarfile.open(os.path.join(d, "audio.tar.gz"), "r|gz") as tf:
        for m in tf:
            if m.isfile() and m.name.endswith(".wav"):
                wavs[os.path.basename(m.name)[:-4]] = tf.extractfile(m).read()
    leaf, rows, lang = leaf_path(root, leaf_id), [], leaf_id.split("/")[1]
    for au in audios:
        x, sr = sf.read(io.BytesIO(wavs[au["aid"]]), dtype="float32")
        assert sr == SR, (code, au["aid"], sr)          # all sets used here are 16 kHz
        x = x if x.ndim == 1 else x.mean(1)
        for s in au["segments"]:
            b, e = float(s["begin_time"]), float(s["end_time"])
            text = strip_tags(s["text"])
            if e - b <= MIN_DUR or not re.search(r"\w", text):
                continue
            clip = x[int(round(b * SR)):int(round(e * SR))]
            if clip.size < int(0.05 * SR):
                continue
            buf = io.BytesIO(); sf.write(buf, np.clip(clip, -1.0, 1.0), SR, format="WAV", subtype="PCM_16"); buf.seek(0)
            pcm, _ = sf.read(buf, dtype="int16")
            name = s["sid"].replace("#", "_")
            rel = f"audio/{name}.flac"; write_flac(os.path.join(leaf, rel), pcm)
            rows.append({"id": s["sid"], "audio_filepath": rel, "duration": len(pcm) / SR, "text": text, "lang": lang,
                         "code": code, "aid": au["aid"], "begin": round(b, 3), "end": round(e, 3),
                         "speaker": s.get("speaker", ""), "text_raw": s["text"]})
    write_manifest(leaf, rows)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--src", required=True); ap.add_argument("--root", required=True)
    ap.add_argument("--codes", nargs="*", help="only these codes (default: all 30)")
    a = ap.parse_args()
    for module, code, leaf_id in CODES:
        if not a.codes or code in a.codes:
            build(a.src, a.root, module, code, leaf_id)


if __name__ == "__main__":
    main()
