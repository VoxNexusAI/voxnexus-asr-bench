"""NPTEL2020 Pure Set -> leaf `nptel2020/en/test/pure`.

Source: AI4Bharat NPTEL2020 Indian English speech (https://github.com/AI4Bharat/NPTEL2020-Indian-English-Speech-Dataset),
GitHub release v0.1 asset `nptel-pure-set.tar.gz` (the 1,000 manually corrected lecture segments; CC BY-SA 4.0).
Unpacked it is `nptel-pure/{wav,corrected_txt,original_txt,metadata}/`.

Rules:
* one utterance per wav, whole file (16 kHz mono 16-bit);
* reference = `corrected_txt/<id>.txt` (the human-corrected transcript), surrounding white space stripped, unchanged;
* not used: the 2 segments whose corrected transcript is empty (the annotators cleared subtitles that did not
  match the audio) and audio shorter than 0.1 s (none). 998 utterances;
* id = the file stem.

Usage: python corpora/nptel2020/prepare.py --src <unpacked nptel-pure dir> --root <data root>
"""
import argparse
import os
import sys

import soundfile as sf

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from bench.prep import SR, leaf_path, write_flac, write_manifest  # noqa: E402

MIN_DUR = 0.1
N_KEPT = 998


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--src", required=True); ap.add_argument("--root", required=True)
    a = ap.parse_args()
    leaf, rows = leaf_path(a.root, "nptel2020/en/test/pure"), []
    for f in sorted(os.listdir(os.path.join(a.src, "wav"))):
        if not f.endswith(".wav"):
            continue
        uid = f[:-4]
        text = open(os.path.join(a.src, "corrected_txt", uid + ".txt"), encoding="utf-8", errors="replace").read().strip()
        pcm, sr = sf.read(os.path.join(a.src, "wav", f), dtype="int16"); assert sr == SR and pcm.ndim == 1, uid
        if not text or len(pcm) / SR < MIN_DUR:
            continue
        rel = f"audio/{uid}.flac"; write_flac(os.path.join(leaf, rel), pcm)
        rows.append({"id": uid, "audio_filepath": rel, "duration": len(pcm) / SR, "text": text, "lang": "en"})
    write_manifest(leaf, rows, N_KEPT)


if __name__ == "__main__":
    main()
