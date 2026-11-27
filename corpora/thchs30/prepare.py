"""THCHS-30 test -> leaf `thchs30/zh/test`.

Source: OpenSLR SLR18 (https://www.openslr.org/18/), `data_thchs30.tgz` (6,453,425,169 bytes; Apache-2.0), unpacked
to `data_thchs30/{train,dev,test,data,...}`. `test/<id>.wav` are the test recordings; their transcripts are the
first line of `data/<id>.wav.trn` (the `.trn` files under `test/` only point there).

Rules (the lhotse `thchs_30` recipe's text handling):
* one utterance per `test/*.wav` that has a transcript (2,495), whole file, 16 kHz mono 16-bit;
* reference = first line of `data/<id>.wav.trn` with the stray `" l ="` removed (12 files), upper-cased, and the
  word-segmentation spaces removed;
* id = the file stem (e.g. D7_833).

Usage: python corpora/thchs30/prepare.py --src <unpacked data_thchs30 dir> --root <data root>
"""
import argparse
import glob
import os
import sys

import soundfile as sf

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from bench.prep import SR, leaf_path, write_flac, write_manifest  # noqa: E402

N_TEST = 2495


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--src", required=True); ap.add_argument("--root", required=True)
    a = ap.parse_args()
    leaf, rows = leaf_path(a.root, "thchs30/zh/test"), []
    for wav in sorted(glob.glob(os.path.join(a.src, "test", "*.wav"))):
        uid = os.path.basename(wav)[:-4]
        trn = os.path.join(a.src, "data", uid + ".wav.trn")
        if not os.path.isfile(trn):
            continue
        first = open(trn, encoding="utf-8").readline()
        text = first.replace(" l =", "").upper().strip().replace(" ", "")
        pcm, sr = sf.read(wav, dtype="int16"); assert sr == SR and pcm.ndim == 1, uid
        rel = f"audio/{uid}.flac"; write_flac(os.path.join(leaf, rel), pcm)
        rows.append({"id": uid, "audio_filepath": rel, "duration": len(pcm) / SR, "text": text, "lang": "zh"})
    write_manifest(leaf, rows, N_TEST)


if __name__ == "__main__":
    main()
