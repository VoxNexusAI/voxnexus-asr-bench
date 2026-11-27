"""AISHELL-1 test -> leaf `aishell1/zh/test`.

Source: OpenSLR SLR33 (https://www.openslr.org/33/), `data_aishell.tgz`, Apache-2.0. Read directly, no need to
unpack (inside, `wav/` holds one tar.gz per speaker; test = S0764-S0770 and S0901-S0916).

Rules (the lhotse `aishell` recipe's text handling):
* one utterance per test wav that has a line in `aishell_transcript_v0.8.txt` (7,176), whole file;
* reference = the transcript words, full-width a b c k t -> ASCII, upper-cased, spaces removed;
* id = the official utterance id (e.g. BAC009S0764W0121).

Usage: python corpora/aishell1/prepare.py --src <data_aishell.tgz> --root <data root>
"""
import argparse
import io
import os
import sys
import tarfile

import soundfile as sf

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from bench.prep import SR, leaf_path, write_flac, write_manifest  # noqa: E402

N_TEST = 7176
FULLWIDTH = str.maketrans({"ａ": "a", "ｂ": "b", "ｃ": "c", "ｋ": "k", "ｔ": "t"})


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--src", required=True); ap.add_argument("--root", required=True)
    a = ap.parse_args()
    trans, wavs = None, {}
    with tarfile.open(a.src, "r|gz") as tf:          # streamed: the transcript comes after the audio
        for m in tf:
            if m.name.endswith("aishell_transcript_v0.8.txt"):
                trans = {}
                for line in tf.extractfile(m).read().decode("utf-8").splitlines():
                    p = line.split()
                    if p:
                        trans[p[0]] = " ".join(p[1:])
            elif m.name.startswith("data_aishell/wav/") and m.name.endswith(".tar.gz"):
                with tarfile.open(fileobj=tf.extractfile(m), mode="r:gz") as inner:
                    for im in inner:
                        if im.isfile() and im.name.startswith("test/") and im.name.endswith(".wav"):
                            wavs[os.path.basename(im.name)[:-4]] = (im.name.split("/")[1], inner.extractfile(im).read())
    assert trans is not None, "aishell_transcript_v0.8.txt not found in the archive"
    leaf, rows = leaf_path(a.root, "aishell1/zh/test"), []
    for uid, (spk, raw) in sorted(wavs.items()):
        if uid not in trans:                         # a few archive wavs have no transcript
            continue
        x, sr = sf.read(io.BytesIO(raw), dtype="int16"); assert sr == SR and x.ndim == 1, uid
        rel = f"audio/{uid}.flac"; write_flac(os.path.join(leaf, rel), x)
        rows.append({"id": uid, "audio_filepath": rel, "duration": len(x) / SR, "lang": "zh", "speaker": spk,
                     "text": trans[uid].translate(FULLWIDTH).upper().strip().replace(" ", "")})
    write_manifest(leaf, rows, N_TEST)


if __name__ == "__main__":
    main()
