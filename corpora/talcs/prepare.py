"""TALCS test -> leaf `talcs/zh/test`.

Source: TAL_CSASR (Mandarin-English code-switching lessons from TAL Education; https://ai.100tal.com/dataset),
mirrored on Hugging Face as `csukuangfj/tal_csasr` at revision 6b9557b6da11a4d92040003a95d5c862918e4eb9:
22 parts `TAL_CSASR.tar.partaa ... partav` (63 GB, train + dev + test). The parts are read in order as one
stream and only `test_set` is extracted; no need to join or unpack them first. As of 2026-11 the Hugging Face mirror is no
longer public: request the data from TAL (the dataset page above) and point `--src` at the parts; `verify --audio` then
confirms that the result is identical.
License: terms of use on TAL's dataset page (the Hugging Face mirror states none).

Rules:
* one utterance per test wav (15,000), whole file, 16 kHz mono 16-bit;
* reference = the line of `test_set/label.txt` for that file, everything after the first white space, unchanged;
* id = the file stem.

Usage: python corpora/talcs/prepare.py --src <dir with TAL_CSASR.tar.part??> --root <data root>
"""
import argparse
import glob
import io
import os
import sys
import tarfile

import soundfile as sf

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from bench.prep import SR, leaf_path, write_flac, write_manifest  # noqa: E402

N_PARTS, N_TEST = 22, 15000


class JoinedParts:
    """The split archive as one forward-only file object."""

    def __init__(self, paths):
        self._paths, self._cur = iter(paths), None

    def read(self, size=-1):
        if size < 0:
            raise ValueError("bounded reads only")
        out = []
        while size:
            if self._cur is None:
                try:
                    self._cur = open(next(self._paths), "rb")
                except StopIteration:
                    break
            data = self._cur.read(size)
            if not data:
                self._cur.close(); self._cur = None
                continue
            out.append(data); size -= len(data)
        return b"".join(out)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--src", required=True); ap.add_argument("--root", required=True)
    a = ap.parse_args()
    parts = sorted(glob.glob(os.path.join(a.src, "TAL_CSASR.tar.part??")))
    assert len(parts) == N_PARTS, len(parts)
    labels, wavs = None, {}
    with tarfile.open(fileobj=JoinedParts(parts), mode="r|") as tf:
        for m in tf:
            f = m.name.split("/")
            if not m.isfile() or len(f) < 3 or f[1] != "test_set":
                continue
            if f[-1] == "label.txt":
                labels = {}
                for line in tf.extractfile(m).read().decode("utf-8-sig").splitlines():
                    stem, text = line.split(maxsplit=1)
                    assert stem not in labels and text.strip(), stem
                    labels[stem] = text
            elif m.name.lower().endswith(".wav"):
                wavs[os.path.splitext(f[-1])[0]] = tf.extractfile(m).read()
    assert labels is not None and set(labels) == set(wavs) and len(wavs) == N_TEST, (len(labels or {}), len(wavs))
    leaf, rows = leaf_path(a.root, "talcs/zh/test"), []
    for stem in sorted(wavs):
        pcm, sr = sf.read(io.BytesIO(wavs[stem]), dtype="int16"); assert sr == SR and pcm.ndim == 1, stem
        rel = f"audio/{stem}.flac"; write_flac(os.path.join(leaf, rel), pcm)
        rows.append({"id": stem, "audio_filepath": rel, "duration": len(pcm) / SR, "text": labels[stem], "lang": "zh"})
    write_manifest(leaf, rows, N_TEST)


if __name__ == "__main__":
    main()
