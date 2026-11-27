"""Mandarin Heavy Accent Conversational Speech Corpus -> leaf `mandarin-heavy-accent/zh/test`.

Source: MagicHub (https://magichub.com/datasets/mandarin-heavy-accent-conversational-speech-corpus/), the single
zip `Mandarin_Heavy_Accent_Conversational_Speech_Corpus.zip` (3,521,627,218 bytes, OSS Last-Modified 2022-08-01).
License: personal, non-commercial use (see the README inside the zip). Read directly, no need to unpack.

Free conversations between two speakers with a heavy regional accent (Sichuan, Guangdong, Henan, Shanxi),
recorded on phones, one 16 kHz mono channel per speaker; for 66 of the 102 conversations only one side exists.

Rules:
* one utterance per speaker segment of the official transcript `TXT/<recording>.txt`
  (lines `[start,end]<TAB>speaker<TAB>gender<TAB>text`); segments of speaker `0` are non-speech events and are not used;
* boundaries are not changed and nothing is filtered: 36,509 utterances;
* id = `<recording>_<start ms, 7 digits>_<end ms, 7 digits>`;
* audio = samples [int(start*16000), int(end*16000)) of the speaker's own channel, re-quantized to 16-bit PCM
  through float32 (identical to the source samples);
* reference = the segment text with runs of white space collapsed; the `[+]` overlap mark is kept (the zh
  normalizer removes it);
* `accent` is the birthplace province from SPKINFO.txt; its rows are per recording, in the order of UTTERANCEINFO.txt.

Usage: python corpora/mandarin-heavy-accent/prepare.py --src <the zip> --root <data root>
"""
import argparse
import io
import os
import re
import sys
import zipfile

import numpy as np
import soundfile as sf

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from bench.prep import SR, leaf_path, write_flac, write_manifest  # noqa: E402

LINE = re.compile(r"\[([\d.]+),([\d.]+)\]\t(\S+)\t(\S+)\t(.*)")
PROVINCE = {"Sichuan": "sichuan", "Henan": "henan", "Guangdong": "guangdong", "Shanxi": "shanxi"}
N_UTTERANCES = 36509


def tsv(z, name):
    lines = z.read(name).decode("utf-8-sig").splitlines()
    return [c for c in (line.split("\t") for line in lines[1:]) if len(c) >= 6]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--src", required=True); ap.add_argument("--root", required=True)
    a = ap.parse_args()
    z = zipfile.ZipFile(a.src)
    utt = tsv(z, "UTTERANCEINFO.txt")
    spk = tsv(z, "SPKINFO.txt")
    assert len(utt) == len(spk), (len(utt), len(spk))
    meta = {}
    for u, s in zip(utt, spk):
        rec = u[1][:-4]
        assert s[1] == u[2], (rec, s[1], u[2])
        meta[rec] = {"speaker": u[2], "gender": s[2].lower(), "accent": PROVINCE.get(s[4].split(",")[-1], s[4])}
    leaf, rows = leaf_path(a.root, "mandarin-heavy-accent/zh/test"), []
    for name in sorted(n for n in z.namelist() if n.startswith("TXT/") and n.endswith(".txt")):
        rec = os.path.basename(name)[:-4]
        x, sr = sf.read(io.BytesIO(z.read(f"WAV/{rec}.wav")), dtype="float32")
        assert sr == SR, (rec, sr)
        x = x if x.ndim == 1 else x.mean(1)
        for line in z.read(name).decode("utf-8-sig").splitlines():
            m = LINE.match(line)
            if not m or m[3] == "0":
                continue
            s, e = float(m[1]), float(m[2])
            seg = x[int(s * SR):int(e * SR)]
            assert len(seg), (rec, s, e)
            buf = io.BytesIO(); sf.write(buf, np.clip(seg, -1, 1), SR, format="WAV", subtype="PCM_16"); buf.seek(0)
            pcm, _ = sf.read(buf, dtype="int16")
            rid = f"{rec}_{int(round(s * 1000)):07d}_{int(round(e * 1000)):07d}"
            rel = f"audio/{rid}.flac"; write_flac(os.path.join(leaf, rel), pcm)
            rows.append({"id": rid, "audio_filepath": rel, "duration": len(pcm) / SR, "lang": "zh",
                         "text": re.sub(r"\s+", " ", m[5].strip()).strip(), "recording": rec,
                         "conversation": "_".join(rec.split("_")[:2]), **meta[rec], "start": s, "end": e})
    write_manifest(leaf, rows, N_UTTERANCES)


if __name__ == "__main__":
    main()
