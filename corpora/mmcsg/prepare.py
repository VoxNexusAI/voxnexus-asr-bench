"""MMCSG eval -> leaves `mmcsg/en/test/close` (the glasses wearer) and `mmcsg/en/test/far` (the conversation partner).

Source: Meta's MMCSG dataset (CHiME-8 Task 3, https://ai.meta.com/datasets/mmcsg-dataset/; MMCSG Dataset License
Agreement), `MMCSG_eval.zip`, unpacked to `audio/eval/*.wav` (7-channel Aria glasses, 48 kHz),
`transcriptions/eval/*.tsv` (word-level `start<TAB>end<TAB>word<TAB>speaker`, speaker 0 = wearer, 1 = partner) and
`metadata/eval/*.json`.

There are no official segments; utterances are built from the official word times, separately per speaker:
* words are joined into a segment while the gap to the previous word is <= 1.0 s; a segment longer than 30 s is
  split recursively at its largest gap;
* audio = channel 0 resampled 48 -> 16 kHz with `scipy.signal.resample_poly(x, 1, 3)`, samples
  [int((first word start - 0.15) * 16000), int((last word end + 0.15) * 16000)) clamped to the recording,
  clipped and written as 16-bit; segments with less than 0.1 s of audio are not used;
* reference = the segment's words joined with spaces; close = speaker 0, far = speaker 1 (different segments,
  not paired);
* id = `<recording>_<SELF|OTHER>_<start cs, 8 digits>_<end cs, 8 digits>`.

Usage: python corpora/mmcsg/prepare.py --src <unpacked MMCSG eval dir> --root <data root>
"""
import argparse
import glob
import io
import os
import sys

import numpy as np
import soundfile as sf

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from bench.prep import SR, leaf_path, write_flac, write_manifest  # noqa: E402

GAP, MAX_SEG, PAD = 1.0, 30.0, 0.15


def segment(words):
    segs = [[words[0]]]
    for w in words[1:]:
        if w[0] - segs[-1][-1][1] > GAP:
            segs.append([w])
        else:
            segs[-1].append(w)

    def split_long(sg):
        if sg[-1][1] - sg[0][0] <= MAX_SEG or len(sg) < 2:
            return [sg]
        k = max(range(1, len(sg)), key=lambda i: sg[i][0] - sg[i - 1][1])
        return split_long(sg[:k]) + split_long(sg[k:])
    return [p for sg in segs for p in split_long(sg)]


def main():
    from scipy.signal import resample_poly
    ap = argparse.ArgumentParser(); ap.add_argument("--src", required=True); ap.add_argument("--root", required=True)
    a = ap.parse_args()
    rows = {"close": [], "far": []}
    for tsv in sorted(glob.glob(os.path.join(a.src, "transcriptions", "eval", "*.tsv"))):
        conv = os.path.basename(tsv)[:-4]
        per = {"0": [], "1": []}
        for line in open(tsv):
            if line.strip():
                s, e, w, spk = line.rstrip("\n").split("\t")
                per[spk].append((float(s), float(e), w))
        x, sr = sf.read(os.path.join(a.src, "audio", "eval", f"{conv}.wav"), dtype="float32", always_2d=True)
        assert sr % SR == 0, sr
        y = resample_poly(x[:, 0], 1, sr // SR).astype(np.float32)
        del x
        for spk, view, role in (("0", "close", "SELF"), ("1", "far", "OTHER")):
            for sg in (segment(sorted(per[spk])) if per[spk] else []):
                s, e = sg[0][0], sg[-1][1]
                i0, i1 = max(0, int((s - PAD) * SR)), min(len(y), int((e + PAD) * SR))
                text = " ".join(w[2] for w in sg)
                if (i1 - i0) / SR < 0.1 or not text.strip():
                    continue
                buf = io.BytesIO(); sf.write(buf, np.clip(y[i0:i1], -1, 1), SR, format="FLAC", subtype="PCM_16"); buf.seek(0)
                pcm, _ = sf.read(buf, dtype="int16")
                rid = f"{conv}_{role}_{int(round(s * 100)):08d}_{int(round(e * 100)):08d}"
                rel = f"audio/{rid}.flac"; write_flac(os.path.join(leaf_path(a.root, f"mmcsg/en/test/{view}"), rel), pcm)
                rows[view].append({"id": rid, "audio_filepath": rel, "duration": len(pcm) / SR, "text": text, "lang": "en",
                                   "recording": conv, "role": role})
    for view, rs in rows.items():
        write_manifest(leaf_path(a.root, f"mmcsg/en/test/{view}"), rs)


if __name__ == "__main__":
    main()
