"""EdAcc test -> leaf `edacc/en/test` (whole conversations, long-form).

Source: the Edinburgh International Accents of English Corpus v1.0, `edacc_v1.0.tar.gz` from Edinburgh DataShare
(DOI 10.7488/ds/7914), unpacked to `edacc_v1.0/{data/*.wav, test/stm, dev/stm, ...}`. Not the Hugging Face copy,
which has the segments but no time stamps or whole recordings.
License: CC BY-SA 4.0 (Edinburgh DataShare record).

Rules:
* one utterance per test recording listed in `test/stm` (the stm, not `conv.list`, is the authority);
* each recording starts with a read passage marked `IGNORE_TIME_SEGMENT_IN_SCORING` (not scored in the v1.0
  protocol); the recording is cut at the end of its last such segment, and everything before the cut is dropped;
* reference = the stm segments after the cut, in time order, joined with spaces, with the Kaldi special tokens
  <breath> <click> <cough> <dtmf> <foreign> <laugh> <lipsmack> <no-speech> <overlap> <ring> removed;
* audio = the 32 kHz source from the cut on, as float32, resampled to 16 kHz with `scipy.signal.resample_poly`,
  clipped to [-1, 1] and quantized to 16-bit (needs scipy);
* id = `<recording>_cut<cut in centiseconds, 7 digits>`.

Usage: python corpora/edacc/prepare.py --src <unpacked edacc_v1.0 dir> --root <data root>
"""
import argparse
import collections
import io
import os
import re
import sys

import numpy as np
import soundfile as sf

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from bench.prep import SR, leaf_path, write_flac, write_manifest  # noqa: E402

IGNORE = "IGNORE_TIME_SEGMENT_IN_SCORING"
TAGS = re.compile(r"<(breath|click|cough|dtmf|foreign|laugh|lipsmack|no-speech|overlap|ring)>", re.I)


def strip_tags(t):
    return re.sub(r"\s+", " ", TAGS.sub(" ", t)).strip()


def main():
    from scipy.signal import resample_poly
    ap = argparse.ArgumentParser(); ap.add_argument("--src", required=True); ap.add_argument("--root", required=True)
    a = ap.parse_args()
    stm = collections.defaultdict(list)
    for line in open(os.path.join(a.src, "test", "stm")):
        p = line.rstrip("\n").split(None, 6)
        if len(p) == 7:
            stm[p[0]].append((float(p[3]), float(p[4]), p[2], p[6].strip()))
    leaf, rows = leaf_path(a.root, "edacc/en/test"), []
    for conv in sorted(stm):
        wav = os.path.join(a.src, "data", conv + ".wav")
        if not os.path.exists(wav):
            continue
        segs = sorted(stm[conv])
        cut = max((e for s, e, _, t in segs if t == IGNORE), default=0.0)
        keep = [(s, e, sp, t) for s, e, sp, t in segs if s >= cut and t != IGNORE]
        if not keep:
            continue
        text = " ".join(x for *_, t in keep if (x := strip_tags(t)))
        x, sr0 = sf.read(wav, dtype="float32")
        if x.ndim > 1:
            x = x.mean(1)
        x = x[int(cut * sr0):]
        g = np.gcd(sr0, SR)
        x = resample_poly(x, SR // g, sr0 // g).astype(np.float32)
        buf = io.BytesIO(); sf.write(buf, np.clip(x, -1.0, 1.0), SR, format="WAV", subtype="PCM_16"); buf.seek(0)
        pcm, _ = sf.read(buf, dtype="int16")
        rid = f"{conv}_cut{int(round(cut * 100)):07d}"
        rel = f"audio/{rid}.flac"; write_flac(os.path.join(leaf, rel), pcm)
        rows.append({"id": rid, "audio_filepath": rel, "duration": len(pcm) / SR, "text": text, "lang": "en",
                     "recording": conv, "cut_start_s": round(cut, 2), "n_segments": len(keep)})
    write_manifest(leaf, rows)


if __name__ == "__main__":
    main()
