"""ICNALE Spoken Monologues -> leaves `icnale/en/test/<REGION>` (11 regions, one component).

Source: ICNALE (International Corpus Network of Asian Learners of English, https://language.sakura.ne.jp/icnale/),
module SM 2.1: `ICNALE_SM_2.1.zip` (transcripts) and the SM audio (`ICNALE_SM_Audio/ICNALE_SM_<REGION>_N<n>/*.mp3`,
downloaded per region from the links on the ICNALE site). Registration and terms of use apply.
Expected layout: `<src>/SM_0_Unclassified_Unmerged/**/*.txt` and `<src>/ICNALE_SM_Audio/**/*.mp3`.

Rules:
* one utterance per 60-second monologue; there is no train/test split, everything is test;
* audio and transcript are paired on `SM_<region>_<task>_<student>` (ignoring the CEFR suffix, which often differs
  between the two file names, and a Google Drive id that some downloaded file names carry); 1 recording without a
  transcript is not used; when several audio files share a key the one without a Drive id wins;
* reference = the transcript (`SM_0_Unclassified_Unmerged`) with white space collapsed, otherwise unchanged
  (self-repair dashes, `[***]` / `XXX` anonymization masks and fillers stay; the normalizer handles them);
* audio = the 44.1 kHz MP3 decoded by libsndfile to float32, resampled to 16 kHz with `scipy.signal.resample_poly`,
  clipped and quantized to 16-bit; recordings shorter than 1 s would not be used (none);
* region and CEFR are taken from the transcript's file name; id = the pairing key.

Usage: python corpora/icnale/prepare.py --src <dir with SM_0_Unclassified_Unmerged/ and ICNALE_SM_Audio/> --root <data root>
"""
import argparse
import collections
import glob
import io
import os
import re
import sys

import numpy as np
import soundfile as sf

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from bench.prep import SR, leaf_path, write_flac, write_manifest  # noqa: E402

GDRIVE_TAIL = re.compile(r"__[A-Za-z0-9_-]{20,}$")
NAME_RE = re.compile(r"^SM_([A-Z]{3})_([A-Z]+?)(\d*)_(\d+)_(.+)$")


def stem(path):
    return GDRIVE_TAIL.sub("", os.path.splitext(os.path.basename(path))[0])


def key(path):
    m = re.match(r"(SM_[A-Z]{3}_[A-Z]+\d*_\d+)", stem(path))
    return m.group(1) if m else None


def main():
    from scipy.signal import resample_poly
    ap = argparse.ArgumentParser(); ap.add_argument("--src", required=True); ap.add_argument("--root", required=True)
    a = ap.parse_args()
    audio = {}
    for p in sorted(glob.glob(os.path.join(a.src, "ICNALE_SM_Audio", "**", "*.mp3"), recursive=True)):
        k = key(p)
        if k and (k not in audio or "__" not in os.path.basename(p)):
            audio[k] = p
    trans = {key(p): p for p in sorted(glob.glob(os.path.join(a.src, "SM_0_Unclassified_Unmerged", "**", "*.txt"), recursive=True)) if key(p)}
    rows = collections.defaultdict(list)
    for k in sorted(set(audio) & set(trans)):
        text = re.sub(r"\s+", " ", open(trans[k], encoding="utf-8-sig").read().strip())
        if not text:
            continue
        x, sr0 = sf.read(audio[k], dtype="float32")
        if x.ndim > 1:
            x = x.mean(1)
        if sr0 != SR:
            g = np.gcd(int(sr0), SR)
            x = resample_poly(x, SR // g, int(sr0) // g).astype(np.float32)
        if len(x) / SR < 1.0:
            continue
        region, task, _, sid, cefr = NAME_RE.match(stem(trans[k])).groups()
        buf = io.BytesIO(); sf.write(buf, np.clip(x, -1.0, 1.0), SR, format="WAV", subtype="PCM_16"); buf.seek(0)
        pcm, _ = sf.read(buf, dtype="int16")
        leaf = leaf_path(a.root, f"icnale/en/test/{region}")
        rel = f"audio/{k}.flac"; write_flac(os.path.join(leaf, rel), pcm)
        rows[region].append({"id": k, "audio_filepath": rel, "duration": len(pcm) / SR, "text": text, "lang": "en",
                             "region": region, "cefr": cefr, "task": task, "speaker": f"{region}_{sid}"})
    assert len(rows) == 11, sorted(rows)
    for region, rs in sorted(rows.items()):
        write_manifest(leaf_path(a.root, f"icnale/en/test/{region}"), rs)


if __name__ == "__main__":
    main()
