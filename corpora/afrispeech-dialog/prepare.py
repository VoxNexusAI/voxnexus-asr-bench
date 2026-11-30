"""AfriSpeech-Dialog v1 -> leaves `afrispeech-dialog/en/test/general` and `afrispeech-dialog/en/test/medical`.

Source: Hugging Face `intronhealth/afrispeech-dialog` at revision 1beaa0501f76d355da0333de332c75968d67bd9f
(CC BY-NC-SA 4.0): `metadata.csv` and `data/*.wav` (44.1 kHz mono).

Rules:
* there is no official split: all 49 conversations are test, split by `domain` into general (29) and medical (20);
* one utterance per conversation (long-form, no segmentation, nothing removed);
* reference = the transcript with speaker labels and time stamps removed, lines joined with a space and runs of
  white space collapsed; no word is changed. Speaker labels: `[Speaker 1]:`, `Speaker 1:`, `Speaker C:`, also
  with `;`. Time stamps: `MM:SS:CS` on their own line or glued to a sentence, including un-carried `MM:SS:100`,
  run-together negatives `-1:48:-3-1:48:-3`, and half-bracketed `[02:57:98`. The result is checked for leftovers;
* audio = ffmpeg resample to 16 kHz mono FLAC (default resampler), no level change. Needs `ffmpeg` on PATH;
  the resampler output can differ slightly between ffmpeg builds (the reference runs used ffmpeg 7.0.2): audio_sha256 pins the samples, but another build can change a few of them; `verify --audio` then warns instead of failing.

Usage: python corpora/afrispeech-dialog/prepare.py --src <repo snapshot with metadata.csv> --root <data root>
"""
import argparse
import csv
import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import soundfile as sf

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from bench.prep import SR, leaf_path, write_manifest  # noqa: E402

SPEAKER = re.compile(r"^\s*\[?\s*Speaker\s*[0-9A-Za-z]+\s*\]?\s*[:;]\s*", re.I)
TIMESTAMP = re.compile(r"\[?[-\d:]*\d+:-?\d+:-?[-\d:]*\]?")     # digits with at least two colons
COUNTS = {"general": 29, "medical": 20}


def strip_transcript(raw: str) -> str:
    parts = []
    for line in raw.splitlines():
        line = SPEAKER.sub("", TIMESTAMP.sub(" ", line)).strip()
        if line:
            parts.append(line)
    text = re.sub(r"\s+", " ", " ".join(parts)).strip()
    assert not re.search(r"speaker\s*[0-9a-z]+\s*\]?\s*[:;]", text, re.I), text[:200]
    assert not re.search(r"\d+:-?\d+:", text), text[:200]
    return text


def to_flac(src: str, dst: str) -> None:
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-i", src, "-ac", "1", "-ar", str(SR), "-c:a", "flac", dst],
                   check=True)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--src", required=True); ap.add_argument("--root", required=True)
    ap.add_argument("--jobs", type=int, default=8); a = ap.parse_args()
    csv.field_size_limit(sys.maxsize)
    meta = list(csv.DictReader(open(os.path.join(a.src, "metadata.csv"), encoding="utf-8")))
    jobs, leaves = [], {}
    for r in meta:
        stem = os.path.splitext(os.path.basename(r["file_name"]))[0]
        leaf = leaf_path(a.root, f"afrispeech-dialog/en/test/{r['domain']}")
        jobs.append((os.path.join(a.src, r["file_name"]), os.path.join(leaf, "audio", stem + ".flac")))
        leaves.setdefault(r["domain"], []).append((stem, r))
    assert {k: len(v) for k, v in leaves.items()} == COUNTS, {k: len(v) for k, v in leaves.items()}
    with ThreadPoolExecutor(a.jobs) as ex:
        list(ex.map(lambda j: to_flac(*j), jobs))
    for domain, items in sorted(leaves.items()):
        leaf, rows = leaf_path(a.root, f"afrispeech-dialog/en/test/{domain}"), []
        for stem, r in items:
            rel = f"audio/{stem}.flac"
            info = sf.info(os.path.join(leaf, rel)); assert (info.samplerate, info.channels) == (SR, 1), stem
            rows.append({"id": stem, "audio_filepath": rel, "duration": info.frames / SR, "text": strip_transcript(r["transcript"]),
                         "lang": "en", "accent": r["accent"], "country": r["country"], "age_group": r["age_group"]})
        write_manifest(leaf, rows, COUNTS[domain])


if __name__ == "__main__":
    main()
