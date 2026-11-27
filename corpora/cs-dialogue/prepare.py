"""CS-Dialogue test -> leaf `cs-dialogue/zh/test/segment`.

Source: Hugging Face `BAAI/CS-Dialogue` at revision a84770fcdf14072252373a0227321227eaac7dc7 (gated;
CC BY-NC-SA 4.0). Needed: `data/index/short_wav/test/{text,wav.scp}` and the short-utterance audio
`data/short_wav/short_wav.tar.gz00 ... tar.gz18`, unpacked with `cat short_wav.tar.gz* | tar -xz` next to `index/`.

Mandarin-English code-switched conversations, one phone recording per speaker; the official short utterances
are the intervals of the speaker tier in the TextGrids, already cut by the publisher.

Rules:
* one utterance per line of `index/short_wav/test/text` (6,257), audio = the listed wav, whole file;
* reference = the official text with the self-closing event marks <FIL/> <SPK/> <NON/> <NPS/> and the
  unintelligible mark `**` removed (`**` also hides personal names). Where a mark sat between two punctuation
  marks only the second is kept; the white space a mark leaves is collapsed and removed before punctuation.
  Nothing else changes (case, punctuation, spelled-out letters like `N B A` stay as published);
* id = the official utterance id.

Usage: python corpora/cs-dialogue/prepare.py --src <dir with index/ and the unpacked short_wav/> --root <data root>
"""
import argparse
import os
import re
import sys

import soundfile as sf

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from bench.prep import SR, leaf_path, write_flac, write_manifest  # noqa: E402

EVENT_RE = re.compile(r"<(?:FIL|SPK|NON|NPS)/>")
UNCLEAR_RE = re.compile(r"\*\*")
N_TEST = 6257


def clean(raw: str) -> str:
    t = EVENT_RE.sub("\x00", raw or "")
    t = UNCLEAR_RE.sub("\x00", t)
    t = re.sub(r"[，,、]\s*(?:\x00\s*)+(?=[，。？！、,.?!])", "", t)
    t = re.sub(r"\s*\x00\s*", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    t = re.sub(r"\s+([，。？！、,.?!])", r"\1", t)
    if re.search(r"<[^>]+>", t):
        raise ValueError(f"unknown mark left: {t!r}")
    return t


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--src", required=True); ap.add_argument("--root", required=True)
    a = ap.parse_args()
    ix = os.path.join(a.src, "index", "short_wav", "test")
    text = dict(line.partition(" ")[::2] for line in open(os.path.join(ix, "text"), encoding="utf-8").read().splitlines())
    wavs = dict(line.split() for line in open(os.path.join(ix, "wav.scp")).read().splitlines())
    assert set(text) == set(wavs), "text and wav.scp ids differ"
    leaf, rows = leaf_path(a.root, "cs-dialogue/zh/test/segment"), []
    for uid in sorted(text):
        t = clean(text[uid])
        assert t, uid
        pcm, sr = sf.read(os.path.join(a.src, wavs[uid]), dtype="int16")
        assert sr == SR and pcm.ndim == 1, uid
        rel = f"audio/{uid}.flac"; write_flac(os.path.join(leaf, rel), pcm)
        rows.append({"id": uid, "audio_filepath": rel, "duration": len(pcm) / SR, "text": t, "lang": "zh",
                     "conversation": uid.rsplit("_", 1)[0], "text_raw": text[uid]})
    write_manifest(leaf, rows, N_TEST)


if __name__ == "__main__":
    main()
