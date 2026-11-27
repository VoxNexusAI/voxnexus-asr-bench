"""ChildTalk test, Mandarin short utterances -> leaf `childtalk/zh/test/short/Mandarin`.

Source: Hugging Face `yujie-ovo/ChildTalk` at revision 85136f74007a12102ce68c316553ed8b8e835d15: 21 parts
`childtalk.tar.gz.part-aa ... part-au` (21 GB), unpacked with `cat childtalk.tar.gz.part-* | tar -xz`, giving
`childtalk/{short,long,information}/`. Child-adult conversations; the benchmark uses the official short
utterances of the test split whose dialect group is Mandarin (5,977).
License: CC BY-NC-SA 4.0 (dataset card; non-commercial).

Rules:
* one utterance per line of `information/short/test/wav.scp` whose audio path is under `short/Mandarin/`,
  whole file, 16 kHz mono 16-bit;
* reference = `information/short/test/text` with the structural tags removed (<UNK/> <EN> <PINYIN> <OVERLAP>
  <SING> <LAUGH> <COUGH> <NON> <NPS> <MUSIC> <SIGH> <LIP-SMACK> <STA> <S> <Z> <BREATH> <SNIFFLE> <SCREAM>
  <HICCUP>, opening, closing or self-closing; nested tags removed up to four levels), `#` before a word removed,
  white space collapsed. Words inside tags, repetitions and words in brackets are kept. <UNK/> marks a word the
  annotators could not make out; it is dropped from the reference as well;
* id = the official utterance id.

Usage: python corpora/childtalk/prepare.py --src <unpacked childtalk dir> --root <data root>
"""
import argparse
import os
import re
import sys

import soundfile as sf

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from bench.prep import SR, leaf_path, write_flac, write_manifest  # noqa: E402

TAGS = {"UNK", "EN", "PINYIN", "OVERLAP", "SING", "LAUGH", "COUGH", "NON", "NPS", "MUSIC", "SIGH", "LIP-SMACK",
        "STA", "S", "Z", "BREATH", "SNIFFLE", "SCREAM", "HICCUP"}
TAG_RE = re.compile(r"<\s*/?\s*([A-Za-z][A-Za-z-]*)\s*/?\s*>")
N_TEST_MANDARIN = 5977


def kv(path):
    out = {}
    for line in open(path, encoding="utf-8-sig").read().splitlines():
        pair = line.split(maxsplit=1)
        if pair:
            assert pair[0] not in out, pair[0]
            out[pair[0]] = pair[1] if len(pair) == 2 else ""
    return out


def reference(raw: str) -> str:
    t = raw
    for _ in range(4):                      # nested tags such as <<STA/>UNK/>
        new = TAG_RE.sub(lambda m: "<UNK/>" if m[1] == "UNK" else "" if m[1] in TAGS else m[0], t)
        if new == t:
            break
        t = new
    if "然后<<NON/>嗯然后" in raw:           # one malformed tag in the release (checked against the long-form text)
        t = t.replace("然后<嗯然后", "然后嗯然后")
    t = re.sub(r"#(?=\s*[㐀-鿿A-Za-z])", "", t)
    t = re.sub(r"\s+", " ", t).strip()
    return re.sub(r"\s+", " ", t.replace("<UNK/>", "")).strip()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--src", required=True); ap.add_argument("--root", required=True)
    a = ap.parse_args()
    info = os.path.join(a.src, "information", "short", "test")
    wavs, texts = kv(os.path.join(info, "wav.scp")), kv(os.path.join(info, "text"))
    assert set(wavs) == set(texts), "wav.scp and text ids differ"
    leaf, rows = leaf_path(a.root, "childtalk/zh/test/short/Mandarin"), []
    for uid in sorted(wavs):
        if wavs[uid].split("/")[1] != "Mandarin":
            continue
        pcm, sr = sf.read(os.path.join(a.src, wavs[uid]), dtype="int16"); assert sr == SR and pcm.ndim == 1, uid
        rel = f"audio/{uid}.flac"; write_flac(os.path.join(leaf, rel), pcm)
        rows.append({"id": uid, "audio_filepath": rel, "duration": len(pcm) / SR, "text": reference(texts[uid]), "lang": "zh",
                     "role": (re.search(r"_(child|adult)_", uid) or [None, "unknown"])[1], "text_raw": texts[uid]})
    write_manifest(leaf, rows, N_TEST_MANDARIN)


if __name__ == "__main__":
    main()
