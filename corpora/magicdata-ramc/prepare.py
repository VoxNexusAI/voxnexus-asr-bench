"""MagicData-RAMC test -> leaf `magicdata-ramc/zh/test/segment`.

Source: OpenSLR SLR123 (https://www.openslr.org/123/), CC BY-NC-ND 4.0. The release wraps three archives;
only `test.tar.gz` (1.65 GB) is needed. Read directly, no need to unpack. Inside: `test/wav/<conversation>.wav`
(two speakers on one 16 kHz mono channel) and `test/txt/<conversation>.txt` with lines
`[start,end]<TAB>speaker<TAB>gender,accent<TAB>text`.

Rules:
* one utterance per transcript line, with its official start/end; nothing is filtered by duration or overlap;
* a line whose whole text is one event mark ([*] [+] [LAUGHTER] [SONANT] [MUSIC]) is a non-speech event and is not used;
* reference = the line text with a trailing `[+]` removed (it marks being interrupted; the words before it are
  a complete transcript), any other of the marks above replaced by a space, white space collapsed;
* id = `<conversation>_<round(start*1000)>_<round(end*1000)>` (no padding);
* audio = samples [int(round(start,3)*16000), int(round(end,3)*16000)), written as 16-bit FLAC from float32
  (identical to the source samples). 23,012 utterances.

Usage: python corpora/magicdata-ramc/prepare.py --src <test.tar.gz> --root <data root>
"""
import argparse
import io
import os
import re
import sys
import tarfile

import soundfile as sf

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from bench.prep import SR, leaf_path, write_flac, write_manifest  # noqa: E402

EVENT_MARKS = ("[*]", "[+]", "[LAUGHTER]", "[SONANT]", "[MUSIC]")
TAIL_PLUS = re.compile(r"\s*\[\+\]\s*$")
ANY_MARK = re.compile(r"\[(?:\*|\+|LAUGHTER|SONANT|MUSIC)\]")
LINE = re.compile(r"^\[(?P<s>[\d.]+),(?P<e>[\d.]+)\]\t(?P<spk>[^\t]+)\t(?P<meta>[^\t]*)\t(?P<txt>.*)$")
N_UTTERANCES = 23012


def clean(raw: str) -> str:
    t = (raw or "").strip()
    if t in EVENT_MARKS:
        return ""
    t = ANY_MARK.sub(" ", TAIL_PLUS.sub("", t))
    return re.sub(r"\s+", " ", t).strip()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--src", required=True); ap.add_argument("--root", required=True)
    a = ap.parse_args()
    wavs, txts = {}, {}
    with tarfile.open(a.src) as tf:
        for m in tf:
            if m.isfile() and "/wav/" in m.name and m.name.endswith(".wav"):
                wavs[os.path.basename(m.name)[:-4]] = tf.extractfile(m).read()
            elif m.isfile() and "/txt/" in m.name and m.name.endswith(".txt"):
                txts[os.path.basename(m.name)[:-4]] = tf.extractfile(m).read().decode("utf-8")
    assert set(txts) <= set(wavs), set(txts) - set(wavs)
    leaf, rows = leaf_path(a.root, "magicdata-ramc/zh/test/segment"), []
    for conv in sorted(txts):
        x, sr = sf.read(io.BytesIO(wavs[conv]), dtype="float32")
        assert sr == SR and x.ndim == 1, conv
        for ln in txts[conv].splitlines():
            if not ln.strip():
                continue
            m = LINE.match(ln)
            if m is None:
                raise ValueError(f"{conv}: cannot parse {ln[:60]!r}")
            text = clean(m["txt"])
            if not text:
                continue
            s, e = float(m["s"]), float(m["e"])
            rid = f"{conv}_{int(round(s * 1000))}_{int(round(e * 1000))}"
            buf = io.BytesIO(); sf.write(buf, x[int(round(s, 3) * SR):int(round(e, 3) * SR)], SR, format="FLAC"); buf.seek(0)
            pcm, _ = sf.read(buf, dtype="int16")
            rel = f"audio/{rid}.flac"; write_flac(os.path.join(leaf, rel), pcm)
            rows.append({"id": rid, "audio_filepath": rel, "duration": len(pcm) / SR, "text": text, "lang": "zh",
                         "conversation": conv, "speaker": m["spk"], "gender": m["meta"].split(",")[0] if m["meta"] else "",
                         "start": round(s, 3), "end": round(e, 3), "text_raw": m["txt"]})
    write_manifest(leaf, rows, N_UTTERANCES)


if __name__ == "__main__":
    main()
