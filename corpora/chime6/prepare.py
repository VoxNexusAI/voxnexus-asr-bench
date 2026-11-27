"""CHiME-6 eval -> leaf `chime6/en/test/close`.

Source: OpenSLR SLR150 (https://www.openslr.org/150/), `CHiME6_eval.tar.gz` and `CHiME6_transcriptions.tar.gz`,
CC BY-SA 4.0 (cite Barker et al. 2018).

Rules:
* one utterance per segment of the official transcription JSON of sessions S01 and S21, with the official
  start/end times (not adjusted, overlap kept);
* id = `<session>_<speaker>_<start cs, 8 digits>_<end cs, 8 digits>`, centiseconds = int(seconds * 100);
* audio = the speaker's own binaural close-talk microphone `<session>_<speaker>.wav`, the two channels
  averaged as float32, samples [int(start*16000), min(int(end*16000), length)), then quantized to 16-bit
  PCM; no level change;
* reference = the official `words` text, including [laughs] [noise] [inaudible ...] (the normalizer drops them);
* not used: segments with no word left outside square brackets (1,069), and segments of speaker P48 in S21
  starting at or after 8,400 s, where that close-talk microphone has dropped out (-89.5 dB RMS while the
  arrays are normal; 70 segments, 12 of them also bracket-only).

Usage: python corpora/chime6/prepare.py --audio <unpacked CHiME6_eval> --trans <unpacked CHiME6_transcriptions> --root <data root>
"""
import argparse
import glob
import io
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import soundfile as sf

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from bench.prep import SR, leaf_path, write_flac, write_manifest  # noqa: E402

SESSIONS = ("S01", "S21")
DROPOUT = {("S21", "P48"): 8400.0}
N_SEGMENTS, N_KEPT = 11027, 9900


def secs(t):
    h, m, s = t.split(":")
    return int(h) * 3600 + int(m) * 60 + float(s)


def n_words(text):
    """Words outside [ ... ]; "[inaudible 0:03:21.31]" spans two tokens, hence the bracket depth."""
    n = depth = 0
    for w in text.split():
        o, c = w.count("["), w.count("]")
        if not (depth > 0 or o > 0):
            n += 1
        depth = max(0, depth + o - c)
    return n


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--audio", required=True); ap.add_argument("--trans", required=True)
    ap.add_argument("--root", required=True); ap.add_argument("--jobs", type=int, default=4); a = ap.parse_args()
    adir = glob.glob(os.path.join(a.audio, "**", "audio", "eval"), recursive=True)
    assert len(adir) == 1, adir
    adir = adir[0]
    plan, n_seg = {}, 0
    for sess in SESSIONS:
        p = glob.glob(os.path.join(a.trans, "**", "transcriptions", "eval", f"{sess}.json"), recursive=True)
        assert len(p) == 1, p
        for e in json.load(open(p[0], encoding="utf-8")):
            n_seg += 1
            s, t, spk = secs(e["start_time"]), secs(e["end_time"]), e["speaker"]
            for dev in (spk, f"{e['ref']}.CH1"):
                assert os.path.exists(os.path.join(adir, f"{sess}_{dev}.wav")), (sess, dev)
            if n_words(e["words"]) == 0 or ((sess, spk) in DROPOUT and s >= DROPOUT[(sess, spk)]):
                continue
            plan.setdefault((sess, spk), []).append({"id": f"{sess}_{spk}_{int(s * 100):08d}_{int(t * 100):08d}", "s": s, "e": t,
                                                     "text": e["words"], "location": e.get("location") or ""})
    assert n_seg == N_SEGMENTS, n_seg
    leaf = leaf_path(a.root, "chime6/en/test/close")

    def cut(key):
        sess, spk = key
        x, sr = sf.read(os.path.join(adir, f"{sess}_{spk}.wav"), dtype="float32", always_2d=True)
        assert sr == SR
        x = x.mean(axis=1); out = []
        for r in plan[key]:
            s, e = int(r["s"] * SR), min(int(r["e"] * SR), len(x))
            buf = io.BytesIO(); sf.write(buf, np.clip(x[s:e], -1.0, 1.0), SR, format="WAV", subtype="PCM_16"); buf.seek(0)
            pcm, _ = sf.read(buf, dtype="int16")
            rel = f"audio/{r['id']}.flac"; write_flac(os.path.join(leaf, rel), pcm)
            out.append({"id": r["id"], "audio_filepath": rel, "duration": len(pcm) / SR, "text": r["text"], "lang": "en",
                        "session": sess, "speaker": spk, "location": r["location"], "start": r["s"], "end": r["e"]})
        return out

    with ThreadPoolExecutor(a.jobs) as ex:
        write_manifest(leaf, [x for xs in ex.map(cut, sorted(plan)) for x in xs], N_KEPT)


if __name__ == "__main__":
    main()
