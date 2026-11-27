"""AppTek Call-Center Dialogues -> leaf `apptek-callcenter-dialogues/en/test` (one long-form utterance per call).

Source: Hugging Face `apptek-com/apptek_callcenter_dialogues` at revision b98967d9946f7f59f58d08624a2a00fe98fe0219
(CC BY-SA 4.0; intended for evaluation and analysis only), the `diarization` config:
`diarization/<accent>/metadata.jsonl` + `diarization/<accent>/audio/*.wav`. Role-played agent/customer calls in
14 accent groups, 5-15 min each; the audio is the two speakers mixed into one mono track (as published), and the
metadata lists every speaker turn with start/end times and text.

Rules:
* one utterance per call (873, 151 h): the published mono mix, 16 kHz 16-bit, decoded as a long recording like
  the other long-form sets (both speakers, including overlapping speech, are in the input and in the reference);
* reference = both speakers' words in time order. Turns overlap (in 29% of the words the other party is talking
  at the same time), so sorting whole turns by start time leaves words of one speaker inside the other's
  sentences. The word order is instead taken from word-level timestamps of a forced aligner run on each
  speaker's own channel; `word_order.jsonl` stores the result as indices only (no text): the turns sorted by
  (start, end) and joined give the word sequence, and `runs` = [[first index, length], ...] lists it in time
  order. The words themselves are the publisher's; only their order comes from the aligner, and turns the
  aligner could not split word for word keep their published order;
* text cleaning: the dataset's half-word marker is removed (`organizati~` is dropped, as in the publisher's
  score.py); fillers in parentheses such as `(um)` are left to the normalizer. The publisher's own word mappings
  are not used (every set is scored with the same normalizer);
* this is not the publisher's leaderboard protocol (per channel, Silero VAD segments), so the numbers are not
  comparable with the dataset card's; the mixed call is kept because a device listening to a conversation hears
  both sides;
* id = the audio file stem (e.g. en_ZA_Agriculture_1582346); accent, domain kept as metadata.

Usage: python corpora/apptek-callcenter-dialogues/prepare.py --src <snapshot dir with diarization/<accent>/>
       --root <data root>
"""
import argparse
import glob
import json
import os
import re
import sys

import soundfile as sf

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
from bench.prep import SR, leaf_path, write_flac, write_manifest  # noqa: E402

HALF_WORD = re.compile(r"\b(\w+)~(?=\W|$)")
N_CALLS = 873


def clean(t: str) -> str:
    return re.sub(r"\s+", " ", HALF_WORD.sub(" ", t)).strip()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--src", required=True); ap.add_argument("--root", required=True)
    a = ap.parse_args()
    order = {r["id"]: r for r in map(json.loads, open(os.path.join(HERE, "word_order.jsonl"), encoding="utf-8"))}
    leaf, rows = leaf_path(a.root, "apptek-callcenter-dialogues/en/test"), []
    for meta in sorted(glob.glob(os.path.join(a.src, "diarization", "*", "metadata.jsonl"))):
        base = os.path.dirname(meta)
        for line in open(meta, encoding="utf-8"):
            if not line.strip():
                continue
            r = json.loads(line); rid = os.path.splitext(os.path.basename(r["file_name"]))[0]
            turns = sorted(r["segments"], key=lambda s: (float(s["start"]), float(s["end"])))
            words = " ".join(c for c in (clean(s["text"]) for s in turns) if c).split()
            o = order[rid]
            assert o["n_words"] == len(words), (rid, o["n_words"], len(words))
            idx = [s + k for s, n in o["runs"] for k in range(n)]
            assert sorted(idx) == list(range(len(words))), rid
            pcm, sr = sf.read(os.path.join(base, r["file_name"]), dtype="int16")
            assert sr == SR and pcm.ndim == 1, rid
            write_flac(os.path.join(leaf, "audio", f"{rid}.flac"), pcm)
            rows.append({"id": rid, "audio_filepath": f"audio/{rid}.flac", "duration": len(pcm) / SR,
                         "text": " ".join(words[i] for i in idx), "lang": "en", "accent": r.get("accent"),
                         "domain": r.get("domain"), "n_turns": len(turns)})
            if len(rows) % 100 == 0:
                print(f"[prepare] {len(rows)}/{N_CALLS}", flush=True)
    assert set(order) == {x["id"] for x in rows}, sorted(set(order) ^ {x["id"] for x in rows})[:5]
    write_manifest(leaf, rows, N_CALLS)


if __name__ == "__main__":
    main()
