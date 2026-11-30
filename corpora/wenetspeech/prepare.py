"""WenetSpeech TEST_NET / TEST_MEETING -> leaves `wenetspeech/zh/test/net` and `wenetspeech/zh/test/meeting`.

Source: WenetSpeech 1.0 (https://wenet.org.cn/WenetSpeech/), CC BY 4.0 for non-commercial research (apply for the
password, then download and decrypt with the official scripts). Needed from the decrypted tree:
`WenetSpeech.json` and `audio/test_net/`, `audio/test_meeting/` (Opus).

Rules:
* one utterance per segment of `WenetSpeech.json` whose `subsets` contains TEST_NET (24,774) or TEST_MEETING (8,370),
  with the official begin/end times; nothing is filtered;
* id = the official `sid`; reference = the official `text`, except 30 TEST_NET segments listed in
  `text_patches.jsonl`: three runs of consecutive segments whose official texts are shifted by one line
  (published in https://github.com/wenet-e2e/WenetSpeech/issues/63); the corrected text is used;
* audio = the Opus source decoded with libsndfile to 16 kHz mono, samples [round(begin*16000), + round((end-begin)*16000));
  a window may run up to 0.1 s past the end of the file and is then shorter. Opus decoding can differ in the last
  bits between decoder builds (the reference runs used libsndfile 1.2.2): audio_sha256 pins the samples, but another build can change a few of them; `verify --audio` then warns instead of failing.

Usage: python corpora/wenetspeech/prepare.py --src <decrypted tree with WenetSpeech.json and audio/> --root <data root>
"""
import argparse
import codecs
import collections
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import soundfile as sf

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from bench.prep import SR, leaf_path, write_flac, write_manifest  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
LEAVES = {"TEST_NET": "wenetspeech/zh/test/net", "TEST_MEETING": "wenetspeech/zh/test/meeting"}
EXPECTED = {"TEST_NET": 24774, "TEST_MEETING": 8370}


def iter_audios(path):
    """Stream the top-level "audios" array of the 6.6 GB metadata file in constant memory."""
    decoder, utf8 = json.JSONDecoder(), codecs.getincrementaldecoder("utf-8")()
    with open(path, "rb") as fh:
        buf, pos = "", 0
        while True:                                  # find the opening bracket of "audios"
            at = buf.find('"audios"')
            if at >= 0 and buf.find("[", at) >= 0:
                pos = buf.find("[", at) + 1
                break
            raw = fh.read(1 << 23)
            if not raw:
                raise ValueError("no 'audios' array")
            buf += utf8.decode(raw)
        eof = False
        while True:
            while pos < len(buf) and (buf[pos].isspace() or buf[pos] == ","):
                pos += 1
            if pos >= len(buf):
                if eof:
                    raise ValueError("'audios' array ended unexpectedly")
                raw = fh.read(1 << 23); buf, pos = utf8.decode(raw, final=not raw), 0; eof = not raw
                continue
            if buf[pos] == "]":
                return
            try:
                obj, pos = decoder.raw_decode(buf, pos)
            except json.JSONDecodeError:
                if eof:
                    raise
                raw = fh.read(1 << 23); buf, pos = buf[pos:] + utf8.decode(raw, final=not raw), 0; eof = not raw
                continue
            yield obj
            if pos > (1 << 23):
                buf, pos = buf[pos:], 0


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--src", required=True); ap.add_argument("--root", required=True)
    ap.add_argument("--jobs", type=int, default=8); a = ap.parse_args()
    patches = {p["id"]: p for p in map(json.loads, open(os.path.join(HERE, "text_patches.jsonl"), encoding="utf-8"))}
    plan, used = collections.defaultdict(list), set()
    for audio in iter_audios(os.path.join(a.src, "WenetSpeech.json")):
        for seg in audio.get("segments") or []:
            hit = [s for s in LEAVES if s in (seg.get("subsets") or [])]
            if not hit:
                continue
            assert len(hit) == 1, seg["sid"]
            text = seg["text"]
            if seg["sid"] in patches:
                assert patches[seg["sid"]]["official"] == text, seg["sid"]
                text = patches[seg["sid"]]["corrected"]; used.add(seg["sid"])
            b, e = float(seg["begin_time"]), float(seg["end_time"])
            assert text and e > b, seg["sid"]
            plan[os.path.join(a.src, audio["path"])].append({"id": seg["sid"], "split": hit[0], "b": b, "d": e - b, "text": text})
    assert used == set(patches), sorted(set(patches) - used)
    counts = collections.Counter(r["split"] for rs in plan.values() for r in rs)
    assert dict(counts) == EXPECTED, dict(counts)

    def cut(item):
        path, rs = item; out = []
        with sf.SoundFile(path) as f:
            assert (f.samplerate, f.channels) == (SR, 1), path
            for r in sorted(rs, key=lambda r: (r["b"], r["id"])):
                s, n = int(round(r["b"] * SR)), int(round(r["d"] * SR))
                f.seek(s); x = f.read(n, dtype="int16")
                assert n - len(x) <= int(0.1 * SR), r["id"]
                rel = f"audio/{r['id']}.flac"; write_flac(os.path.join(leaf_path(a.root, LEAVES[r["split"]]), rel), x)
                out.append((r["split"], {"id": r["id"], "audio_filepath": rel, "duration": len(x) / SR, "text": r["text"],
                                         "lang": "zh", "begin": r["b"], "end": r["b"] + r["d"]}))
        return out

    rows = collections.defaultdict(list)
    with ThreadPoolExecutor(a.jobs) as ex:
        for res in ex.map(cut, sorted(plan.items())):
            for split, row in res:
                rows[split].append(row)
    for split, leaf in LEAVES.items():
        write_manifest(leaf_path(a.root, leaf), rows[split], EXPECTED[split])


if __name__ == "__main__":
    main()
