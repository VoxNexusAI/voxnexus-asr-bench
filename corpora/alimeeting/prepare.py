"""AliMeeting Test -> leaves `alimeeting/zh/test/near` and `alimeeting/zh/test/far`.

Source: OpenSLR SLR119 (https://www.openslr.org/119/), `Test_Ali.tar.gz`, CC BY-SA 4.0. Unpacked it is
`Test_Ali/{Test_Ali_far,Test_Ali_near}/{audio_dir,textgrid_dir}/`.

Rules:
* one utterance per non-empty TextGrid interval (manual, per-speaker boundaries), all of them; no filtering
  by overlap or duration;
* near and far are the same utterance on two microphones and share the id
  `<meeting>_SPK<speaker>_<start ms, 7 digits>_<end ms, 7 digits>`. The far TextGrid (one per meeting, a tier
  per speaker) and the near TextGrids (one per speaker) are paired on (meeting, speaker, start and end
  rounded to 3 decimals); every interval must pair and the two texts must be identical;
* start = round(start, 3), duration = round(end - start, 3); audio samples
  [round(start*16000), + round(duration*16000)); far = channel 0 of the 8-channel array, near = the
  speaker's headset; no level change;
* reference = interval text with surrounding white space stripped, nothing else changed.

Usage: python corpora/alimeeting/prepare.py --src <unpacked Test_Ali dir> --root <data root>
"""
import argparse
import collections
import glob
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import soundfile as sf

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from bench.prep import SR, leaf_path, read_textgrid, write_flac, write_manifest  # noqa: E402

N_PAIRS = 16358


def speaker_of(tag):
    s = tag.split("_")[-1]
    return s[3:] if s.startswith("SPK") else s


def index(src):
    far_dir, near_dir = os.path.join(src, "Test_Ali_far"), os.path.join(src, "Test_Ali_near")
    far, near = {}, {}
    for tg in sorted(glob.glob(os.path.join(far_dir, "textgrid_dir", "*.TextGrid"))):
        meeting = os.path.basename(tg)[:-9]
        wav = glob.glob(os.path.join(far_dir, "audio_dir", meeting + "*.wav"))
        assert len(wav) == 1, (meeting, wav)
        info = sf.info(wav[0]); assert (info.samplerate, info.channels) == (SR, 8), wav[0]
        for iv in read_textgrid(tg)[1]:
            t = iv["text"].strip()
            if t:
                k = (meeting, speaker_of(iv["tier"]), round(iv["start"], 3), round(iv["end"], 3))
                assert k not in far, k
                far[k] = {**iv, "text": t, "src": wav[0]}
    for tg in sorted(glob.glob(os.path.join(near_dir, "textgrid_dir", "*.TextGrid"))):
        stem = os.path.basename(tg)[:-9]
        meeting, wav = "_".join(stem.split("_")[:2]), os.path.join(near_dir, "audio_dir", stem + ".wav")
        info = sf.info(wav); assert (info.samplerate, info.channels) == (SR, 1), wav
        for iv in read_textgrid(tg)[1]:
            t = iv["text"].strip()
            if t:
                k = (meeting, speaker_of(stem), round(iv["start"], 3), round(iv["end"], 3))
                assert k not in near, k
                near[k] = {**iv, "text": t, "src": wav}
    if far.keys() != near.keys():
        raise ValueError(f"near/far do not pair: {len(far.keys() - near.keys())} far-only, {len(near.keys() - far.keys())} near-only")
    rows = []
    for k in sorted(far):
        f, n = far[k], near[k]
        assert f["text"] == n["text"], k
        rid = f"{k[0]}_SPK{k[1]}_{int(round(f['start'] * 1000)):07d}_{int(round(f['end'] * 1000)):07d}"
        rows.append({"id": rid, "meeting": k[0], "speaker": k[1], "start": round(f["start"], 3),
                     "dur": round(f["end"] - f["start"], 3), "text": f["text"], "far": f["src"], "near": n["src"]})
    assert len({r["id"] for r in rows}) == len(rows) == N_PAIRS, len(rows)
    return rows


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--src", required=True); ap.add_argument("--root", required=True)
    ap.add_argument("--jobs", type=int, default=8); a = ap.parse_args()
    rows = index(a.src)
    for view in ("far", "near"):
        leaf = leaf_path(a.root, f"alimeeting/zh/test/{view}")
        by_src = collections.defaultdict(list)
        for r in rows:
            by_src[r[view]].append(r)

        def cut(item):
            path, rs = item; out = []
            with sf.SoundFile(path) as f:
                for r in sorted(rs, key=lambda r: (r["start"], r["id"])):
                    s, n = int(round(r["start"] * SR)), int(round(r["dur"] * SR))
                    f.seek(s); x = f.read(n, dtype="int16", always_2d=True); assert len(x) == n, r["id"]
                    rel = f"audio/{r['id']}.flac"; write_flac(os.path.join(leaf, rel), x[:, 0].copy())
                    out.append({"id": r["id"], "audio_filepath": rel, "duration": n / SR, "text": r["text"], "lang": "zh",
                                "meeting": r["meeting"], "speaker": r["speaker"], "start": r["start"],
                                "end": round(r["start"] + r["dur"], 3)})
            return out

        with ThreadPoolExecutor(a.jobs) as ex:
            write_manifest(leaf, [x for xs in ex.map(cut, sorted(by_src.items())) for x in xs], N_PAIRS)


if __name__ == "__main__":
    main()
