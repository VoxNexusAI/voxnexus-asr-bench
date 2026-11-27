"""AISHELL-4 test -> leaf `aishell4/zh/test`.

Source: OpenSLR SLR111 (https://www.openslr.org/111/), `test.tar.gz`, CC BY-SA 4.0. Unpacked it is
`test/{wav,TextGrid}/` with 20 eight-channel recordings.

Rules:
* one utterance per non-empty TextGrid interval (manual, per-speaker boundaries); boundaries are not
  changed and overlapping speech is kept;
* audio = channel 0 of the 8-channel array, samples [round(start*16000), round(end*16000)), no level change;
* reference = interval text with the official control marks removed (<sil> <%> <-> <$> <#> <_> <space>)
  and the overlap marker "&" dropped, surrounding white space stripped; nothing else is changed;
* intervals with no text left after removing the marks (31) are not used.

Usage: python corpora/aishell4/prepare.py --src <unpacked test dir> --root <data root>
"""
import re
import argparse
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import soundfile as sf

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from bench.prep import SR, leaf_path, read_textgrid, write_flac, write_manifest  # noqa: E402

MARKS = re.compile(r"<sil>|<%>|<->|<\$>|<#>|<_>|<space>", re.I)
N_RECORDINGS, N_INTERVALS, N_KEPT = 20, 10572, 10541


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--src", required=True); ap.add_argument("--root", required=True)
    ap.add_argument("--jobs", type=int, default=8); a = ap.parse_args()
    wav_dir, tg_dir = os.path.join(a.src, "wav"), os.path.join(a.src, "TextGrid")
    recs = sorted(f[:-5] for f in os.listdir(wav_dir) if f.endswith(".flac"))
    assert recs == sorted(f[:-9] for f in os.listdir(tg_dir) if f.endswith(".TextGrid")) and len(recs) == N_RECORDINGS
    plan, n_iv = {}, 0
    for rec in recs:
        info = sf.info(os.path.join(wav_dir, rec + ".flac"))
        assert (info.samplerate, info.channels) == (SR, 8), rec
        total, ivs = read_textgrid(os.path.join(tg_dir, rec + ".TextGrid"))
        assert abs(total - info.duration) <= 0.1, rec
        plan[rec] = []
        for iv in ivs:
            if not iv["text"].strip():
                continue
            n_iv += 1
            assert 0 <= iv["start"] < iv["end"] <= info.duration + 0.001, (rec, iv)
            text = MARKS.sub("", iv["text"]).replace("&", "").strip()
            if re.sub(r"[\W_]+", "", text):
                plan[rec].append({**iv, "id": f"{rec}-{iv['tier']}-{iv['ordinal']}", "ref": text})
    assert n_iv == N_INTERVALS, n_iv
    leaf = leaf_path(a.root, "aishell4/zh/test")

    def cut(rec):
        out = []
        with sf.SoundFile(os.path.join(wav_dir, rec + ".flac")) as f:
            for r in sorted(plan[rec], key=lambda r: r["start"]):
                s, e = round(r["start"] * SR), round(r["end"] * SR)
                f.seek(s); x = f.read(e - s, dtype="int16", always_2d=True); assert len(x) == e - s, r["id"]
                rel = f"audio/{r['id']}.flac"; write_flac(os.path.join(leaf, rel), x[:, 0].copy())
                out.append({"id": r["id"], "audio_filepath": rel, "duration": (e - s) / SR, "text": r["ref"], "lang": "zh",
                            "recording": rec, "speaker": f"{rec}:{r['tier']}", "start": r["start"], "end": r["end"],
                            "text_raw": r["text"]})
        return out

    with ThreadPoolExecutor(a.jobs) as ex:
        write_manifest(leaf, [x for xs in ex.map(cut, recs) for x in xs], N_KEPT)


if __name__ == "__main__":
    main()
