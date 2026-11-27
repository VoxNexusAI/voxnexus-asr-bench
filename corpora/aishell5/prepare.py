"""AISHELL-5 Eval1 -> leaves `aishell5/zh/test/eval1/far` and `aishell5/zh/test/eval1/near`.

Source: OpenSLR SLR159 (https://www.openslr.org/159/), `AISHELL-5.tar.gz`, CC BY-SA 4.0. The archive holds one
tar.gz per partition; only Eval1 is needed:
    tar -xzf AISHELL-5.tar.gz AISHELL-5/Eval1.tar.gz && tar -xzf AISHELL-5/Eval1.tar.gz -C <dir>

Rules:
* 18 sessions, each with four far-field channels DX01C01-DX04C01 and two headsets DA0x, each with a TextGrid;
  far-field always uses DX01C01;
* candidate utterances = non-empty TextGrid intervals (manual boundaries): DX01C01's for far, each DA's for near;
* a far and a near interval are paired on (session, speaker tier, start and end rounded to 3 decimals,
  stripped text); only exact one-far-one-near pairs are used (62 intervals do not pair);
* id = `eval1-<session>-<channel>-<speaker tier>-<interval number, 4 digits>` (far and near ids differ);
* audio samples [round(start*16000), round(end*16000)) of the mono 16-bit source, no level change;
* reference = interval text with surrounding white space stripped, nothing else changed.

Usage: python corpora/aishell5/prepare.py --src <unpacked Eval1 dir> --root <data root>
"""
import argparse
import collections
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor

import soundfile as sf

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from bench.prep import SR, leaf_path, read_textgrid, write_flac, write_manifest  # noqa: E402

FAR = "DX01C01"
FILE_RE = re.compile(r"(?:^|/)(\d{3})/(DA\d\d|DX0[1-4]C01)\.(wav|TextGrid)$")
N_SESSIONS, N_KEPT = 18, 4052


def index(src):
    files = collections.defaultdict(dict)
    for root, _, names in os.walk(src):
        for n in names:
            m = FILE_RE.search(os.path.join(root, n).replace(os.sep, "/"))
            if m:
                files[m[1]][(m[2], m[3])] = os.path.join(root, n)
    assert len(files) == N_SESSIONS, sorted(files)
    rows = []
    for sess, fs in sorted(files.items()):
        stems = sorted({k[0] for k in fs})
        assert len(stems) == 6 and all((s, e) in fs for s in stems for e in ("wav", "TextGrid")), (sess, stems)
        assert sum(s.startswith("DA") for s in stems) == 2 and FAR in stems, (sess, stems)
        for stem in stems:
            if stem.startswith("DX") and stem != FAR:
                continue
            info = sf.info(fs[(stem, "wav")])
            assert (info.samplerate, info.channels, info.subtype) == (SR, 1, "PCM_16"), (sess, stem)
            total, ivs = read_textgrid(fs[(stem, "TextGrid")])
            assert abs(total - info.duration) <= 0.01, (sess, stem)
            for iv in ivs:
                if not iv["text"].strip():
                    continue
                assert 0 <= iv["start"] < iv["end"] <= total + 0.01, (sess, stem, iv)
                rows.append({"id": f"eval1-{sess}-{stem}-{iv['tier']}-{iv['ordinal']:04d}", "session": sess, "channel": stem,
                             "view": "far" if stem == FAR else "near", "speaker": iv["tier"], "start": iv["start"],
                             "end": iv["end"], "text": iv["text"].strip(), "text_raw": iv["text"], "src": fs[(stem, "wav")]})
    assert len({r["id"] for r in rows}) == len(rows)
    by_key = collections.defaultdict(list)
    for r in rows:
        by_key[(r["session"], r["speaker"], round(r["start"], 3), round(r["end"], 3), r["text"])].append(r)
    return [r for v in by_key.values() if len(v) == 2 and {x["view"] for x in v} == {"far", "near"} for r in v]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--src", required=True); ap.add_argument("--root", required=True)
    ap.add_argument("--jobs", type=int, default=8); a = ap.parse_args()
    kept = index(a.src)
    for view in ("far", "near"):
        leaf = leaf_path(a.root, f"aishell5/zh/test/eval1/{view}")
        by_src = collections.defaultdict(list)
        for r in kept:
            if r["view"] == view:
                by_src[r["src"]].append(r)

        def cut(item):
            path, rs = item; out = []
            with sf.SoundFile(path) as f:
                for r in sorted(rs, key=lambda r: (r["start"], r["id"])):
                    s, e = round(r["start"] * SR), round(r["end"] * SR)
                    f.seek(s); x = f.read(e - s, dtype="int16"); assert len(x) == e - s, r["id"]
                    rel = f"audio/{r['id']}.flac"; write_flac(os.path.join(leaf, rel), x)
                    out.append({"id": r["id"], "audio_filepath": rel, "duration": (e - s) / SR, "text": r["text"], "lang": "zh",
                                "session": r["session"], "channel": r["channel"], "speaker": r["speaker"],
                                "start": r["start"], "end": r["end"], "text_raw": r["text_raw"]})
            return out

        with ThreadPoolExecutor(a.jobs) as ex:
            write_manifest(leaf, [x for xs in ex.map(cut, sorted(by_src.items())) for x in xs], N_KEPT)


if __name__ == "__main__":
    main()
