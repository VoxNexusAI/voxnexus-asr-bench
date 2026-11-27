"""ChildMandarin test -> leaf `childmandarin/zh/test`.

Source: Hugging Face `BAAI/ChildMandarin` at revision 67a5579247989e071911b2e8d72952c2afd43ca3 (gated: accept the agreement
first), file `new_data/test.tar`.
Inside, every utterance is `test/<speaker>/<id>.{wav,json}`.
License: CC BY-NC-SA 4.0 (dataset card; non-commercial).

Rules:
* one utterance per wav (41 speakers, 4,152 utterances), whole file;
* reference = `text` of the matching json, unchanged (punctuation included);
* id = the json `id`.

Usage: python corpora/childmandarin/prepare.py --src <test.tar> --root <data root>
"""
import argparse
import io
import json
import os
import sys
import tarfile

import soundfile as sf

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from bench.prep import SR, leaf_path, write_flac, write_manifest  # noqa: E402

N_TEST = 4152


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--src", required=True); ap.add_argument("--root", required=True)
    a = ap.parse_args()
    wav, meta = {}, {}
    with tarfile.open(a.src) as tf:
        for m in tf:
            if m.isfile():
                stem = os.path.basename(m.name).rsplit(".", 1)[0]
                if m.name.endswith(".wav"):
                    wav[stem] = tf.extractfile(m).read()
                elif m.name.endswith(".json"):
                    meta[stem] = json.loads(tf.extractfile(m).read().decode("utf-8"))
    assert wav.keys() == meta.keys(), "wav and json files do not match"
    leaf, rows = leaf_path(a.root, "childmandarin/zh/test"), []
    for stem in sorted(wav):
        j = meta[stem]; assert j["id"] == stem, stem
        x, sr = sf.read(io.BytesIO(wav[stem]), dtype="int16"); assert sr == SR and x.ndim == 1, stem
        rel = f"audio/{stem}.flac"; write_flac(os.path.join(leaf, rel), x)
        rows.append({"id": stem, "audio_filepath": rel, "duration": len(x) / SR, "text": j["text"], "lang": "zh",
                     **{k: j.get(k) for k in ("speaker_id", "age", "gender", "accent", "location", "device")}})
    write_manifest(leaf, rows, N_TEST)


if __name__ == "__main__":
    main()
