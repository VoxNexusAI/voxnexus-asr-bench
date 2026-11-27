"""ASCEND test -> leaf `ascend/zh/test`.

Source: Hugging Face `CAiRE/ASCEND` at revision 737e9800ae31be9932ba8464c80366559bd28424 (CC BY-SA 4.0), file
`main/test-00000-of-00001.parquet`. Spontaneous Mandarin-English code-switched conversations recorded in Hong Kong.

Rules:
* one utterance per row (1,315), audio as published (16 kHz mono);
* reference = `transcription`, unchanged; id = the dataset's `id`.

Usage: python corpora/ascend/prepare.py --src <test-00000-of-00001.parquet> --root <data root>
"""
import argparse
import io
import os
import sys

import soundfile as sf

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from bench.prep import SR, leaf_path, write_flac, write_manifest  # noqa: E402

N_TEST = 1315


def main():
    import pyarrow.parquet as pq
    ap = argparse.ArgumentParser(); ap.add_argument("--src", required=True); ap.add_argument("--root", required=True)
    a = ap.parse_args()
    leaf, rows = leaf_path(a.root, "ascend/zh/test"), []
    for r in pq.read_table(a.src).to_pylist():
        pcm, sr = sf.read(io.BytesIO(r["audio"]["bytes"]), dtype="int16")
        assert sr == SR and pcm.ndim == 1, r["id"]
        rel = f"audio/{r['id']}.flac"; write_flac(os.path.join(leaf, rel), pcm)
        rows.append({"id": r["id"], "audio_filepath": rel, "duration": len(pcm) / SR, "text": r["transcription"],
                     "lang": "zh", "language": r["language"], "speaker": str(r["original_speaker_id"]),
                     "session": str(r["session_id"]), "topic": r["topic"]})
    write_manifest(leaf, rows, N_TEST)


if __name__ == "__main__":
    main()
