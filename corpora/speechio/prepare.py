"""SpeechIO ZH00001-ZH00026 -> leaves `speechio/zh/test/SPEECHIO_ASR_ZH000NN` (26 leaves, one component).

Source: Hugging Face `yuekai/speechio_test` at revision bdba6aa3daeddb2996eaa31c44bbdf633a07a31f (Apache-2.0 on
the mirror; the original SpeechColab leaderboard repository states no license). One parquet per test set:
`SPEECHIO_ASR_ZH000NN/test-00000-of-00001.parquet`. ZH00000 is not part of the benchmark.

Rules:
* one utterance per parquet row, all of them, audio and text as published (16 kHz mono);
* id = `<config>__<segment_id>`; reference = `text` unchanged.

Usage: python corpora/speechio/prepare.py --src <snapshot dir with SPEECHIO_ASR_ZH000NN/> --root <data root>
"""
import argparse
import io
import os
import sys

import soundfile as sf

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from bench.prep import SR, leaf_path, write_flac, write_manifest  # noqa: E402

CONFIGS = [f"SPEECHIO_ASR_ZH{i:05d}" for i in range(1, 27)]


def main():
    import pyarrow.parquet as pq
    ap = argparse.ArgumentParser(); ap.add_argument("--src", required=True); ap.add_argument("--root", required=True)
    a = ap.parse_args()
    for config in CONFIGS:
        leaf, rows = leaf_path(a.root, f"speechio/zh/test/{config}"), []
        pf = pq.ParquetFile(os.path.join(a.src, config, "test-00000-of-00001.parquet"))
        for batch in pf.iter_batches(batch_size=128, columns=["segment_id", "speaker", "text", "audio"]):
            for r in batch.to_pylist():
                rid = f"{config}__{r['segment_id']}"
                x, sr = sf.read(io.BytesIO(r["audio"]["bytes"]), dtype="float32")
                assert sr == SR and x.ndim == 1, rid
                buf = io.BytesIO(); sf.write(buf, x, SR, format="FLAC"); buf.seek(0)
                pcm, _ = sf.read(buf, dtype="int16")
                rel = f"audio/{rid}.flac"; write_flac(os.path.join(leaf, rel), pcm)
                rows.append({"id": rid, "audio_filepath": rel, "duration": len(pcm) / SR, "text": str(r["text"] or ""),
                             "lang": "zh", "speaker": str(r["speaker"] or "")})
        write_manifest(leaf, rows)


if __name__ == "__main__":
    main()
