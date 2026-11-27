"""Open ASR Leaderboard short-form sets -> leaves `open-asr-leaderboard/en/<config>/<split>`:
librispeech/test.clean, librispeech/test.other, spgispeech/test, ami_cleaned/test, gigaspeech_cleaned/test,
voxpopuli_cleaned_aa/test.

Source: Hugging Face `hf-audio/open-asr-leaderboard` (formerly `hf-audio/esb-datasets-test-only-sorted`) at revision
de79e57adf9983993bcc72586d7313460825f5eb, files `<config>/<split>-*.parquet`. Licenses follow the original corpora
(LibriSpeech CC BY 4.0, SPGISpeech Kensho user agreement, AMI CC BY 4.0, GigaSpeech Apache-2.0 / registration,
VoxPopuli CC0). The `*_cleaned` configs carry the leaderboard's corrected references.

Rules:
* one utterance per row, as published; reference = `text`, unchanged; id = the row's `id`;
* audio is 16 kHz mono; ami_cleaned and voxpopuli_cleaned_aa are stored as 32-bit float WAV whose samples are
  exact multiples of 1/32768, so they are converted to 16-bit losslessly (k = round(x * 32768); decoding gives
  back the same float values; the script asserts this).

Usage: python corpora/open-asr-leaderboard/prepare.py --src <snapshot dir> --root <data root> [--configs ...]
"""
import argparse
import glob
import io
import os
import sys

import numpy as np
import soundfile as sf

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from bench.prep import SR, leaf_path, write_flac, write_manifest  # noqa: E402

LEAVES = [("librispeech", "test.clean"), ("librispeech", "test.other"), ("spgispeech", "test"), ("ami_cleaned", "test"),
          ("gigaspeech_cleaned", "test"), ("voxpopuli_cleaned_aa", "test")]


def pcm16(raw):
    info = sf.info(io.BytesIO(raw))
    if info.subtype == "PCM_16":
        x, sr = sf.read(io.BytesIO(raw), dtype="int16")
    else:                                  # float WAV whose samples are exact multiples of 1/32768: lossless
        y, sr = sf.read(io.BytesIO(raw), dtype="float64")
        k = np.round(y * 32768)
        assert np.all(np.abs(y * 32768 - k) < 1e-6) and k.min() >= -32768 and k.max() <= 32767, "not 16-bit content"
        x = k.astype(np.int16)
    assert sr == SR and x.ndim == 1, (sr, x.shape)
    return x


def main():
    import pyarrow.parquet as pq
    ap = argparse.ArgumentParser(); ap.add_argument("--src", required=True); ap.add_argument("--root", required=True)
    ap.add_argument("--configs", nargs="*"); a = ap.parse_args()
    for config, split in LEAVES:
        if a.configs and config not in a.configs:
            continue
        leaf, rows = leaf_path(a.root, f"open-asr-leaderboard/en/{config}/{split}"), []
        files = sorted(glob.glob(os.path.join(a.src, config, f"{split}-*.parquet")))
        assert files, (config, split)
        for f in files:
            for batch in pq.ParquetFile(f).iter_batches(batch_size=256, columns=["id", "text", "audio"]):
                for r in batch.to_pylist():
                    x = pcm16(r["audio"]["bytes"])
                    rel = "audio/" + r["id"].replace("/", "_") + ".flac"
                    write_flac(os.path.join(leaf, rel), x)
                    rows.append({"id": r["id"], "audio_filepath": rel, "duration": len(x) / SR, "text": r["text"], "lang": "en"})
        write_manifest(leaf, rows)


if __name__ == "__main__":
    main()
