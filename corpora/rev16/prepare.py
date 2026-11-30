"""Rev16 -> leaf `rev16/en/test` (16 whole podcast episodes, long-form).

Source: Hugging Face `distil-whisper/rev16` at revision 3ebfc17809744754150a9ddda8f97044b133afd4, config `whisper_subset` (the 16 episodes the Whisper paper and the
Open ASR Leaderboard use; not `full` with 30), files `whisper_subset/test-0000{0,1}-of-00002-*.parquet`.
License: none stated on the Hugging Face dataset card (podcast audio and transcripts from Rev); use for evaluation only.

Rules:
* one utterance per episode; reference = `transcription` with surrounding white space stripped;
* audio = the embedded MP3 decoded by libsndfile to float32, channels averaged, resampled to 16 kHz with soxr
  (quality HQ) and padded/trimmed to ceil(n * 16000 / sr) samples (as librosa.resample), quantized to 16-bit. Decoding MP3 and
  resampling are implementation-dependent (the reference runs used libsndfile 1.2.2 and soxr 1.1.0): audio_sha256 pins the samples, but another build can change a few of them; `verify --audio` then warns instead of failing;
* id = `file_number`.

Usage: python corpora/rev16/prepare.py --src <dir with the whisper_subset parquets> --root <data root>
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

N_EPISODES = 16


def main():
    import pyarrow.parquet as pq
    import soxr
    ap = argparse.ArgumentParser(); ap.add_argument("--src", required=True); ap.add_argument("--root", required=True)
    a = ap.parse_args()
    leaf, rows = leaf_path(a.root, "rev16/en/test"), []
    for f in sorted(glob.glob(os.path.join(a.src, "*.parquet"))):
        for batch in pq.ParquetFile(f).iter_batches(batch_size=1):
            r = batch.to_pylist()[0]
            x, sr = sf.read(io.BytesIO(r["audio"]["bytes"]), dtype="float32", always_2d=False)
            if x.ndim > 1:
                x = x.mean(axis=1)
            if sr != SR:
                n = int(np.ceil(len(x) * SR / sr))                    # as librosa.resample(fix=True)
                x = soxr.resample(x, sr, SR, quality="soxr_hq")
                x = np.pad(x, (0, max(0, n - len(x))))[:n]
            buf = io.BytesIO(); sf.write(buf, x, SR, format="WAV", subtype="PCM_16"); buf.seek(0)
            pcm, _ = sf.read(buf, dtype="int16")
            rid = str(r["file_number"])
            rel = f"audio/{rid}.flac"; write_flac(os.path.join(leaf, rel), pcm)
            rows.append({"id": rid, "audio_filepath": rel, "duration": len(pcm) / SR, "lang": "en", "text": r["transcription"].strip(),
                         "show": r.get("show_title"), "episode": r.get("episode_title")})
    write_manifest(leaf, rows, N_EPISODES)


if __name__ == "__main__":
    main()
