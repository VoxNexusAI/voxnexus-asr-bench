"""URGENT 2024 non-blind test, noisy audio -> leaf `urgent2024/en/test/noisy`.

Source: Hugging Face `urgent-challenge/urgent2024_official` at revision 231e4514 (CC BY-NC-SA 4.0; speech, noise
and RIR sources carry their own licenses, see the README there), file
`data/test_nonblind/test_nonblind-00000-of-00001.parquet` (1,000 rows; on the Hub this config is called the
validation split, but it is the challenge's non-blind test).

Rules (as the Open ASR Leaderboard's `prepare_urgent2024.py`):
* one utterance per row, the `noisy_audio` column (synthetic noise, reverberation and other distortions);
* reference = `transcript` with only the parenthesis characters `(` `)` removed (their content kept);
* audio = the embedded mono WAV (16-48 kHz) as float32, resampled to 16 kHz with `scipy.signal.resample_poly`,
  clipped to [-1, 1] and quantized to 16-bit (needs scipy);
* id = the dataset's `id`.

Usage: python corpora/urgent2024/prepare.py --src <test_nonblind parquet> --root <data root>
"""
import argparse
import io
import os
import re
import sys

import numpy as np
import soundfile as sf

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from bench.prep import SR, leaf_path, write_flac, write_manifest  # noqa: E402

N_TEST = 1000


def main():
    import pyarrow.parquet as pq
    from scipy.signal import resample_poly
    ap = argparse.ArgumentParser(); ap.add_argument("--src", required=True); ap.add_argument("--root", required=True)
    a = ap.parse_args()
    leaf, rows = leaf_path(a.root, "urgent2024/en/test/noisy"), []
    for r in pq.read_table(a.src).to_pylist():
        assert r["transcript"] and r["transcript"] != "<not-available>", r["id"]
        x, sr = sf.read(io.BytesIO(r["noisy_audio"]["bytes"]), dtype="float32")
        assert x.ndim == 1, r["id"]
        if sr != SR:
            g = np.gcd(int(sr), SR)
            x = resample_poly(x, SR // g, int(sr) // g).astype(np.float32)
        buf = io.BytesIO(); sf.write(buf, np.clip(x, -1.0, 1.0), SR, format="WAV", subtype="PCM_16"); buf.seek(0)
        pcm, _ = sf.read(buf, dtype="int16")
        rel = f"audio/{r['id']}.flac"; write_flac(os.path.join(leaf, rel), pcm)
        rows.append({"id": r["id"], "audio_filepath": rel, "duration": len(pcm) / SR, "lang": "en",
                     "text": re.sub(r"[()]", "", r["transcript"]), "text_raw": r["transcript"],
                     "snr_db": round(float(r["snr_dB"]), 2), "source_sr": int(sr)})
    write_manifest(leaf, rows, N_TEST)


if __name__ == "__main__":
    main()
