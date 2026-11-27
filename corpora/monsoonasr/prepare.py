"""MonsoonASR (Open ASR Leaderboard en-IN, public split) -> leaf `monsoonasr/en/test`.

Source: Hugging Face `VoiceArena/MonsoonASR-Open-ASR-leaderboard-en-IN` at revision
bc1da7b42ef6e2853123c97bf6d22067e4802d11 (CC BY 4.0), the test parquets under `data/`. Spontaneous Indian English
from phones, 2,102 utterances. The leaderboard column may also include a private split that cannot be downloaded.

Rules:
* one utterance per row; rows with empty text would not be used (there are none);
* reference = `text`, surrounding white space stripped, otherwise unchanged;
* audio = the embedded 44.1 kHz WAV as float32, averaged to mono if needed, resampled to 16 kHz with
  `scipy.signal.resample_poly`, clipped to [-1, 1] and quantized to 16-bit (needs scipy);
* id = the dataset's `id`.

Usage: python corpora/monsoonasr/prepare.py --src <dir with the test parquets> --root <data root>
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

META = ("speaker_id", "gender", "native_state", "device_manufacturer")
N_TEST = 2102


def main():
    import pyarrow.parquet as pq
    from scipy.signal import resample_poly
    ap = argparse.ArgumentParser(); ap.add_argument("--src", required=True); ap.add_argument("--root", required=True)
    a = ap.parse_args()
    leaf, rows = leaf_path(a.root, "monsoonasr/en/test"), []
    for f in sorted(glob.glob(os.path.join(a.src, "*.parquet"))):
        for r in pq.read_table(f).to_pylist():
            text = (r.get("text") or "").strip()
            if not text or not (r.get("audio") or {}).get("bytes"):
                continue
            x, sr0 = sf.read(io.BytesIO(r["audio"]["bytes"]), dtype="float32")
            if x.ndim > 1:
                x = x.mean(1)
            if sr0 != SR:
                g = np.gcd(int(sr0), SR)
                x = resample_poly(x, SR // g, int(sr0) // g).astype(np.float32)
            buf = io.BytesIO(); sf.write(buf, np.clip(x, -1.0, 1.0), SR, format="WAV", subtype="PCM_16"); buf.seek(0)
            pcm, _ = sf.read(buf, dtype="int16")
            rid = str(r["id"])
            rel = f"audio/{rid}.flac"; write_flac(os.path.join(leaf, rel), pcm)
            rows.append({"id": rid, "audio_filepath": rel, "duration": len(pcm) / SR, "text": text, "lang": "en",
                         **{k: ("" if r.get(k) is None else str(r.get(k))) for k in META}})
    write_manifest(leaf, rows, N_TEST)


if __name__ == "__main__":
    main()
