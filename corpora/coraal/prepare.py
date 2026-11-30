"""CORAAL -> leaves `coraal/en/test/<site>` for atl dca dcb dta les prv roc vld (whole interviews, long-form; one
component).

Source: the Corpus of Regional African American Language (https://oraal.github.io/coraal, CC BY-NC-SA 4.0) as packaged
on Hugging Face by `bezzam/coraal` at revision 76417d96197aa8bfa419eb5cc7637dab2f75cba0: `<SITE>/test-*.parquet`, one
row per interview file with its full transcript (the Open ASR Leaderboard long-form CORAAL).

Rules:
* one utterance per row (interview recording), reference = `text` with surrounding white space stripped;
* audio = the 44.1 kHz WAV as float32 (channels averaged if any), resampled to 16 kHz with soxr (quality HQ) and
  padded/trimmed to ceil(n * 16000 / sr) samples (as librosa.resample), quantized to 16-bit; resampling is
  implementation-dependent (the reference runs used soxr 1.1.0): audio_sha256 pins the samples, but another build can change a few of them; `verify --audio` then warns instead of failing;
* id = `file_id` (e.g. ATL_se0_ag2_m_02_1).

Usage: python corpora/coraal/prepare.py --src <snapshot dir with ATL/ DCA/ ...> --root <data root> [--sites atl ...]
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

SITES = "atl dca dcb dta les prv roc vld".split()


def main():
    import pyarrow.parquet as pq
    import soxr
    ap = argparse.ArgumentParser(); ap.add_argument("--src", required=True); ap.add_argument("--root", required=True)
    ap.add_argument("--sites", nargs="*", default=SITES); a = ap.parse_args()
    for site in a.sites:
        leaf, rows = leaf_path(a.root, f"coraal/en/test/{site}"), []
        for f in sorted(glob.glob(os.path.join(a.src, site.upper(), "test-*.parquet"))):
            for batch in pq.ParquetFile(f).iter_batches(batch_size=1, columns=["audio", "text", "file_id", "Gender", "Age.Group"]):
                r = batch.to_pylist()[0]
                x, sr = sf.read(io.BytesIO(r["audio"]["bytes"]), dtype="float32", always_2d=False)
                if x.ndim > 1:
                    x = x.mean(axis=1)
                if sr != SR:
                    n = int(np.ceil(len(x) * SR / sr))
                    x = soxr.resample(x, sr, SR, quality="soxr_hq")
                    x = np.pad(x, (0, max(0, n - len(x))))[:n]
                buf = io.BytesIO(); sf.write(buf, x, SR, format="WAV", subtype="PCM_16"); buf.seek(0)
                pcm, _ = sf.read(buf, dtype="int16")
                rid = r["file_id"]
                rel = f"audio/{rid}.flac"; write_flac(os.path.join(leaf, rel), pcm)
                rows.append({"id": rid, "audio_filepath": rel, "duration": len(pcm) / SR, "text": r["text"].strip(), "lang": "en",
                             "gender": r.get("Gender"), "age_group": r.get("Age.Group")})
        write_manifest(leaf, rows)


if __name__ == "__main__":
    main()
