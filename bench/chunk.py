"""Long-form chunking.

Recordings longer than ``chunk_length_s`` are cut at the quietest 20 ms frame inside a window
[0.6 L, L] from the previous cut (L = chunk_length_s), decoded chunk by chunk, and the chunk transcripts
are joined with spaces. Recordings no longer than L are decoded whole. The best L depends on the model
(some models drop words on 30 s chunks), so every recipe states it.
"""
import numpy as np


def split(wav: np.ndarray, sr: int, chunk_length_s: float = 30.0, frame_ms: float = 20.0) -> list[np.ndarray]:
    max_s, target_s, min_s = chunk_length_s, max(1.0, chunk_length_s - 2), max(1.0, chunk_length_s * 0.6)
    wav = np.asarray(wav, dtype=np.float32)
    total, max_n = len(wav), int(max_s * sr)
    if total <= max_n:
        return [wav]
    fl = max(1, int(frame_ms / 1000.0 * sr))
    nf = total // fl
    energy = np.sqrt((wav[:nf * fl].reshape(nf, fl) ** 2).mean(axis=1) + 1e-9)
    min_n, tgt_n = int(min_s * sr), int(target_s * sr)
    out, start = [], 0
    while start < total:
        if total - start <= max_n:
            end = total
        else:
            lo, hi = start + min_n, min(start + max_n, total)
            f_lo, f_hi = lo // fl, max(lo // fl + 1, hi // fl)
            end = (f_lo + int(np.argmin(energy[f_lo:f_hi]))) * fl
            if end <= start:
                end = min(start + tgt_n, total)
        out.append(wav[start:end])
        start = end
    return out


def join(texts: list[str]) -> str:
    return " ".join(t.strip() for t in texts if t and t.strip()).strip()
