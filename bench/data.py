"""Evaluation data on disk.

Layout: ``<root>/<dataset>/<lang>/<leaf>/manifest.jsonl`` plus the audio files it points to. A leaf id is
the path relative to ``<root>`` (e.g. ``aishell4/zh/test``). One manifest line per utterance, NeMo style:
``{"id", "audio_filepath" (relative to the manifest's directory), "duration" (s), "text", "lang", ...}``.
Audio is 16 kHz mono 16-bit FLAC.
"""
import hashlib
import json
import os

import numpy as np
import soundfile as sf

SR = 16000
#: Utterances shorter than this are neither run nor scored (no model can decode them; some crash).
MIN_AUDIO_S = 0.05


def leaf_dir(root: str, leaf: str) -> str:
    return os.path.join(root, *leaf.split("/"))


def read_manifest(root: str, leaf: str) -> list[dict]:
    path = os.path.join(leaf_dir(root, leaf), "manifest.jsonl")
    if not os.path.isfile(path):
        raise FileNotFoundError(f"{leaf}: no manifest at {path} (run the dataset's prepare.py first)")
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    ids = [r["id"] for r in rows]
    if len(set(ids)) != len(ids):
        raise ValueError(f"{leaf}: duplicate ids in manifest")
    return rows


def load_audio(root: str, leaf: str, row: dict) -> np.ndarray:
    x, sr = sf.read(os.path.join(leaf_dir(root, leaf), row["audio_filepath"]), dtype="float32", always_2d=False)
    if sr != SR or x.ndim != 1:
        raise ValueError(f"{leaf}/{row['id']}: expected {SR} Hz mono, got {sr} Hz shape {x.shape}")
    return x


def fingerprint(rows: list[dict]) -> dict:
    """What a leaf is pinned to: utterance count, total seconds, and sha256 over (id, reference) pairs."""
    h = hashlib.sha256()
    for r in sorted(rows, key=lambda r: r["id"]):
        h.update(json.dumps([r["id"], r["text"]], ensure_ascii=False).encode("utf-8") + b"\n")
    return {"n": len(rows), "seconds": round(sum(r["duration"] for r in rows), 3), "ref_sha256": h.hexdigest()}


def verify(bench, root: str) -> list[str]:
    """Compare every leaf on disk with the benchmark's fingerprints. Returns a list of problems (empty = OK)."""
    problems = []
    for leaf in bench.leaves:
        want = bench.fingerprints.get(leaf)
        try:
            got = fingerprint(read_manifest(root, leaf))
        except (FileNotFoundError, ValueError) as e:
            problems.append(str(e))
            continue
        if want is None:
            problems.append(f"{leaf}: not pinned in {bench.name} (no fingerprint)")
        elif got["n"] != want["n"] or got["ref_sha256"] != want["ref_sha256"] or abs(got["seconds"] - want["seconds"]) > 0.01:
            problems.append(f"{leaf}: fingerprint mismatch, expected {want}, got {got}")
    return problems
