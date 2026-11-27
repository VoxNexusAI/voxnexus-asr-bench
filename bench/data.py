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


def audio_fingerprint(root: str, leaf: str, rows: list[dict] = None) -> str:
    """sha256 over the decoded 16-bit samples of every utterance (sorted by id). FLAC is lossless, so this pins the
    audio itself: any difference in how the evaluation data was built (cutting, channel, resampling) shows up."""
    h = hashlib.sha256()
    for r in sorted(rows if rows is not None else read_manifest(root, leaf), key=lambda r: r["id"]):
        x, sr = sf.read(os.path.join(leaf_dir(root, leaf), r["audio_filepath"]), dtype="int16", always_2d=False)
        if sr != SR or x.ndim != 1:
            raise ValueError(f"{leaf}/{r['id']}: expected {SR} Hz mono, got {sr} Hz shape {x.shape}")
        h.update(r["id"].encode("utf-8") + b"\0" + len(x).to_bytes(8, "little") + np.ascontiguousarray(x, dtype="<i2").tobytes())
    return h.hexdigest()


def audio_fingerprints(root: str, leaves: list[str], workers: int = 8) -> dict:
    """leaf -> audio sha256 (or the exception), computed in parallel."""
    from concurrent.futures import ProcessPoolExecutor
    out = {}
    with ProcessPoolExecutor(max(1, workers)) as ex:
        futs = {leaf: ex.submit(audio_fingerprint, root, leaf) for leaf in leaves}
        for leaf, f in futs.items():
            try:
                out[leaf] = f.result()
            except Exception as e:          # reported per leaf by the caller
                out[leaf] = e
    return out


def verify(bench, root: str, audio: bool = False, workers: int = 8) -> tuple[list[str], list[str]]:
    """Compare every leaf on disk with the benchmark's fingerprints. Returns (problems, warnings); no problems = OK.

    Without ``audio`` only the manifests are read (ids, references, durations; seconds). With ``audio`` every file
    is also decoded and its samples compared with ``audio_sha256`` (reads all the audio once). For leaves under
    ``bench.audio_tool_dependent`` an audio mismatch is a warning: their samples depend on library versions."""
    problems, warnings, ok = [], [], []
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
        else:
            ok.append(leaf)
    if audio:
        missing = [x for x in ok if "audio_sha256" not in bench.fingerprints[x]]
        problems += [f"{x}: no audio_sha256 in {bench.name}" for x in missing]
        got = audio_fingerprints(root, [x for x in ok if x not in missing], workers)
        for leaf, h in got.items():
            if isinstance(h, Exception):
                problems.append(f"{leaf}: audio could not be read: {h}")
            elif h != bench.fingerprints[leaf]["audio_sha256"]:
                if leaf.startswith(tuple(bench.audio_tool_dependent)):
                    warnings.append(f"{leaf}: audio differs from the pinned samples; this corpus is resampled / decoded by a "
                                    "library whose output can change between versions (see the benchmark yaml header)")
                else:
                    problems.append(f"{leaf}: audio differs from the pinned samples (audio_sha256 mismatch)")
    return problems, warnings
