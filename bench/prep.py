"""Helpers shared by ``corpora/<name>/prepare.py``: write FLAC and manifests, parse Praat TextGrids."""
import json
import os
import re

import numpy as np
import soundfile as sf

SR = 16000


def leaf_path(root: str, leaf: str) -> str:
    return os.path.join(root, *leaf.split("/"))


def write_flac(path: str, pcm: np.ndarray) -> None:
    """16-bit PCM, mono, 16 kHz. Read back and compared sample by sample before it is kept."""
    assert pcm.dtype == np.int16 and pcm.ndim == 1, (pcm.dtype, pcm.shape)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".part.flac"
    sf.write(tmp, pcm, SR, format="FLAC", subtype="PCM_16")
    back, sr = sf.read(tmp, dtype="int16")
    assert sr == SR and np.array_equal(back, pcm), path
    os.replace(tmp, path)


def write_manifest(leaf_dir: str, rows: list, expect_n: int = None):
    """Rows must carry ``audio_filepath`` relative to ``leaf_dir``. Written sorted by id."""
    os.makedirs(leaf_dir, exist_ok=True)
    rows = sorted(rows, key=lambda r: r["id"])
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError(f"{leaf_dir}: duplicate ids")
    if expect_n is not None and len(rows) != expect_n:
        raise ValueError(f"{leaf_dir}: expected {expect_n} utterances, built {len(rows)}")
    with open(os.path.join(leaf_dir, "manifest.jsonl"), "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[prepare] {leaf_dir}: {len(rows):,} utterances, {sum(r['duration'] for r in rows) / 3600:.3f} h", flush=True)


_ITEM = re.compile(r"(?=^\s*item \[\d+\]:)", re.M)
_INTERVAL = re.compile(r'intervals \[(\d+)\]:\s*xmin\s*=\s*([-0-9.eE+]+)\s*xmax\s*=\s*([-0-9.eE+]+)\s*'
                       r'text\s*=\s*"((?:[^"]|"")*)"', re.S)


def read_textgrid(path: str):
    """Praat long-format TextGrid -> (total seconds, [{tier, ordinal, start, end, text}]).
    Texts may contain real newlines, so this is not line-based. Fails if a tier's interval count does not close."""
    content = open(path, encoding="utf-8-sig").read()
    head = content.split("item []:", 1)[0]
    total = float(re.search(r"^xmax\s*=\s*([-0-9.eE+]+)", head, re.M).group(1))
    out = []
    for part in _ITEM.split(content):
        name = re.search(r'\bname\s*=\s*"([^"]*)"', part)
        if not name:
            continue
        size = re.search(r"intervals:\s*size\s*=\s*(\d+)", part)
        ivs = _INTERVAL.findall(part)
        if not size or len(ivs) != int(size.group(1)):
            raise ValueError(f"{path} / {name.group(1)}: interval count does not match the tier header")
        for o, s, e, t in ivs:
            out.append({"tier": name.group(1), "ordinal": int(o), "start": float(s), "end": float(e), "text": t.replace('""', '"')})
    return total, out
