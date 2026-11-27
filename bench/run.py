"""Inference: run one model (a recipe) over the leaves of a benchmark and write raw predictions.

Output per leaf: ``<out>/<leaf>/pred.<i>-of-<N>.jsonl`` with ``{"id", "pred", "duration", "time"}`` per
utterance (``pred`` is the raw model output; normalization happens only at scoring time, so a new
normalizer never needs a re-run). Shards are interleaved over duration-sorted utterances, so each shard
gets a similar amount of audio. A finished shard file is never recomputed (delete it to redo).

Provenance: ``<out>/recipe.<lang>.json`` pins the resolved recipe (a later process with different settings is
refused), and every process adds ``<out>/env/<lang>.shard<i>-of-<N>.<time>.json`` (Python, package versions,
repository commit, GPUs). ``score`` copies both into the report.
"""
import importlib
import json
import os
import platform
import shutil
import subprocess
import time

import yaml

from bench import benchmark, chunk, data


def load_recipe(path: str, lang: str) -> dict:
    r = yaml.safe_load(open(path, encoding="utf-8"))
    per_lang = (r.get("langs") or {}).get(lang)
    if r.get("langs") and per_lang is None:
        raise ValueError(f"recipe {path} does not support language {lang!r}")
    args = {**(r.get("args") or {}), **((per_lang or {}).get("args") or {})}
    out = {k: v for k, v in r.items() if k not in ("langs", "args")}
    out.update({k: v for k, v in (per_lang or {}).items() if k != "args"})
    out["args"] = args
    out.setdefault("chunk_length_s", 30.0)
    out.setdefault("batch_size", 16)
    out.setdefault("max_batch_audio_s", 480.0)
    return out


def load_adapter(name: str, args: dict):
    mod = importlib.import_module(f"adapters.{name}")
    return mod.Adapter(**args)


def _batches(segs, batch_size, max_batch_audio_s):
    """Indices of segments, sorted by length, cut into batches capped by count and by total audio."""
    order = sorted(range(len(segs)), key=lambda i: len(segs[i][1]))
    out, cur, cur_s = [], [], 0.0
    for i in order:
        d = len(segs[i][1]) / data.SR
        if cur and (len(cur) >= batch_size or (max_batch_audio_s and cur_s + d > max_batch_audio_s)):
            out.append(cur); cur, cur_s = [], 0.0
        cur.append(i); cur_s += d
    if cur:
        out.append(cur)
    return out


def run_leaf(adapter, recipe, root, leaf, lang, out_dir, shard, n_shards):
    dst = os.path.join(out_dir, *leaf.split("/"), f"pred.{shard}-of-{n_shards}.jsonl")
    if os.path.exists(dst):
        print(f"[run] {leaf} shard {shard}/{n_shards}: done already", flush=True)
        return
    rows = [r for r in data.read_manifest(root, leaf) if r["duration"] >= data.MIN_AUDIO_S]
    rows = sorted(rows, key=lambda r: (r["duration"], r["id"]))[shard::n_shards]
    t_leaf = time.time()
    # Load at most ~block_s seconds of audio at a time so hour-long recordings do not exhaust memory.
    block_s, results, i = float(recipe.get("block_audio_s", 3600)), [], 0
    while i < len(rows):
        block, acc = [], 0.0
        while i < len(rows) and (not block or acc + rows[i]["duration"] <= block_s):
            block.append(rows[i]); acc += rows[i]["duration"]; i += 1
        segs = []                                   # (utterance index in block, audio)
        for k, r in enumerate(block):
            for piece in chunk.split(data.load_audio(root, leaf, r), data.SR, recipe["chunk_length_s"]):
                segs.append((k, piece))
        texts, times = [""] * len(segs), [0.0] * len(segs)
        for b in _batches(segs, recipe["batch_size"], recipe["max_batch_audio_s"]):
            t0 = time.time()
            out = adapter.transcribe([segs[j][1] for j in b], data.SR, lang)
            if len(out) != len(b):
                raise RuntimeError(f"adapter returned {len(out)} transcripts for {len(b)} inputs")
            share = (time.time() - t0) / len(b)
            for j, t in zip(b, out):
                texts[j], times[j] = t, share
        per = [([], 0.0) for _ in block]
        for (k, _), t, s in zip(segs, texts, times):
            per[k][0].append(t); per[k] = (per[k][0], per[k][1] + s)
        for r, (ts, s) in zip(block, per):
            results.append({"id": r["id"], "pred": chunk.join(ts), "duration": r["duration"], "time": round(s, 4)})
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    with open(dst + ".part", "w", encoding="utf-8") as f:
        for x in results:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    os.replace(dst + ".part", dst)
    audio = sum(r["duration"] for r in rows); wall = time.time() - t_leaf
    print(f"[run] {leaf} shard {shard}/{n_shards}: {len(rows)} utts, {audio / 3600:.2f} h, RTFx {audio / max(wall, 1e-9):.0f}", flush=True)


#: Packages whose version can change the transcripts; the installed ones are recorded with every run.
PACKAGES = ("numpy", "soundfile", "torch", "torchaudio", "transformers", "nemo_toolkit", "funasr", "sherpa-onnx",
            "onnxruntime", "onnxruntime-gpu", "kaldialign", "rapidfuzz", "zhconv", "regex")


def environment() -> dict:
    """Where and with what a run was made: Python, installed package versions, repository commit, GPUs."""
    from importlib import metadata
    pk = {}
    for name in PACKAGES:
        try:
            pk[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            pass

    def cmd(*args):
        try:
            r = subprocess.run(args, capture_output=True, text=True, timeout=20)
            return r.stdout.strip() if r.returncode == 0 else None
        except (OSError, subprocess.TimeoutExpired):
            return None
    git = shutil.which("git")
    commit = cmd(git, "-C", benchmark.ROOT, "rev-parse", "HEAD") if git else None
    dirty = bool(cmd(git, "-C", benchmark.ROOT, "status", "--porcelain")) if commit else None
    if commit is None:                      # no usable git (e.g. inside a container): read .git directly
        commit = _read_git_head(os.path.join(benchmark.ROOT, ".git"))
    smi = shutil.which("nvidia-smi")
    gpus = cmd(smi, "--query-gpu=name,driver_version", "--format=csv,noheader") if smi else None
    return {"time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "python": platform.python_version(), "platform": platform.platform(),
            "packages": pk, "git_commit": commit, "git_dirty": dirty, "gpus": gpus.splitlines() if gpus else [],
            "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES")}


def _read_git_head(git_dir):
    try:
        head = open(os.path.join(git_dir, "HEAD")).read().strip()
        if not head.startswith("ref: "):
            return head
        ref = head[5:]
        p = os.path.join(git_dir, ref)
        if os.path.exists(p):
            return open(p).read().strip()
        for line in open(os.path.join(git_dir, "packed-refs")):
            if line.strip().endswith(" " + ref):
                return line.split()[0]
    except OSError:
        pass
    return None


def _pin_recipe(out_dir, lang, record):
    """The first process writes ``recipe.<lang>.json``; every later one (other shards, resumed runs) must resolve to
    the same recipe, otherwise predictions made with different settings would end up in one directory."""
    path = os.path.join(out_dir, f"recipe.{lang}.json")
    if not os.path.exists(path):
        tmp = f"{path}.{os.getpid()}.part"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(record, f, ensure_ascii=False, indent=2)
        try:
            os.link(tmp, path)              # atomic: exactly one concurrent process creates it
        except FileExistsError:
            pass
        except OSError:                     # file system without hard links
            if not os.path.exists(path):
                os.replace(tmp, path)
        if os.path.exists(tmp):
            os.remove(tmp)
    with open(path, encoding="utf-8") as f:
        have = json.load(f)
    if have["resolved"] != record["resolved"] or have["benchmark"] != record["benchmark"]:
        raise RuntimeError(f"{out_dir} holds predictions made with a different recipe or benchmark ({path}); "
                           "use a new --out directory, or delete the old one to start over")


def run(recipe_path, bench_name, root, out_dir, shard=0, n_shards=1, leaves=None):
    bench = benchmark.load(bench_name)
    recipe = load_recipe(recipe_path, bench.lang)
    os.makedirs(out_dir, exist_ok=True)
    # JSON round trip, so that the comparison with an existing file sees the same types (tuples -> lists, ...)
    record = json.loads(json.dumps({"recipe": recipe_path, "resolved": recipe, "benchmark": bench.name}, ensure_ascii=False))
    _pin_recipe(out_dir, bench.lang, record)
    env_dir = os.path.join(out_dir, "env"); os.makedirs(env_dir, exist_ok=True)
    with open(os.path.join(env_dir, f"{bench.lang}.shard{shard}-of-{n_shards}.{int(time.time())}.json"), "w") as f:
        json.dump(environment(), f, ensure_ascii=False, indent=2)
    adapter = load_adapter(recipe["adapter"], recipe["args"])
    for leaf in leaves or bench.leaves:
        run_leaf(adapter, recipe, root, leaf, bench.lang, out_dir, shard, n_shards)
