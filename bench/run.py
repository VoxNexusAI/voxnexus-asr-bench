"""Inference: run one model (a recipe) over the leaves of a benchmark and write raw predictions.

Output per leaf: ``<out>/<leaf>/pred.<i>-of-<N>.jsonl`` with ``{"id", "pred", "duration", "time"}`` per
utterance (``pred`` is the raw model output; normalization happens only at scoring time, so a new
normalizer never needs a re-run). Shards are interleaved over duration-sorted utterances, so each shard
gets a similar amount of audio. A finished shard file is never recomputed (delete it to redo).
"""
import importlib
import json
import os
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


def run(recipe_path, bench_name, root, out_dir, shard=0, n_shards=1, leaves=None):
    bench = benchmark.load(bench_name)
    recipe = load_recipe(recipe_path, bench.lang)
    adapter = load_adapter(recipe["adapter"], recipe["args"])
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, f"recipe.{bench.lang}.json"), "w") as f:
        json.dump({"recipe": recipe_path, "resolved": recipe, "benchmark": bench.name}, f, ensure_ascii=False, indent=2)
    for leaf in leaves or bench.leaves:
        run_leaf(adapter, recipe, root, leaf, bench.lang, out_dir, shard, n_shards)
