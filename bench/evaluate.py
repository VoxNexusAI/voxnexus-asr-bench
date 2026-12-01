"""Scoring: predictions + manifests -> per-leaf error rates -> benchmark report."""
import glob
import json
import os
import re

from bench import benchmark, data, langs, score


def read_predictions(preds_dir: str, leaf: str) -> dict:
    """Merge the shard files of one leaf. Every shard 0..N-1 must be present (a crashed shard must not
    silently shrink the test set)."""
    d = os.path.join(preds_dir, *leaf.split("/"))
    files = glob.glob(os.path.join(d, "pred.*-of-*.jsonl"))
    if not files:
        raise FileNotFoundError(f"{leaf}: no predictions in {d}")
    ns = {int(re.search(r"-of-(\d+)\.jsonl$", f).group(1)) for f in files}
    if len(ns) != 1:
        raise ValueError(f"{leaf}: shard files from different shard counts {sorted(ns)}; remove the stale ones")
    n = ns.pop()
    have = {int(re.search(r"pred\.(\d+)-of-", f).group(1)) for f in files}
    if have != set(range(n)):
        raise ValueError(f"{leaf}: missing shards {sorted(set(range(n)) - have)} of {n}")
    preds = {}
    for f in files:
        for line in open(f, encoding="utf-8"):
            if line.strip():
                x = json.loads(line)
                if x["id"] in preds:
                    raise ValueError(f"{leaf}: id {x['id']} predicted twice")
                preds[x["id"]] = x
    return preds


def score_leaf(lang, rows, preds, exact=False) -> dict:
    all_ids = {r["id"] for r in rows}
    n_short = sum(r["duration"] < data.MIN_AUDIO_S for r in rows)
    rows = [r for r in rows if r["duration"] >= data.MIN_AUDIO_S]
    missing = [r["id"] for r in rows if r["id"] not in preds]
    extra = set(preds) - all_ids      # a prediction for a too-short utterance is ignored, not an error
    if missing or extra:
        raise ValueError(f"predictions do not match the manifest: {len(missing)} missing, {len(extra)} unknown ids")
    L = langs.get(lang)
    refs, hyps, empty = [], [], 0
    for r in rows:
        nr = L.normalize(r["text"])
        if not nr.strip():          # e.g. a reference that is only "um": nothing to score against
            empty += 1
            continue
        refs.append(nr); hyps.append(L.normalize(preds[r["id"]]["pred"]))
    errors, n_ref = score.count_errors(refs, hyps, L.merge_compounds, exact)
    audio = sum(r["duration"] for r in rows)
    t = sum(preds[r["id"]].get("time") or 0.0 for r in rows)
    return {"score": round(100 * errors / n_ref, 2) if n_ref else 0.0, "errors": errors, "ref_tokens": n_ref,
            "n": len(refs), "n_empty_ref": empty, "n_too_short": n_short, "hours": round(audio / 3600, 3), "rtfx": round(audio / t, 1) if t else None}


def evaluate(bench_name, root, preds_dir, exact=False, leaves=None) -> dict:
    """Score every leaf (or only ``leaves``: then no aggregate is computed, since a partial mean is not the score)."""
    bench = benchmark.load(bench_name)
    detail = {}
    for leaf in leaves or bench.leaves:
        detail[leaf] = score_leaf(bench.lang, data.read_manifest(root, leaf), read_predictions(preds_dir, leaf), exact)
        print(f"[score] {leaf}: {bench.metric} {detail[leaf]['score']}", flush=True)
    if leaves:
        return {"benchmark": bench.name, "metric": bench.metric, "partial": True, "leaf_detail": detail, "exact": exact}
    rep = benchmark.aggregate(bench, {k: v["score"] for k, v in detail.items()})
    rep["leaf_detail"] = detail
    rep["exact"] = exact
    rep["run"] = provenance(preds_dir, bench.lang)
    return rep


def provenance(preds_dir, lang) -> dict:
    """The recipe and the environment records that ``bench run`` left in the predictions directory."""
    out = {"recipe": None, "environments": []}
    p = os.path.join(preds_dir, f"recipe.{lang}.json")
    if os.path.exists(p):
        out["recipe"] = json.load(open(p, encoding="utf-8"))
    for f in sorted(glob.glob(os.path.join(preds_dir, "env", f"{lang}.shard*.json"))):
        out["environments"].append({"file": os.path.basename(f), **json.load(open(f, encoding="utf-8"))})
    return out


def markdown(rep: dict) -> str:
    m = rep["metric"]
    lines = [f"# {rep.get('title') or rep['benchmark']}", "", f"version: {rep.get('version', '')}", "", f"**{m} {rep['score']:.2f}** (mean of {rep['n_components']} components)", "",
             f"| group | component | {m} |", "|---|---|---:|"]
    for g, gr in rep["groups"].items():
        lines.append(f"| **{g}** | | **{gr['score']:.2f}** |")
        for c, cr in gr["components"].items():
            lines.append(f"| | {c} | {cr['score']:.2f} |")
    return "\n".join(lines) + "\n"
