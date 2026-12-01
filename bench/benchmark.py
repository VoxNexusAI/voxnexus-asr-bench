"""Benchmark definitions (``benchmarks/<name>.yaml``) and score aggregation."""
import os
import statistics
from dataclasses import dataclass

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@dataclass
class Benchmark:
    name: str
    version: str
    lang: str
    metric: str
    groups: dict            # group -> component -> [leaf id]
    fingerprints: dict      # leaf id -> {"n": int, "seconds": float, "ref_sha256": str, "audio_sha256": str}
    audio_tool_dependent: tuple = ()    # leaf prefixes whose audio may differ by a few samples between library versions
    title: str = ""                     # display name (e.g. "Open VN Mandarin"); `name` is the command-line id

    @property
    def components(self) -> dict:
        return {c: leaves for g in self.groups.values() for c, leaves in g.items()}

    @property
    def leaves(self) -> list:
        return [x for leaves in self.components.values() for x in leaves]


def _path(name_or_path: str) -> str:
    return name_or_path if name_or_path.endswith(".yaml") else os.path.join(ROOT, "benchmarks", f"{name_or_path}.yaml")


def load(name_or_path: str) -> Benchmark:
    path = _path(name_or_path)
    d = yaml.safe_load(open(path, encoding="utf-8"))
    b = Benchmark(d["name"], d["version"], d["lang"], d["metric"], d["groups"], d.get("fingerprints") or {},
                  tuple(d.get("audio_tool_dependent") or ()), d.get("title") or d["name"])
    seen = set()
    for x in b.leaves:
        assert x not in seen, f"{b.name}: leaf {x} listed twice"
        seen.add(x)
    return b


def write_fingerprints(name_or_path: str, new: dict) -> None:
    """Merge leaf fingerprints into the yaml, keeping its leading comment block."""
    path = _path(name_or_path)
    text = open(path, encoding="utf-8").read()
    head = "".join(line for line in text.splitlines(keepends=True) if line.startswith("#")) if text.startswith("#") else ""
    d = yaml.safe_load(text)
    unknown = set(new) - {x for g in d["groups"].values() for v in g.values() for x in v}
    if unknown:
        raise ValueError(f"not leaves of {d['name']}: {sorted(unknown)}")
    fp = dict(d.get("fingerprints") or {})
    for leaf, v in new.items():
        old = fp.get(leaf) or {}
        keep = "audio_sha256" not in v and "audio_sha256" in old and all(old.get(k) == v.get(k) for k in ("n", "seconds", "ref_sha256"))
        fp[leaf] = {**v, "audio_sha256": old["audio_sha256"]} if keep else dict(v)   # stale audio pins are dropped
    d["fingerprints"] = {k: fp[k] for k in sorted(fp)}
    with open(path, "w", encoding="utf-8") as f:
        f.write(head)
        yaml.safe_dump(d, f, allow_unicode=True, sort_keys=False, width=200)


def _mean2(xs):
    return round(statistics.mean(xs), 2)


def aggregate(bench: Benchmark, leaf_scores: dict) -> dict:
    """leaf id -> score (already rounded to 2 decimals) => nested report.

    Every leaf of the benchmark must be present: a missing leaf is an error, never silently skipped
    (a mean over fewer components is a different number that looks just as plausible)."""
    missing = [x for x in bench.leaves if x not in leaf_scores]
    if missing:
        raise ValueError(f"{bench.name}: {len(missing)} leaves have no score, e.g. {missing[:3]}")
    groups, all_components = {}, []
    for g, comps in bench.groups.items():
        rows = {}
        for c, leaves in comps.items():
            score = _mean2([leaf_scores[x] for x in leaves])
            rows[c] = {"score": score, "leaves": {x: leaf_scores[x] for x in leaves}}
            all_components.append(score)
        groups[g] = {"score": _mean2([r["score"] for r in rows.values()]), "components": rows}
    return {"benchmark": bench.name, "title": bench.title, "version": bench.version, "metric": bench.metric, "score": _mean2(all_components),
            "n_components": len(all_components), "groups": groups}
