"""Command line: python -m bench {verify,fingerprint,run,score} ..."""
import argparse
import json
import os
import sys


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m bench")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("verify", help="check prepared data against the benchmark fingerprints")
    p.add_argument("--benchmark", required=True); p.add_argument("--data", required=True)
    p.add_argument("--audio", action="store_true", help="also decode all audio and compare the samples (slow)")
    p.add_argument("--workers", type=int, default=8, help="processes for --audio")
    p = sub.add_parser("fingerprint", help="print fingerprints of prepared leaves (maintainers)")
    p.add_argument("--benchmark", required=True); p.add_argument("--data", required=True)
    p.add_argument("--leaves", nargs="*")
    p.add_argument("--audio", action="store_true", help="also compute audio_sha256 (decodes all audio)")
    p.add_argument("--workers", type=int, default=8, help="processes for --audio")
    p.add_argument("--write", action="store_true", help="store the fingerprints in the benchmark yaml")
    p = sub.add_parser("run", help="run a model recipe over a benchmark")
    p.add_argument("--recipe", required=True); p.add_argument("--benchmark", required=True)
    p.add_argument("--data", required=True); p.add_argument("--out", required=True)
    p.add_argument("--shard", default="0/1", help="i/N: this process handles shard i of N")
    p.add_argument("--leaves", nargs="*")
    p = sub.add_parser("score", help="score predictions and write report.json / report.md")
    p.add_argument("--benchmark", required=True); p.add_argument("--data", required=True)
    p.add_argument("--preds", required=True)
    p.add_argument("--exact", action="store_true", help="exact compound-merging DP for long-form (slow; audit)")
    p.add_argument("--leaves", nargs="*", help="score only these leaves (no aggregate)")
    a = ap.parse_args(argv)

    if a.cmd == "verify":
        from bench import benchmark, data
        problems, warnings = data.verify(benchmark.load(a.benchmark), a.data, a.audio, a.workers)
        for x in warnings:
            print("~~", x)
        for x in problems:
            print("!!", x)
        print("OK" if not problems else f"{len(problems)} problem(s)")
        return 0 if not problems else 1
    if a.cmd == "fingerprint":
        from bench import benchmark, data
        b = benchmark.load(a.benchmark)
        got = {}
        for leaf in a.leaves or b.leaves:
            try:
                got[leaf] = data.fingerprint(data.read_manifest(a.data, leaf))
            except FileNotFoundError as e:
                print("!!", e, file=sys.stderr)
        if a.audio:
            for leaf, h in data.audio_fingerprints(a.data, list(got), a.workers).items():
                if isinstance(h, Exception):
                    print("!!", leaf, h, file=sys.stderr); got.pop(leaf)
                else:
                    got[leaf]["audio_sha256"] = h
        for leaf, fp in got.items():
            print(json.dumps({leaf: fp}))
        if a.write and got:
            benchmark.write_fingerprints(a.benchmark, got)
        return 0
    if a.cmd == "run":
        from bench import run
        i, n = (int(x) for x in a.shard.split("/"))
        run.run(a.recipe, a.benchmark, a.data, a.out, i, n, a.leaves)
        return 0
    if a.cmd == "score":
        from bench import evaluate
        rep = evaluate.evaluate(a.benchmark, a.data, a.preds, a.exact, a.leaves)
        if rep.get("partial"):
            print(json.dumps({k: v["score"] for k, v in rep["leaf_detail"].items()}, indent=1))
            return 0
        with open(os.path.join(a.preds, f"report.{rep['benchmark']}.json"), "w") as f:
            json.dump(rep, f, ensure_ascii=False, indent=1)
        md = evaluate.markdown(rep)
        with open(os.path.join(a.preds, f"report.{rep['benchmark']}.md"), "w") as f:
            f.write(md)
        print(md)
        return 0


if __name__ == "__main__":
    sys.exit(main())
