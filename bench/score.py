"""Edit-distance scoring.

All inputs are already-normalized, space-separated token strings (see ``bench.langs``). The error rate
of a leaf is corpus-level: total errors / total reference tokens (not a mean of per-utterance rates).

Without compound merging the count is the plain Levenshtein distance (rapidfuzz, bit-parallel).

With compound merging (English) the count comes from ``kaldialign.edit_distance(merge_compounds=True)``,
an O(N*M) dynamic programme that is very slow on long-form audio (one Earnings-21 recording: ~280 s).
By default long pairs use an anchored approximation:

* split the pair at long runs (>= 32 tokens) of identical tokens and run the DP only between them;
* constraining the alignment through anchors can only *increase* the count, and merging compounds can
  only *decrease* it relative to the plain Levenshtein distance P; so an anchored result A > P is
  provably wrong and the pair is recomputed exactly.

On 34 long-form units this matched the exact algorithm to two decimals (2,326 s -> 60 s).
``exact=True`` disables the approximation (use it to audit published numbers).
"""
import multiprocessing as mp
import os

ANCHOR_MIN = 32               # minimum identical run used as an anchor
ANCHOR_CTX = 8                # tokens kept on each side of an anchor (compounds can span neighbours)
ANCHOR_MIN_CELLS = 4_000_000  # below this many DP cells just compute exactly
POOL_MIN_CELLS = 200_000_000  # below this total, a process pool costs more than it saves


def _levenshtein(a, b) -> int:
    from rapidfuzz.distance import Levenshtein
    return Levenshtein.distance(a, b)


def _split_anchors(ref, hyp):
    from rapidfuzz.distance import Levenshtein
    segs, pr, ph = [], 0, 0
    for o in Levenshtein.opcodes(ref, hyp):
        if o.tag != "equal" or o.src_end - o.src_start < ANCHOR_MIN:
            continue
        i, j, size = o.src_start, o.dest_start, o.src_end - o.src_start
        segs.append((ref[pr:i + ANCHOR_CTX], hyp[ph:j + ANCHOR_CTX]))
        pr, ph = i + size - ANCHOR_CTX, j + size - ANCHOR_CTX
    segs.append((ref[pr:], hyp[ph:]))
    return [(a, b) for a, b in segs if a or b]


def _merged_errors(pair, exact=False) -> int:
    from kaldialign import edit_distance
    ref, hyp = pair
    if not exact and len(ref) * len(hyp) >= ANCHOR_MIN_CELLS:
        approx = sum(edit_distance(a, b, merge_compounds=True)["total"] for a, b in _split_anchors(ref, hyp))
        if approx <= _levenshtein(ref, hyp):
            return approx
    return edit_distance(ref, hyp, merge_compounds=True)["total"]


def _merged_errors_exact(pair) -> int:
    return _merged_errors(pair, exact=True)


def workers() -> int:
    env = os.environ.get("BENCH_SCORE_WORKERS")
    return max(1, int(env)) if env else min(16, max(1, (os.cpu_count() or 8) // 4))


def count_errors(refs, hyps, merge_compounds: bool, exact: bool = False) -> tuple[int, int]:
    """Return (errors, reference tokens) summed over all pairs of normalized strings."""
    pairs = [(tuple(r.split()), tuple(h.split())) for r, h in zip(refs, hyps, strict=True)]
    n_ref = sum(len(r) for r, _ in pairs)
    if not merge_compounds:
        return sum(_levenshtein(r, h) for r, h in pairs), n_ref
    fn = _merged_errors_exact if exact else _merged_errors
    cells = sum(len(r) * len(h) for r, h in pairs)
    if len(pairs) >= 2 and cells >= POOL_MIN_CELLS and workers() > 1:
        order = sorted(pairs, key=lambda p: len(p[0]) * len(p[1]), reverse=True)   # longest first
        # spawn, not fork: the caller may hold a CUDA context
        with mp.get_context("spawn").Pool(min(workers(), len(order))) as pool:
            return sum(pool.map(fn, order, chunksize=1)), n_ref
    return sum(fn(p) for p in pairs), n_ref


def error_rate(refs, hyps, merge_compounds: bool, exact: bool = False) -> float:
    """Corpus-level error rate in percent, rounded to 2 decimals (the precision every report uses)."""
    errors, n_ref = count_errors(refs, hyps, merge_compounds, exact)
    return round(100 * errors / n_ref, 2) if n_ref else 0.0
