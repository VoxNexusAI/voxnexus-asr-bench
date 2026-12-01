"""Mandarin Chinese: Fun-ASR mixed Chinese/English TN+ITN, mixed error rate (MER).

Pipeline: Fun-ASR ``normalize_line`` (Latin segments go through the English normalizer; Chinese segments
get TN then ITN, so ``2024`` and ``二零二四`` end up identical; traditional -> simplified), then NFKC,
lower-case, drop punctuation/symbols, and split every CJK character into its own token. Runs of Latin
letters/digits stay one token, so code-switched text is scored as a mixed character/word error rate (MER);
on text without Latin words this is the character error rate (CER).
"""
import unicodedata

from bench.langs import Lang
from bench.text import strip_unbalanced_brackets

_pipeline = None


def _is_cjk(ch: str) -> bool:
    cp = ord(ch)
    # CJK unified ideographs, extension A, extension B, compatibility ideographs
    return 0x4E00 <= cp <= 0x9FFF or 0x3400 <= cp <= 0x4DBF or 0x20000 <= cp <= 0x2A6DF or 0xF900 <= cp <= 0xFAFF


def normalize(s: str) -> str:
    global _pipeline
    if _pipeline is None:
        from bench.langs.vendor.funasr.whisper_mix_normalize import normalize_line
        _pipeline = normalize_line
    txt = _pipeline(strip_unbalanced_brackets(str(s)))
    out = []
    for ch in unicodedata.normalize("NFKC", txt).lower():
        if ch.isspace():
            out.append(" ")
        elif _is_cjk(ch):
            out.append(" " + ch + " ")
        elif ch.isalnum():
            out.append(ch)
        else:                      # punctuation / symbols (the vendored pipeline keeps them)
            out.append(" ")
    return " ".join("".join(out).split())


LANG = Lang(code="zh", normalize=normalize, merge_compounds=False, metric="MER")
