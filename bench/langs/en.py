"""English: Whisper EnglishTextNormalizer (2025-09 upstream state), word-level WER with compound merging."""
from bench.langs import Lang
from bench.langs.vendor.whisper_en.normalizer import EnglishTextNormalizer
from bench.text import strip_unbalanced_brackets

_norm = EnglishTextNormalizer()


def normalize(s: str) -> str:
    return _norm(strip_unbalanced_brackets(s))


LANG = Lang(code="en", normalize=normalize, merge_compounds=True, metric="WER")
