"""Language plugins.

A plugin is a module ``bench/langs/<code>.py`` exposing ``LANG: Lang``. The scorer knows nothing about
specific languages: everything language-dependent (normalization, what a token is, whether compound
words are merged) lives in the plugin. To add a language, add a module and regression tests in ``tests/``.
"""
import importlib
from dataclasses import dataclass
from typing import Callable


@dataclass(frozen=True)
class Lang:
    code: str
    #: raw text -> space-separated tokens (words, or single characters for character-level languages)
    normalize: Callable[[str], str]
    #: merge compound words when aligning ("white paper" vs "whitepaper" counts as 0 errors)
    merge_compounds: bool
    #: metric name shown in reports
    metric: str = "WER"


_CACHE: dict = {}


def get(code: str) -> Lang:
    if code not in _CACHE:
        try:
            mod = importlib.import_module(f"bench.langs.{code}")
        except ModuleNotFoundError as e:
            if e.name != f"bench.langs.{code}":     # the plugin exists but one of its dependencies is missing
                raise
            raise ValueError(f"no language plugin for {code!r} (expected bench/langs/{code}.py)") from None
        _CACHE[code] = mod.LANG
    return _CACHE[code]
