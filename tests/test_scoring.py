"""Regression cases for the language plugins and the scorer. Run: python -m pytest tests/"""
from bench import langs, score
from bench.text import strip_unbalanced_brackets


def test_en_normalizer_basics():
    en = langs.get("en").normalize
    assert en("Hello, World!") == "hello world"
    assert en("[noise] hello (laughs) world") == "hello world"       # short annotations are removed


def test_unbalanced_bracket_keeps_text():
    # an unclosed "(" must not swallow the rest of a long-form transcript
    s = "we saw the Romaioi(Roman. " + "word " * 50 + "and then ) end"
    assert "word" in langs.get("en").normalize(s)
    assert strip_unbalanced_brackets("a [noise] b") == "a [noise] b"


def test_en_compound_merge():
    e, n = score.count_errors(["white paper"], ["whitepaper"], merge_compounds=True)
    assert (e, n) == (0, 2)
    e, n = score.count_errors(["white paper"], ["whitepaper"], merge_compounds=False)
    assert (e, n) == (2, 2)


def test_zh_char_level_and_numbers():
    zh = langs.get("zh").normalize
    assert zh("今天，天气好。") == "今 天 天 气 好"
    assert zh("二零二四年") == zh("2024年")                            # TN + ITN unify number spellings
    assert zh("我們") == zh("我们")                                     # traditional -> simplified
    assert zh("用 GPS 定位") == "用 gps 定 位"                          # Latin runs stay one token


def test_anchored_equals_exact_on_long_pair():
    import random
    random.seed(0)
    vocab = [f"w{i}" for i in range(500)]
    ref = [random.choice(vocab) for _ in range(6000)]
    hyp = list(ref)
    for i in range(0, 6000, 97):
        hyp[i] = "x"
    r, h = " ".join(ref), " ".join(hyp)
    assert score.count_errors([r], [h], True, exact=False) == score.count_errors([r], [h], True, exact=True)


def test_empty_reference_rate():
    assert score.error_rate([], [], merge_compounds=False) == 0.0
