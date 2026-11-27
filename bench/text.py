"""Language-independent text pre-processing applied before every language normalizer."""

#: A bracketed span with more words than this is treated as unbalanced (only the bracket is removed).
MAX_BRACKET_SPAN_WORDS = 10
# Same pairing as the Whisper normalizer regexes: "(" pairs with the next ")"; "[" or "<" with the next "]" or ">".
_BRACKET_CLASSES = (("(", ")"), ("[<", "]>"))


def strip_unbalanced_brackets(s: str, max_words: int = MAX_BRACKET_SPAN_WORDS) -> str:
    """Replace opening brackets that are unbalanced, or whose span is too long, with a space; keep the text after them.

    Why: the Whisper normalizers delete everything between brackets, meant for short annotations such as
    ``[noise]`` or ``(laughs)``. Long-form transcripts are scored as one string, so a single unclosed ``(``
    in a model output would delete everything up to the next ``)`` -- possibly hours later -- without any error.
    Spans that close within ``max_words`` words are left for the normalizer to delete as before.
    """
    if not any(c in s for c in "([<"):
        return s
    chars = list(s)
    n = len(chars)
    for opens, closes in _BRACKET_CLASSES:
        i = 0
        while i < n:
            if chars[i] not in opens:
                i += 1
                continue
            j = i + 1
            while j < n and chars[j] not in closes:
                j += 1
            if j >= n or len("".join(chars[i + 1:j]).split()) > max_words:
                chars[i] = " "
                i += 1
            else:
                i = j + 1
    return "".join(chars)
