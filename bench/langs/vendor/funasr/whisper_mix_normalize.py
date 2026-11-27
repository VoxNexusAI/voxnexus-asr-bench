#!/usr/bin/env python3
# Modified copy of QwenAudio/Fun-ASR tools/whisper_mix_normalize.py (Apache License 2.0, see LICENSE in this
# directory). Changes for voxnexus-asr-bench: the `whisper_normalizer` package is replaced by the vendored
# Whisper normalizer in ../whisper_en; pyopenjtalk (Japanese g2p only) is removed; package-relative imports
# only; normalize_line() is added. Everything else is unchanged.
"""Normalize ASR transcripts before WER/CER scoring."""

import argparse
import re
from pathlib import Path

import zhconv
# changed: the vendored Whisper normalizer instead of the `whisper_normalizer` package
from ..whisper_en.normalizer import BasicTextNormalizer, EnglishTextNormalizer

from . import cn_tn
from . import format5res as cn_itn

basic_normalizer = BasicTextNormalizer()
english_normalizer = EnglishTextNormalizer()


def is_only_chinese_and_english(s):
    # 定义正则表达式模式，匹配中文字符范围和英文字母（包括大小写）
    pattern = r"^[\u4e00-\u9fa5A-Za-z0-9,\.!\?:;，。！？：；、%\'\s\-\~]+$"
    # 使用正则表达式进行匹配
    return re.match(pattern, s) is not None


def is_only_english(s):
    # 定义正则表达式模式，匹配中文字符范围和英文字母（包括大小写）
    pattern = r"^[A-Za-z0-9,\.!\?:;，。！？：；、%\'\s\-\~]+$"
    # 使用正则表达式进行匹配
    return re.match(pattern, s) is not None


def is_number(s):
    # 定义正则表达式模式，匹配中文字符范围和英文字母（包括大小写）
    pattern = r"^[0-9,\.!\?:;，。！？：；、%\'\s]+$"
    # 使用正则表达式进行匹配
    return re.match(pattern, s) is not None


def configure_open_jtalk_dict(dict_dir):
    """Create an OpenJTalk frontend for an explicit system dictionary."""
    if dict_dir is None:
        return None

    dict_path = Path(dict_dir).expanduser().absolute()
    if not (dict_path / "sys.dic").is_file():
        raise RuntimeError(f"OpenJTalk dictionary is missing sys.dic: {dict_path}")

    # Do not mutate OPEN_JTALK_DICT_DIR or _global_jtalk. The package caches its
    # global frontend after the first g2p call, so changing the global path can
    # silently leave a previously initialized dictionary in use.
    return pyopenjtalk.OpenJTalk(dn_mecab=str(dict_path).encode("utf-8"))


def safe_ja_g2p(text, kana=True, max_length=100, jtalk=None):
    """Convert Japanese text with OpenJTalk and fail on conversion errors."""

    def convert(part):
        if jtalk is not None:
            return jtalk.g2p(part, kana=kana)
        raise RuntimeError("pyopenjtalk (Japanese g2p) is removed from this vendored copy; install it and restore the call for Japanese")

    if len(text) > max_length:
        parts = []
        for i in range(0, len(text), max_length):
            part = text[i : i + max_length]
            try:
                converted = convert(part)
                parts.append(converted)
            except Exception as exc:
                raise RuntimeError(
                    f"OpenJTalk failed to normalize Japanese text: {part[:80]!r}"
                ) from exc
        return " ".join(parts)

    try:
        return convert(text)
    except Exception as exc:
        raise RuntimeError(
            f"OpenJTalk failed to normalize Japanese text: {text[:80]!r}"
        ) from exc


def normalize_line(text: str) -> str:
    """Added: the per-line loop of normalize_text() as a str -> str function for the scoring harness.

    Same steps in the same order as the original (split on whitespace -> detect the language of each token ->
    dispatch); no file I/O and no Japanese g2p.
    """
    text = re.sub(r"[=()]", " ", str(text))
    parts_out = []
    seg, lang_bak = [], ""

    def flush(language):
        if not seg:
            return
        joined = " ".join(seg)
        if language == "en":
            parts_out.append(cn_itn.scoreformat("", english_normalizer(joined)))
        elif language == "chn_en":
            parts_out.append(zhconv.convert(
                cn_itn.all_convert(cn_tn.normalize_nsw(english_normalizer(joined))), "zh-cn"))
        else:
            parts_out.append(zhconv.convert(
                cn_itn.all_convert(cn_tn.normalize_nsw(basic_normalizer(joined))), "zh-cn"))

    toks = text.split()
    for i, tok in enumerate(toks):
        chn_eng_bool = is_only_chinese_and_english(tok)
        eng_bool = is_only_english(tok)
        num_bool = is_number(tok)
        if eng_bool and not num_bool:
            language = "en"
        elif chn_eng_bool:
            language = "chn_en"
        else:
            language = "not_chn_en"
        if language == lang_bak or lang_bak == "":
            seg.append(tok); lang_bak = language
        else:
            flush(lang_bak); seg = [tok]; lang_bak = language
        if i == len(toks) - 1:
            flush(language)
    return " ".join(parts_out).strip()


def normalize_text(
    srcfn,
    dstfn,
    kana=False,
    open_jtalk_dict=None,
    input_format="id-text",
):
    """Normalize an utterance transcript file for ASR scoring."""
    jtalk = configure_open_jtalk_dict(open_jtalk_dict) if kana else None
    if input_format not in {"id-text", "path-id-text"}:
        raise ValueError(f"unsupported input format: {input_format}")

    with (
        open(srcfn, "r", encoding="utf-8") as f_read,
        open(dstfn, "w", encoding="utf-8") as f_write,
    ):
        all_lines = f_read.readlines()
        for line_number, line in enumerate(all_lines, start=1):
            line = line.strip()
            if not line:
                continue

            if input_format == "path-id-text":
                fields = line.split(maxsplit=2)
                if len(fields) < 2:
                    raise ValueError(
                        f"line {line_number} requires audio-path and utterance-id"
                    )
                key = fields[1]
                text = fields[2] if len(fields) == 3 else ""
            else:
                fields = line.split(maxsplit=1)
                key = fields[0]
                text = fields[1] if len(fields) == 2 else ""

            text = re.sub(r"=", " ", text)
            text = re.sub(r"\(", " ", text)
            text = re.sub(r"\)", " ", text)
            # From Chongjia Ni
            if kana:
                text = safe_ja_g2p(
                    text,
                    kana=True,
                    max_length=100,
                    jtalk=jtalk,
                )

            line_arr = f"{key}\t{text}".split()
            conts = []
            language_bak = ""
            part = []
            for i in range(1, len(line_arr)):
                out_part = ""
                chn_eng_bool = is_only_chinese_and_english(line_arr[i])
                eng_bool = is_only_english(line_arr[i])
                num_bool = is_number(line_arr[i])
                if eng_bool and not num_bool:
                    language = "en"
                elif chn_eng_bool:
                    language = "chn_en"
                else:
                    language = "not_chn_en"
                if language == language_bak or language_bak == "":
                    part.append(line_arr[i])
                    language_bak = language
                else:
                    if language_bak == "en":
                        out_part1 = english_normalizer(" ".join(part))
                        out_part = cn_itn.scoreformat("", out_part1)
                    elif language_bak == "chn_en":
                        out_part1 = english_normalizer(" ".join(part))
                        out_part2 = cn_tn.normalize_nsw(out_part1)
                        out_part3 = cn_itn.all_convert(out_part2)
                        out_part = zhconv.convert(out_part3, "zh-cn")
                    else:
                        out_part1 = basic_normalizer(" ".join(part))
                        out_part2 = cn_tn.normalize_nsw(out_part1)
                        out_part3 = cn_itn.all_convert(out_part2)
                        out_part = zhconv.convert(out_part3, "zh-cn")
                    conts.append(out_part)
                    language_bak = language
                    part = []
                    part.append(line_arr[i])
                if i == len(line_arr) - 1:
                    if language == "en":
                        out_part1 = english_normalizer(" ".join(part))
                        out_part = cn_itn.scoreformat("", out_part1)
                    elif language == "chn_en":
                        out_part1 = english_normalizer(" ".join(part))
                        out_part2 = cn_tn.normalize_nsw(out_part1)
                        out_part3 = cn_itn.all_convert(out_part2)
                        out_part = zhconv.convert(out_part3, "zh-cn")
                    else:
                        out_part1 = basic_normalizer(" ".join(part))
                        out_part2 = cn_tn.normalize_nsw(out_part1)
                        out_part3 = cn_itn.all_convert(out_part2)
                        out_part = zhconv.convert(out_part3, "zh-cn")
                    conts.append(out_part)

            f_write.write("{}\t{}\n".format(key, " ".join(conts).strip()))


def main():
    parser = argparse.ArgumentParser(
        description="Normalize utterance-id/text files before ASR scoring."
    )
    parser.add_argument("srcfn", help="input file: utterance-id followed by text")
    parser.add_argument("dstfn", help="normalized output file")
    parser.add_argument(
        "legacy_ja_norm",
        nargs="?",
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--language",
        choices=("auto", "ja"),
        default="auto",
        help="use OpenJTalk kana normalization for Japanese",
    )
    parser.add_argument(
        "--open-jtalk-dict",
        help="optional OpenJTalk dictionary directory containing sys.dic",
    )
    parser.add_argument(
        "--input-format",
        choices=("id-text", "path-id-text"),
        default="id-text",
        help="input columns: 'utterance-id text' or 'audio-path utterance-id text'",
    )
    args = parser.parse_args()

    kana = args.language == "ja" or args.legacy_ja_norm is not None
    if args.open_jtalk_dict and not kana:
        parser.error("--open-jtalk-dict requires --language ja")
    normalize_text(
        args.srcfn,
        args.dstfn,
        kana=kana,
        open_jtalk_dict=args.open_jtalk_dict,
        input_format=args.input_format,
    )


if __name__ == "__main__":
    main()
