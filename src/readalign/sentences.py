"""Sentence boundary detection for prose, good enough to drive a read-along highlight.

Deliberately dependency-free and conservative: a wrong split costs one mistimed highlight,
so the rules favour leaving two sentences joined over cutting an abbreviation in half.
"""

from __future__ import annotations

import re

_ABBREVIATIONS = {
    "mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st", "rev", "hon", "gen", "col", "capt",
    "lieut", "lt", "sgt", "maj", "messrs", "mme", "mlle", "esq", "vol", "chap", "fig",
    "pp", "ed", "vs", "etc", "viz", "cf", "ibid", "al", "inc", "ltd", "co", "dept", "univ",
    "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep", "sept", "oct", "nov", "dec",
    "i.e", "e.g", "a.m", "p.m", "u.s", "u.k",
}
# "no" is deliberately absent: a sentence really can end in the word, and the next-word
# heuristic already keeps "No. 5" (a digit is not uppercase) from splitting.

_LANG_ABBREVIATIONS: dict[str, set[str]] = {
    "es": {
        "sra", "srta", "dra", "lic", "ing", "arq", "gral", "pág", "págs", "núm", "núms",
        "ej", "p.ej", "av", "avda", "cía", "s.l", "s.a", "tel", "ud", "uds", "vd", "vds", "dña",
    },
    "fr": {
        "mgr", "ste", "av", "bd", "env", "ex", "p.ex", "n", "éd", "tél",
    },
    "de": {
        "usw", "bzw", "ca", "d.h", "z.b", "u.a", "v.a", "s.o", "vgl", "evtl", "inkl",
        "zzgl", "ggf", "nr", "abs", "bzgl", "hr", "hrs",
    },
    "it": {
        "sig", "sig.ra", "sig.na", "dott", "dott.ssa", "avv", "ing", "arch", "rag", "on",
        "geom", "p.es", "es", "pag", "pagg", "tel", "ecc", "v", "c.d", "n", "s.r.l", "s.p.a",
    },
    "pt": {
        "sra", "srta", "dra", "profa", "exmo", "exma", "ilmo", "ilma", "av", "pág", "págs",
        "núm", "ex", "p.ex", "obs", "tel", "ltda", "s.a", "cia",
    },
}

_CJK_LANGS = frozenset({"zh", "ja", "ko", "yue", "wuu"})
_CASELESS_LANGS = _CJK_LANGS | frozenset({
    "ar", "fa", "ur", "he", "hi", "bn", "mr", "ne", "sa", "pa", "ta", "te", "kn", "ml",
    "gu", "or", "si", "th", "lo", "my", "km",
})
# Script terminators: CJK full stop/bang/question, Arabic question/stop, Devanagari dandas.
_SCRIPT_TERMINATORS = frozenset("\u3002\uff01\uff1f\u061f\u06d4\u0964\u0965")
_TERMINATOR = re.compile(r"[.!?…\u3002\uff01\uff1f\u061f\u06d4\u0964\u0965]")
# Typographic and CJK closing/opening quotes and brackets (plus Spanish inverted punctuation).
_CLOSERS = "\"')]}’”»›*\u300d\u300f\u3011\u300b\uff09\u3009\uff3d\uff5d"  # noqa: RUF001
_OPENERS = "\"'([{‘“«‹—–-\u300c\u300e\u3010\u300a\uff08\u00bf\u00a1"  # noqa: RUF001
_WORD_BEFORE = re.compile(r"([\w.]+)$", re.UNICODE)
_WORD_AFTER = re.compile(r"^\s+([^\W\d_]+)", re.UNICODE)
_DE_ORDINAL_FOLLOW = frozenset({
    "januar", "jänner", "februar", "märz", "maerz", "april", "mai", "juni",
    "juli", "august", "september", "oktober", "november", "dezember",
    "jan", "feb", "mär", "apr", "jun", "jul", "aug", "sep", "sept", "okt", "nov", "dez",
    "jahrhundert", "quartal", "halbjahr",
})


def _base_language(language: str | None) -> str | None:
    if not language:
        return None
    return re.split(r"[-_]", language.strip().lower(), maxsplit=1)[0] or None


def _is_abbreviation(text: str, position: int, language: str | None = None) -> bool:
    match = _WORD_BEFORE.search(text[:position])
    if not match:
        return False
    word = match[1].rstrip(".").casefold()
    if word in _ABBREVIATIONS:
        return True
    if language and word in _LANG_ABBREVIATIONS.get(language, ()):
        return True
    # A single letter followed by a period is an initial ("J. Smith"), not a sentence end.
    return len(word) == 1 and word.isalpha()


def _is_german_ordinal_date(text: str, position: int) -> bool:
    before = _WORD_BEFORE.search(text[:position])
    if not before:
        return False
    token = before[1]
    if not token.isdigit() or len(token) > 2:
        return False
    number = int(token)
    if number < 1 or number > 31:
        return False
    after = _WORD_AFTER.match(text[position + 1:])
    if not after:
        return False
    word = after[1]
    return word[0].isupper() and word.casefold() in _DE_ORDINAL_FOLLOW


def split_sentences(text: str, *, language: str | None = None) -> list[tuple[int, int]]:
    """Return ``(start, end)`` character ranges of the sentences in ``text``.

    Ranges exclude the whitespace between sentences and cover the whole string otherwise,
    so callers can map a range straight back onto the markup it came from. When ``language``
    is omitted or English, splitting keeps the conservative English rules unchanged.
    """
    if not text.strip():
        return []
    lang = _base_language(language)
    is_cjk = lang in _CJK_LANGS
    is_caseless = lang in _CASELESS_LANGS
    ranges: list[tuple[int, int]] = []
    start = 0
    position = 0
    length = len(text)
    while position < length:
        char = text[position]
        if not _TERMINATOR.match(char):
            position += 1
            continue
        if char == "." and (
            _is_abbreviation(text, position, lang)
            or (lang == "de" and _is_german_ordinal_date(text, position))
        ):
            position += 1
            continue
        end = position + 1
        while end < length and _TERMINATOR.match(text[end]):
            end += 1
        while end < length and text[end] in _CLOSERS:
            end += 1
        no_space_break = char in _SCRIPT_TERMINATORS or (is_cjk and char == "\u2026")
        if not no_space_break:
            rest = text[end:]
            if rest and not rest[0].isspace():
                position = end
                continue
            following = rest.lstrip()
            if following and not is_caseless and not (
                following[0].isupper() or following[0] in _OPENERS
            ):
                position = end
                continue
        chunk = text[start:end]
        if chunk.strip():
            ranges.append((start + len(chunk) - len(chunk.lstrip()), end))
        start = end
        position = end
    tail = text[start:]
    if tail.strip():
        ranges.append((start + len(tail) - len(tail.lstrip()), start + len(tail.rstrip())))
    return ranges
