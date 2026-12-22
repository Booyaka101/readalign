"""Multilingual sentence splitting and language-aware token normalization."""

# ruff: noqa: RUF001
import sys
from types import SimpleNamespace

import pytest

from readalign.sentences import split_sentences
from readalign.textnorm import tokenize_word, tokenize_words


def _sentences(text: str, language: str | None = None) -> list[str]:
    return [text[s:e] for s, e in split_sentences(text, language=language)]


def test_english_sentence_splitting_is_backward_compatible():
    text = 'Mr. Darcy went home. He said "Hello there!" Wait… what? No. Next.'
    expected = _sentences(text)
    assert _sentences(text, language="en") == expected
    assert _sentences(text, language="en-GB") == expected
    assert expected == [
        "Mr. Darcy went home.",
        'He said "Hello there!"',
        "Wait… what?",
        "No.",
        "Next.",
    ]


def test_cjk_sentence_splitting_and_closers():
    ja = "「こんにちは。」彼は言った！元気ですか？……『はい！』【終？】《注。》終わり。"
    assert _sentences(ja, language="ja") == [
        "「こんにちは。」",
        "彼は言った！",
        "元気ですか？……",
        "『はい！』",
        "【終？】",
        "《注。》",
        "終わり。",
    ]
    assert _sentences("（本当に？）次。", language="ja") == ["（本当に？）", "次。"]
    # Unambiguous CJK terminators work even without an explicit language hint.
    zh = "你好世界！今天天气真好。是吗？"
    assert _sentences(zh) == ["你好世界！", "今天天气真好。", "是吗？"]
    assert _sentences("彼は言った…そして去った。", language="ja") == [
        "彼は言った…",
        "そして去った。",
    ]
    # Fullwidth whitespace between CJK sentences is excluded cleanly.
    assert _sentences("第一句。\u3000第二句。", language="zh-Hant") == ["第一句。", "第二句。"]


def test_arabic_and_devanagari_sentence_splitting():
    ar = "كيف حالك؟ أنا بخير۔ شكرا جزيلا."
    assert _sentences(ar, language="ar") == ["كيف حالك؟", "أنا بخير۔", "شكرا جزيلا."]
    hi = "वह घर गया। उसने खाना खाया॥ धन्यवाद।"
    assert _sentences(hi, language="hi") == ["वह घर गया।", "उसने खाना खाया॥", "धन्यवाद।"]


@pytest.mark.parametrize(
    ("lang", "text", "expected"),
    [
        (
            "es",
            "La Sra. García llegó. ¿Cómo estás? ¡Muy bien!",
            ["La Sra. García llegó.", "¿Cómo estás?", "¡Muy bien!"],
        ),
        (
            "fr",
            "M. Dupont et Mme. Martin sont arrivés. Bonjour.",
            ["M. Dupont et Mme. Martin sont arrivés.", "Bonjour."],
        ),
        (
            "de",
            "Dr. Müller und Prof. Schmidt kaufen z.B. Äpfel usw. Die Kinder lachen.",
            ["Dr. Müller und Prof. Schmidt kaufen z.B. Äpfel usw. Die Kinder lachen."],
        ),
        (
            "de-DE",
            "Das ist z. B. gut. Morgen gehen wir.",
            ["Das ist z. B. gut.", "Morgen gehen wir."],
        ),
        (
            "it",
            "Il Dott. Rossi e la Sig.ra Bianchi sono qui. Partiamo.",
            ["Il Dott. Rossi e la Sig.ra Bianchi sono qui.", "Partiamo."],
        ),
        (
            "pt",
            "A Profa. Silva chegou. Tudo bem?",
            ["A Profa. Silva chegou.", "Tudo bem?"],
        ),
    ],
)
def test_european_abbreviations_and_openers(lang, text, expected):
    assert _sentences(text, language=lang) == expected


def test_english_tokenization_unchanged_for_none_and_en_variants():
    for lang in (None, "en", "en-US", "en_GB"):
        assert tokenize_word("1797", language=lang) == ["seventeen", "ninety", "seven"]
        assert tokenize_word("IV", language=lang) == ["four"]
        assert tokenize_word("café", language=lang) == ["cafe"]
        assert tokenize_word("17th", language=lang) == ["seventeenth"]


def test_non_english_does_not_expand_digits_or_roman_numerals_to_english(monkeypatch):
    # Ensure fallback behavior even if num2words happens to be installed in the environment.
    monkeypatch.setitem(sys.modules, "num2words", None)
    for lang in ("fr", "es", "de", "it", "pt"):
        assert tokenize_word("IV", language=lang) == ["iv"]
        assert tokenize_word("XIV", language=lang) == ["xiv"]
        assert tokenize_word("1797", language=lang) == ["1797"]
        assert tokenize_word("1,000", language=lang) == ["1000"]
    assert tokenize_word("café", language="fr") == ["cafe"]
    assert tokenize_word("１２３", language="ja") == ["123"]


def test_non_english_uses_optional_num2words_with_graceful_fallback(monkeypatch):
    calls = []

    def fake_num2words(value, lang):
        calls.append((value, lang))
        if lang == "fr":
            return "quarante-deux"
        if lang == "pt":
            return "vinte e um"
        if lang == "zh":
            return "十二"
        raise NotImplementedError(f"unsupported: {lang}")

    monkeypatch.setitem(sys.modules, "num2words", SimpleNamespace(num2words=fake_num2words))
    assert tokenize_word("42", language="fr") == ["quarante", "deux"]
    assert tokenize_word("21", language="pt-BR") == ["vinte", "e", "um"]
    assert (21, "pt_BR") in calls
    assert (21, "pt") in calls
    assert tokenize_word("12", language="zh") == ["十", "二"]
    assert tokenize_word("99", language="xx") == ["99"]


def test_cjk_indic_arabic_and_korean_tokenization(monkeypatch):
    monkeypatch.setitem(sys.modules, "num2words", None)
    assert tokenize_word("こんにちは、世界！", language="ja") == [
        "こ", "ん", "に", "ち", "は", "世", "界",
    ]
    # Voiced kana must keep dakuten marks rather than losing them to NFKD accent stripping.
    assert tokenize_word("がぎぐげご", language="ja") == ["が", "ぎ", "ぐ", "げ", "ご"]
    assert tokenize_word("你好世界", language="zh") == ["你", "好", "世", "界"]
    assert tokenize_word("第12章ABC", language="zh") == ["第", "12", "章", "abc"]
    # Devanagari vowel signs/virama must stay intact while danda punctuation is stripped.
    assert tokenize_word("नमस्ते।", language="hi") == ["नमस्ते"]
    assert tokenize_word("مرحبا،", language="ar") == ["مرحبا"]
    # Korean keeps Hangul syllables composed in whitespace-delimited words.
    assert tokenize_words(["안녕", "하세요"], language="ko") == (["안녕", "하세요"], [0, 1])


def test_tokenize_words_tracks_origins_for_multilingual_tokens(monkeypatch):
    monkeypatch.setitem(sys.modules, "num2words", None)
    tokens, origins = tokenize_words(["你好", "第12章"], language="zh")
    assert tokens == ["你", "好", "第", "12", "章"]
    assert origins == [0, 0, 1, 1, 1]


def test_split_raw_words_splits_cjk_and_keeps_latin_and_hangul():
    from readalign.textnorm import split_raw_words

    assert split_raw_words("Hello world.", language="en") == ["Hello", "world."]
    assert split_raw_words("안녕 하세요", language="ko") == ["안녕", "하세요"]
    assert split_raw_words("吾輩は猫である。", language="ja") == [
        "吾", "輩", "は", "猫", "で", "あ", "る", "。",
    ]
    assert split_raw_words("第12章ABC", language="zh") == ["第", "12", "章", "ABC"]
    assert split_raw_words("") == []


def test_japanese_word_granularity_creates_multiple_word_spans(tmp_path):
    from lxml import etree

    from conftest import build_epub, make_tracks, speak
    from readalign.align import align
    from readalign.epub import load_epub
    from readalign.smil import SMIL_NS, annotate_word_spans, build_smil

    epub_path = build_epub(
        str(tmp_path / "ja.epub"),
        chapters=[("第一章", "<p>吾輩は猫である。名前はまだ無い。</p>")],
    )
    package = load_epub(epub_path, language="ja")
    sentences = package.docs[0].sentences
    assert len(sentences) == 2
    assert sentences[0].text == "吾輩は猫である。"
    assert len(sentences[0].words) == 8
    assert sentences[1].text == "名前はまだ無い。"
    assert len(sentences[1].words) == 8

    tracks = make_tracks([20.0])
    result = align(
        sentences, speak(sentences, start=0.5), tracks, language="ja", log=lambda *_: None
    )
    word_ids = annotate_word_spans(package.docs[0].tree, result.timed)
    assert len(word_ids["ra-1-1"]) == 8
    assert word_ids["ra-1-1"][:3] == ["ra-1-1-w1", "ra-1-1-w2", "ra-1-1-w3"]
    assert len(word_ids["ra-1-2"]) == 8

    xml = build_smil(
        "EPUB/chapter1.smil",
        "EPUB/chapter1.xhtml",
        result.timed,
        {1: tracks[0]},
        {1: tracks[0].href},
        granularity="word",
        word_ids_by_sentence=word_ids,
    )
    pars = list(etree.fromstring(xml).iter(f"{{{SMIL_NS}}}par"))
    assert len(pars) == 16


def test_german_ordinal_dates_do_not_split_mid_sentence():
    text = "Er kam am 1. Mai nach Berlin. Am 3. Oktober war Feiertag."
    assert _sentences(text, language="de") == [
        "Er kam am 1. Mai nach Berlin.",
        "Am 3. Oktober war Feiertag.",
    ]
    assert _sentences("Das war im Jahr 1984. Danach ging er.", language="de") == [
        "Das war im Jahr 1984.",
        "Danach ging er.",
    ]
