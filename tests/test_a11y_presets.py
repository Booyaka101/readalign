"""Tests for EPUB Accessibility 1.1 metadata, Apple Books presets, and audits."""

from __future__ import annotations

import zipfile

import pytest
from lxml import etree

from conftest import build_epub, make_tracks, speak
from readalign.a11y import (
    APPLE_BOOKS_DARK_HIGHLIGHT_COLOR,
    APPLE_BOOKS_HIGHLIGHT_COLOR,
    PRESETS,
    apply_accessibility_metadata,
    check_accessibility,
    check_apple_books,
)
from readalign.align import align
from readalign.epub import OPF_NS, load_epub
from readalign.errors import InputError
from readalign.members import SourceFile
from readalign.package import build_output, ensure_mimetype, write_epub
from readalign.smil import SMIL_NS


def _build_aligned_epub(
    tmp_path,
    *,
    name: str = "book.epub",
    suffix: str = ".mp3",
    version: str = "3.0",
    fxl: bool = False,
    viewport: str | None = None,
    build_kwargs: dict | None = None,
) -> tuple[str, object]:
    in_path = str(tmp_path / f"in-{name}")
    build_epub(in_path, version=version)

    if fxl or viewport:
        patched = str(tmp_path / f"patched-{name}")
        with zipfile.ZipFile(in_path, "r") as src, zipfile.ZipFile(patched, "w") as dst:
            for info in src.infolist():
                data = src.read(info.filename)
                if fxl and info.filename == "EPUB/package.opf":
                    data = data.replace(
                        b"</metadata>",
                        b'<meta property="rendition:layout">pre-paginated</meta></metadata>',
                    )
                if viewport and info.filename.endswith(".xhtml"):
                    data = data.replace(
                        b"</head>",
                        f'<meta name="viewport" content="{viewport}"/></head>'.encode(),
                    )
                dst.writestr(info, data)
        in_path = patched

    package = load_epub(in_path)
    sentences = [sentence for doc in package.docs for sentence in doc.sentences]
    words = speak(sentences)
    tracks = make_tracks([words[-1].end + 2.0], suffix=suffix)
    result = align(sentences, words, tracks, log=lambda *_: None)
    entries: dict[str, list] = {}
    for entry in result.timed:
        entries.setdefault(package.docs[entry.sentence.doc_index].manifest_id, []).append(entry)

    files, summary = build_output(package, entries, tracks, **(build_kwargs or {}))
    files = {
        key: (b"synthetic audio" if isinstance(val, SourceFile) else val)
        for key, val in files.items()
    }
    ensure_mimetype(files)
    out_path = str(tmp_path / name)
    write_epub(out_path, files, package.order)
    return out_path, summary


def test_presets_constant_contains_apple_books():
    assert "apple-books" in PRESETS


def test_apply_accessibility_metadata_is_idempotent_and_preserves_existing_summary():
    metadata = etree.Element(f"{{{OPF_NS}}}metadata")
    existing = etree.SubElement(metadata, f"{{{OPF_NS}}}meta")
    existing.set("property", "schema:accessModeSufficient")
    existing.text = "textual, auditory"

    apply_accessibility_metadata(metadata, narrator="Sam Reader")
    apply_accessibility_metadata(metadata, narrator="Sam Reader")

    pairs = [
        (el.get("property"), (el.text or "").strip())
        for el in metadata.iter(f"{{{OPF_NS}}}meta")
    ]
    assert pairs.count(("schema:accessibilityFeature", "synchronizedAudioText")) == 1
    assert pairs.count(("schema:accessMode", "textual")) == 1
    assert pairs.count(("schema:accessMode", "auditory")) == 1
    sufficient = [val for prop, val in pairs if prop == "schema:accessModeSufficient"]
    assert len(sufficient) == 2  # existing "textual, auditory" + "textual"
    summaries = [val for prop, val in pairs if prop == "schema:accessibilitySummary"]
    assert summaries == [
        "This publication includes synchronized audio and text narrated by Sam Reader."
    ]

    # Existing summary stays intact when summary=None; explicit summary replaces it cleanly.
    apply_accessibility_metadata(metadata, narrator="Other")
    assert [
        el.text for el in metadata.iter(f"{{{OPF_NS}}}meta")
        if el.get("property") == "schema:accessibilitySummary"
    ] == ["This publication includes synchronized audio and text narrated by Sam Reader."]

    apply_accessibility_metadata(metadata, summary="Custom summary text.")
    assert [
        el.text for el in metadata.iter(f"{{{OPF_NS}}}meta")
        if el.get("property") == "schema:accessibilitySummary"
    ] == ["Custom summary text."]


def test_check_accessibility_passes_when_metadata_enabled(tmp_path):
    out_path, summary = _build_aligned_epub(
        tmp_path,
        name="a11y.epub",
        build_kwargs={"accessibility_metadata": True, "narrator": "A Narrator"},
    )
    assert summary["accessibility_metadata"] is True
    audit = check_accessibility(out_path)
    assert audit["ok"] is True
    assert audit["errors"] == []
    assert audit["warnings"] == []
    assert all(audit["checks"].values())
    assert audit["metadata"]["language"] == ["en"]


def test_check_accessibility_reports_missing_schema_metadata(tmp_path):
    out_path, _ = _build_aligned_epub(tmp_path, name="plain-mo.epub")
    audit = check_accessibility(out_path)
    assert audit["ok"] is False
    assert audit["checks"]["synchronized_audio_text"] is False
    assert audit["checks"]["active_class_css"] is True
    assert any("synchronizedAudioText" in err for err in audit["errors"])


def test_apple_books_preset_adds_a11y_prefix_and_highlight_css(tmp_path):
    out_path, summary = _build_aligned_epub(
        tmp_path,
        name="apple-fxl.epub",
        suffix=".m4a",
        fxl=True,
        viewport="width=600, height=800",
        build_kwargs={"preset": "apple-books"},
    )
    assert summary["preset"] == "apple-books"
    assert summary["accessibility_metadata"] is True

    with zipfile.ZipFile(out_path, "r") as archive:
        opf_xml = archive.read("EPUB/package.opf")
        css_text = archive.read("EPUB/css/readalign.css").decode("utf-8")

    opf = etree.fromstring(opf_xml)
    assert "rendition: http://www.idpf.org/vocab/rendition/#" in (opf.get("prefix") or "")
    assert APPLE_BOOKS_HIGHLIGHT_COLOR in css_text
    assert APPLE_BOOKS_DARK_HIGHLIGHT_COLOR in css_text
    assert "color: inherit;" in css_text
    assert "#111111" not in css_text
    assert "@media (prefers-color-scheme: dark)" in css_text
    audio_items = [
        item for item in opf.iter(f"{{{OPF_NS}}}item")
        if (item.get("media-type") or "").startswith("audio/")
    ]
    assert audio_items[0].get("media-type") == "audio/mp4"

    a11y = check_accessibility(out_path)
    assert a11y["ok"] is True

    apple = check_apple_books(out_path)
    assert apple["ok"] is True
    assert apple["fixed_layout"] is True
    assert apple["checks"]["viewport"] is True
    assert apple["checks"]["audio_codecs"] is True
    assert apple["checks"]["smil_links"] is True
    assert any("audio/mp4" in warning for warning in apple["warnings"])
    assert any("rendition:orientation" in warning for warning in apple["warnings"])


def test_check_apple_books_flags_opus_and_missing_fxl_viewport(tmp_path):
    out_path, _ = _build_aligned_epub(
        tmp_path,
        name="apple-bad.epub",
        suffix=".opus",
        fxl=True,
        build_kwargs={"preset": "apple-books"},
    )
    apple = check_apple_books(out_path)
    assert apple["ok"] is False
    assert apple["checks"]["audio_codecs"] is False
    assert apple["checks"]["viewport"] is False
    assert any("audio/ogg" in err for err in apple["errors"])
    assert any("viewport" in err for err in apple["errors"])


def test_check_apple_books_flags_broken_smil_fragment(tmp_path):
    out_path, _ = _build_aligned_epub(tmp_path, name="apple-smil.epub")
    broken = str(tmp_path / "apple-smil-broken.epub")
    with zipfile.ZipFile(out_path, "r") as src, zipfile.ZipFile(broken, "w") as dst:
        for info in src.infolist():
            data = src.read(info.filename)
            if info.filename.endswith("chapter1.smil"):
                root = etree.fromstring(data)
                text = root.find(f".//{{{SMIL_NS}}}text")
                text.set("src", text.get("src").split("#")[0] + "#missing-id")
                data = etree.tostring(root, xml_declaration=True, encoding="utf-8")
            dst.writestr(info, data)
    apple = check_apple_books(broken)
    assert apple["ok"] is False
    assert apple["checks"]["smil_links"] is False
    assert any("missing-id" in err for err in apple["errors"])


def test_check_functions_reject_invalid_archive(tmp_path):
    bad = tmp_path / "not-an-epub.epub"
    bad.write_bytes(b"plain bytes")
    with pytest.raises(InputError):
        check_accessibility(str(bad))
    with pytest.raises(InputError):
        check_apple_books(str(bad))
