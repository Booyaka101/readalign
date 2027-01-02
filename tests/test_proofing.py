"""Tests for interactive HTML proofing reports, pickup lists, and DAW marker exports."""

from __future__ import annotations

import csv
import io
import json
import os
import re
import shutil
import subprocess
from pathlib import Path
from urllib.parse import unquote

import pytest

from conftest import build_epub, make_tracks, speak
from readalign.align import align
from readalign.asr import Word
from readalign.epub import load_epub
from readalign.errors import InputError
from readalign.proofing import (
    analyze_narration,
    build_proof_html,
    export_daw_markers,
    export_pickups_csv,
    export_pickups_markdown,
    write_proof_bundle,
    write_proof_report,
)
from readalign.report import build_report, document_stats, report_metrics


def _prepared(tmp_path: Path):
    package = load_epub(build_epub(str(tmp_path / "in.epub")))
    sentences = [sentence for doc in package.docs for sentence in doc.sentences]
    words = speak(sentences)
    tracks = make_tracks([words[-1].end + 2.0])
    result = align(sentences, words, tracks, log=lambda *_: None)
    return package, sentences, words, tracks, result


def _report(tmp_path: Path, package, result, tracks):
    return build_report(
        package,
        result,
        tracks,
        document_stats(package, result),
        output=str(tmp_path / "out.epub"),
        asr_info={"device": "cpu", "model": "tiny"},
        drift_threshold=2.5,
        warnings=[],
    )


def test_report_metrics_extracts_summary_fields(tmp_path):
    package, _, _, tracks, result = _prepared(tmp_path)
    report = _report(tmp_path, package, result, tracks)
    metrics = report_metrics(report)
    assert metrics["aligned"] == len(result.timed)
    assert metrics["sentences"] == sum(len(doc.sentences) for doc in package.docs)
    assert metrics["coverage_rate"] == pytest.approx(1.0)
    assert metrics["within_threshold"] is True
    assert metrics["drift_threshold"] == 2.5


def test_build_proof_html_is_self_contained_and_dark_mode_aware(tmp_path):
    package, _, _, tracks, result = _prepared(tmp_path)
    report = _report(tmp_path, package, result, tracks)
    issues = [
        {
            "id": "F-0001",
            "kind": "drift",
            "flags": ["drift", "low_confidence"],
            "document": "chapter1.xhtml",
            "sentence_id": "ra-1-1",
            "track_index": 1,
            "audio_file": "part001.mp3",
            "book_time": 12.5,
            "track_time": 12.5,
            "duration": 3.0,
            "drift": 4.2,
            "confidence": 0.45,
            "book_text": "The ship left the harbour.",
            "spoken_text": "The boat left the harbour.",
            "context": "The ship left the harbour.",
        }
    ]
    page = build_proof_html(report, issues, title="Test Proof", audio_sources={1: "audio/p1.mp3"})
    assert "<!doctype html>" in page.lower()
    assert "prefers-color-scheme: dark" in page
    assert "http://" not in page and "https://" not in page
    assert "<del class=\"diff-del\">ship</del>" in page
    assert "<ins class=\"diff-ins\">boat</ins>" in page
    assert 'src="audio/p1.mp3"' in page
    assert 'data-time="12.500"' in page
    assert "drift 4.20s" in page


def test_build_proof_html_escapes_untrusted_text_and_blocks_bad_audio_uris(tmp_path):
    package, _, _, tracks, result = _prepared(tmp_path)
    report = _report(tmp_path, package, result, tracks)
    xss_payload = '<script>alert(1)</script><img src=x onerror="alert(2)">'
    issues = [
        {
            "id": "F-0001",
            "kind": "substitution",
            "document": 'chap"><script>alert(3)</script>.xhtml',
            "sentence_id": "s1",
            "track_index": 1,
            "audio_file": "<b>part.mp3</b>",
            "book_time": 1.0,
            "track_time": 1.0,
            "duration": 1.0,
            "book_text": xss_payload,
            "spoken_text": 'safe "word"',
            "context": xss_payload,
        }
    ]
    page = build_proof_html(
        report,
        issues,
        title=xss_payload,
        audio_sources={
            1: "javascript:alert(9)",
            2: "data:text/html,<script>",
            3: "file:///etc/passwd",
            4: "ok.mp3",
        },
    )
    assert "<script>alert(" not in page
    assert "<img src=x" not in page
    assert "javascript:alert(9)" not in page
    assert "data:text/html" not in page
    assert "file:///etc/passwd" not in page
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in page
    assert 'src="ok.mp3"' in page


def test_write_proof_report_flags_drift_interpolated_low_conf_and_unaligned(tmp_path):
    package, _, words, tracks, result = _prepared(tmp_path)
    result.timed[0].drift = 5.5
    result.timed[1].interpolated = True
    result.timed[2].confidence = 0.25
    result.unaligned_regions = [
        {"book_tokens": [0, 3], "excerpt": "missing excerpt", "audio_seconds": [1.0, 2.5]}
    ]
    report = _report(tmp_path, package, result, tracks)
    out = tmp_path / "proof" / "index.html"
    returned = write_proof_report(
        str(out),
        package=package,
        result=result,
        tracks=tracks,
        asr_words=words,
        report=report,
        drift_threshold=2.5,
    )
    assert returned == str(out)
    content = out.read_text(encoding="utf-8")
    assert "Drift (1)" in content
    assert "Interpolated (1)" in content
    assert "Low Confidence (1)" in content
    assert "Unaligned (1)" in content
    assert "missing excerpt" in content


def test_analyze_narration_classifies_all_four_issue_kinds(tmp_path):
    package = load_epub(build_epub(str(tmp_path / "in.epub")))
    sentences = [sentence for doc in package.docs for sentence in doc.sentences]
    # Build narration with a substitution, omission, insertion, and long pause.
    words: list[Word] = []
    t = 0.0
    for s_idx, sent in enumerate(sentences):
        tokens = list(sent.words)
        if s_idx == 1:
            # Substitute "harbour" -> "pier" and omit "dawn."
            tokens = ["pier" if w.lower().startswith("harbour") else w for w in tokens]
            tokens = [w for w in tokens if not w.lower().startswith("dawn")]
        if s_idx == 2:
            # Insert an extra spoken word.
            tokens.insert(1, "extra")
        for w_idx, tok in enumerate(tokens):
            if s_idx == 3 and w_idx == 2:
                # Insert a 3.5s silence pause mid-sentence.
                t += 3.5
            words.append(Word(tok, t, t + 0.3, 0.92))
            t += 0.35
        t += 0.25

    tracks = make_tracks([t + 1.0])
    result = align(sentences, words, tracks, log=lambda *_: None)
    doc_hrefs = {idx: doc.href for idx, doc in enumerate(package.docs)}
    analysis = analyze_narration(
        sentences,
        words,
        result,
        tracks,
        long_pause_seconds=2.5,
        min_confidence=0.75,
        doc_hrefs=doc_hrefs,
    )
    kinds = {issue["kind"] for issue in analysis["issues"]}
    assert {"omission", "insertion", "substitution", "long_pause"} <= kinds
    assert analysis["summary"]["total_issues"] == len(analysis["issues"])
    assert len(analysis["tracks"]) == 1
    required_keys = {
        "id",
        "kind",
        "document",
        "sentence_id",
        "track_index",
        "audio_file",
        "book_time",
        "track_time",
        "duration",
        "book_text",
        "spoken_text",
        "context",
    }
    for issue in analysis["issues"]:
        assert required_keys <= set(issue.keys())
        assert issue["id"].startswith("P-")
        assert issue["document"].endswith(".xhtml")


def test_exports_and_bundle_creation(tmp_path):
    analysis = {
        "version": 1,
        "summary": {
            "total_issues": 2,
            "omission": 1,
            "insertion": 0,
            "substitution": 0,
            "long_pause": 1,
            "sentences_checked": 10,
            "skipped_sentences": 0,
            "long_pause_seconds": 2.5,
            "min_confidence": 0.75,
        },
        "issues": [
            {
                "id": "P-0001",
                "kind": "omission",
                "document": "chapter1.xhtml",
                "sentence_id": "ra-1-2",
                "track_index": 1,
                "audio_file": "part001.mp3",
                "book_time": 10.5,
                "track_time": 10.5,
                "duration": 1.2,
                "book_text": "very | loud",
                "spoken_text": "",
                "context": "A very | loud sound.",
            },
            {
                "id": "P-0002",
                "kind": "long_pause",
                "document": "chapter2.xhtml",
                "sentence_id": "ra-2-1",
                "track_index": 2,
                "audio_file": "part002.mp3",
                "book_time": 120.0,
                "track_time": 20.0,
                "duration": 3.4,
                "book_text": "",
                "spoken_text": "",
                "context": "...end [pause 3.40s] start...",
            },
        ],
        "tracks": [
            {
                "index": 1,
                "audio_file": "part001.mp3",
                "href": "audio/part001.mp3",
                "offset": 0.0,
                "duration": 100.0,
            },
            {
                "index": 2,
                "audio_file": "part002.mp3",
                "href": "audio/part002.mp3",
                "offset": 100.0,
                "duration": 60.0,
            },
        ],
    }

    md = export_pickups_markdown(analysis)
    assert "# Audiobook Pickup List" in md
    assert r"very \| loud" in md
    assert "P-0001" in md and "P-0002" in md

    csv_text = export_pickups_csv(analysis)
    rows = list(csv.DictReader(io.StringIO(csv_text)))
    assert len(rows) == 2
    assert rows[0]["kind"] == "omission"
    assert rows[1]["track_time"] == "20.0"

    reaper = export_daw_markers(analysis, daw="reaper")
    reaper_rows = list(csv.reader(io.StringIO(reaper)))
    assert reaper_rows[0] == ["#", "Name", "Start", "End", "Length", "Color"]
    assert len(reaper_rows) == 3
    assert reaper_rows[1][0] == "R1"

    audition = export_daw_markers(analysis, daw="audition")
    aud_lines = audition.strip().splitlines()
    assert aud_lines[0] == "Name\tStart\tDuration\tTime Format\tType\tDescription"
    assert len(aud_lines) == 3

    protools = export_daw_markers(analysis, daw="protools")
    assert "M A R K E R S  L I S T I N G" in protools
    assert "#\tLOCATION\tTIME REFERENCE\tUNITS\tNAME\tCOMMENTS" in protools
    assert "P-0001" in protools

    with pytest.raises(InputError):
        export_daw_markers(analysis, daw="garageband")

    bundle = write_proof_bundle(str(tmp_path / "bundle"), analysis, daw="protools")
    assert set(bundle.keys()) == {"json", "markdown", "csv", "markers", "html"}
    assert Path(bundle["markers"]).name == "markers-protools.txt"
    for path in bundle.values():
        assert Path(path).is_file()
    payload = json.loads(Path(bundle["json"]).read_text(encoding="utf-8"))
    assert payload["analysis"]["summary"]["total_issues"] == 2
    html_text = Path(bundle["html"]).read_text(encoding="utf-8")
    assert 'src="audio/part001.mp3"' in html_text
    assert 'src="audio/part002.mp3"' in html_text


def test_write_proof_report_local_audio_and_split_offsets(tmp_path, monkeypatch):
    package, _, words, tracks, result = _prepared(tmp_path)
    source_audio = tmp_path / "media" / "mono book.m4b"
    source_audio.parent.mkdir(parents=True, exist_ok=True)
    source_audio.write_bytes(b"fake-m4b")
    tracks[0].source = str(source_audio)
    tracks[0].offset = 10.0
    tracks[0].source_offset = 120.0
    result.timed[0].track_index = tracks[0].index
    result.timed[0].start = 15.5
    result.timed[0].end = 18.0
    result.timed[0].drift = 5.5
    report = _report(tmp_path, package, result, tracks)

    html_path = tmp_path / "out" / "proof.html"
    write_proof_report(
        str(html_path),
        package=package,
        result=result,
        tracks=tracks,
        asr_words=words,
        report=report,
        drift_threshold=2.5,
    )
    content = html_path.read_text(encoding="utf-8")
    src_match = re.search(r'<audio[^>]*data-track="1"[^>]*src="([^"]+)"', content)
    assert src_match is not None
    src = src_match.group(1)
    assert "audio/part001" not in src
    assert (html_path.parent / unquote(src)).resolve() == source_audio.resolve()
    assert (html_path.parent / unquote(src)).is_file()
    # book_time 15.5 - track.offset 10.0 = track_time 5.5; + source_offset 120.0 = 125.5
    assert 'data-time="125.500"' in content

    # Remote audio keeps https:// URL and seeks relative to the split track (5.5s).
    remote_html = tmp_path / "out" / "remote-proof.html"
    write_proof_report(
        str(remote_html),
        package=package,
        result=result,
        tracks=tracks,
        asr_words=words,
        report=report,
        drift_threshold=2.5,
        audio_sources={1: "https://cdn.example.com/audio/part001.m4a"},
    )
    remote_content = remote_html.read_text(encoding="utf-8")
    assert 'src="https://cdn.example.com/audio/part001.m4a"' in remote_content
    assert 'data-time="5.500"' in remote_content

    # Cross-drive fallback emits a trusted file:// URI.
    real_relpath = os.path.relpath

    def cross_drive_relpath(path, start=None):
        raise ValueError("path is on mount 'C:', start on mount 'D:'")

    monkeypatch.setattr(os.path, "relpath", cross_drive_relpath)
    try:
        cross_html = tmp_path / "out" / "cross-proof.html"
        write_proof_report(
            str(cross_html),
            package=package,
            result=result,
            tracks=tracks,
            asr_words=words,
            report=report,
            drift_threshold=2.5,
        )
    finally:
        monkeypatch.setattr(os.path, "relpath", real_relpath)
    cross_content = cross_html.read_text(encoding="utf-8")
    expected_uri = source_audio.resolve().as_uri()
    assert f'src="{expected_uri}"' in cross_content


def test_write_proof_bundle_uses_real_source_and_source_offset(tmp_path):
    audio_file = tmp_path / "audiobook.m4b"
    audio_file.write_bytes(b"fake")
    analysis = {
        "version": 1,
        "summary": {
            "total_issues": 1,
            "omission": 1,
            "insertion": 0,
            "substitution": 0,
            "long_pause": 0,
            "sentences_checked": 2,
            "skipped_sentences": 0,
            "long_pause_seconds": 2.5,
            "min_confidence": 0.75,
        },
        "issues": [
            {
                "id": "P-0001",
                "kind": "omission",
                "document": "chapter1.xhtml",
                "sentence_id": "ra-1-1",
                "track_index": 2,
                "audio_file": "audiobook.m4b",
                "book_time": 135.0,
                "track_time": 15.0,
                "duration": 1.0,
                "book_text": "hello",
                "spoken_text": "",
                "context": "hello world",
            }
        ],
        "tracks": [
            {
                "index": 2,
                "audio_file": "audiobook.m4b",
                "href": "audio/part002.m4a",
                "source": str(audio_file),
                "offset": 120.0,
                "source_offset": 120.0,
                "duration": 60.0,
            }
        ],
    }
    bundle = write_proof_bundle(str(tmp_path / "bundle"), analysis)
    html_path = Path(bundle["html"])
    html_text = html_path.read_text(encoding="utf-8")
    src_match = re.search(r'<audio[^>]*data-track="2"[^>]*src="([^"]+)"', html_text)
    assert src_match is not None
    assert (html_path.parent / unquote(src_match.group(1))).resolve() == audio_file.resolve()
    assert 'data-time="135.000"' in html_text
    assert 'preload="metadata"' in html_text
    assert 'preload="none"' not in html_text
    assert "loadedmetadata" in html_text
    assert "{ once: true }" in html_text
    node = shutil.which("node")
    if node:
        script_match = re.search(r"<script>(.*?)</script>", html_text, re.DOTALL)
        assert script_match is not None
        js_file = tmp_path / "proof-check.js"
        js_file.write_text(script_match.group(1), encoding="utf-8")
        proc = subprocess.run([node, "--check", str(js_file)], capture_output=True, text=True)
        assert proc.returncode == 0, proc.stderr


def test_analyze_narration_handles_empty_alignment(tmp_path):
    _, _, words, tracks, result = _prepared(tmp_path)
    result.timed = []
    analysis = analyze_narration([], words, result, tracks)
    assert analysis["summary"]["total_issues"] == 0
    assert analysis["summary"]["low_asr_confidence"] == 0
    assert analysis["issues"] == []
    assert analysis["sentences"] == []
    assert "No narration discrepancies detected." in export_pickups_markdown(analysis)


def test_analyze_narration_boundary_substitution_and_overlapping_timestamps(tmp_path):
    # Case (a): Aesop-style boundary mismatch ("Fisherman!" vs "Fishman." after sentence end).
    epub_path = build_epub(
        str(tmp_path / "aesop.epub"),
        chapters=[
            (
                "Fable",
                '<p>"Please spare me, Mr. Fisherman! '
                'I am so small it is not worth carrying me."</p>',
            )
        ],
    )
    package = load_epub(epub_path)
    sentences = [s for doc in package.docs for s in doc.sentences]
    assert len(sentences) == 2

    words = [
        Word("Please", 1.0, 1.3, 0.95),
        Word("spare", 1.35, 1.65, 0.95),
        Word("me,", 1.7, 1.95, 0.95),
        Word("Mr.", 2.0, 2.25, 0.95),
        Word("Fishman.", 2.55, 3.0, 0.40),
        Word("I", 3.3, 3.45, 0.96),
        Word("am", 3.5, 3.65, 0.96),
        Word("so", 3.7, 3.85, 0.96),
        Word("small", 3.9, 4.2, 0.96),
        Word("it", 4.25, 4.4, 0.96),
        Word("is", 4.45, 4.6, 0.96),
        Word("not", 4.65, 4.85, 0.96),
        Word("worth", 4.9, 5.15, 0.96),
        Word("carrying", 5.2, 5.6, 0.96),
        Word("me.", 5.65, 5.9, 0.96),
    ]
    tracks = make_tracks([8.0])
    result = align(sentences, words, tracks, log=lambda *_: None)
    doc_hrefs = {idx: doc.href for idx, doc in enumerate(package.docs)}
    analysis = analyze_narration(
        sentences, words, result, tracks, doc_hrefs=doc_hrefs, min_confidence=0.75
    )
    assert len(analysis["issues"]) == 1
    issue = analysis["issues"][0]
    assert issue["kind"] == "substitution"
    assert issue["book_text"] == "Fisherman!"
    assert issue["spoken_text"] == "Fishman."
    assert issue["context_before"] == '"Please spare me, Mr.'
    assert issue["context_after"] == ""

    # Case (b): 100% clean alignment with slightly overlapping ASR word timestamps.
    overlap_epub = build_epub(
        str(tmp_path / "overlap.epub"),
        chapters=[("Overlap", "<p>One two three. Four five six.</p>")],
    )
    pkg2 = load_epub(overlap_epub)
    sents2 = [s for doc in pkg2.docs for s in doc.sentences]
    overlap_words = [
        Word("One", 0.1, 0.5, 0.98),
        Word("two", 0.6, 1.0, 0.98),
        Word("three.", 1.8, 2.3, 0.98),
        Word("Four", 2.1, 2.4, 0.98),
        Word("five", 2.5, 2.8, 0.98),
        Word("six.", 2.9, 3.2, 0.98),
    ]
    tracks2 = make_tracks([5.0])
    res2 = align(sents2, overlap_words, tracks2, log=lambda *_: None)
    analysis2 = analyze_narration(
        sents2, overlap_words, res2, tracks2, doc_hrefs={0: pkg2.docs[0].href}
    )
    assert analysis2["issues"] == []


def test_analyze_narration_suppresses_compound_and_hyphenated_spacing(tmp_path):
    epub_path = build_epub(
        str(tmp_path / "compounds.epub"),
        chapters=[
            (
                "Compounds",
                "<p>It is not worth while to wait in the farmyard. "
                "The rooster stood on the hen-house, proud of his farmyard. "
                "A farmyard bad habit.</p>",
            )
        ],
    )
    package = load_epub(epub_path)
    sentences = [s for doc in package.docs for s in doc.sentences]
    spoken_tokens = [
        "It", "is", "not", "worthwhile", "to", "wait", "in", "the", "farm", "yard.",
        "The", "rooster", "stood", "on", "the", "hen", "house,", "proud", "of", "his",
        "farm", "yard.",
        "A", "farm", "yard", "dead", "habit.",
    ]
    words = [
        Word(tok, idx * 0.35 + 0.1, idx * 0.35 + 0.38, 0.95)
        for idx, tok in enumerate(spoken_tokens)
    ]
    tracks = make_tracks([len(spoken_tokens) * 0.4 + 2.0])
    result = align(sentences, words, tracks, log=lambda *_: None)
    analysis = analyze_narration(
        sentences, words, result, tracks, doc_hrefs={0: package.docs[0].href}
    )
    assert len(analysis["issues"]) == 1
    assert analysis["issues"][0]["kind"] == "substitution"
    assert analysis["issues"][0]["book_text"] == "bad"
    assert analysis["issues"][0]["spoken_text"] == "dead"


def test_analyze_narration_min_confidence_and_low_asr_tags(tmp_path):
    epub_path = build_epub(
        str(tmp_path / "conf.epub"),
        chapters=[
            (
                "Conf",
                "<p>The ship left early today. Quiet birds sang loudly. "
                "Clear skies stayed bright.</p>",
            )
        ],
    )
    package = load_epub(epub_path)
    sentences = [s for doc in package.docs for s in doc.sentences]
    spoken = [
        ("The", 0.95), ("boat", 0.22), ("left", 0.95), ("early", 0.95), ("today.", 0.95),
        ("Quiet", 0.95), ("extra", 0.30), ("birds", 0.95), ("sang", 0.95),
        ("Clear", 0.95), ("clouds", 0.92), ("stayed", 0.95), ("bright.", 0.95),
    ]
    words = [
        Word(txt, i * 0.4 + 0.1, i * 0.4 + 0.38, prob)
        for i, (txt, prob) in enumerate(spoken)
    ]
    tracks = make_tracks([len(spoken) * 0.5 + 2.0])
    result = align(sentences, words, tracks, log=lambda *_: None)
    analysis = analyze_narration(
        sentences,
        words,
        result,
        tracks,
        min_confidence=0.75,
        doc_hrefs={0: package.docs[0].href},
    )
    assert analysis["summary"]["low_asr_confidence"] == 2
    by_spoken = {it["spoken_text"]: it for it in analysis["issues"]}
    assert by_spoken["boat"]["asr_confidence"] == pytest.approx(0.22)
    assert by_spoken["boat"]["low_asr_confidence"] is True
    assert by_spoken["extra"]["low_asr_confidence"] is True
    assert by_spoken["clouds"]["low_asr_confidence"] is False
    omission = next(it for it in analysis["issues"] if it["kind"] == "omission")
    assert omission["asr_confidence"] is None
    assert omission["low_asr_confidence"] is False

    # Default exports exclude low-ASR-confidence guesses while staying transparent.
    md = export_pickups_markdown(analysis)
    assert "2 low-confidence ASR guesses filtered out" in md
    assert "clouds" in md and "loudly" in md
    assert "boat" not in md and "extra" not in md

    csv_text = export_pickups_csv(analysis)
    rows = list(csv.DictReader(io.StringIO(csv_text)))
    assert len(rows) == 2
    assert all(r["low_asr_confidence"] == "" for r in rows)

    aud = export_daw_markers(analysis, daw="audition")
    assert "Low ASR conf." not in aud
    assert len(aud.strip().splitlines()) == 3

    # Opting in via include_low_confidence=True restores all issues in exports.
    md_all = export_pickups_markdown(analysis, include_low_confidence=True)
    assert "Low ASR conf." in md_all
    assert "boat" in md_all and "extra" in md_all

    csv_all = export_pickups_csv(analysis, include_low_confidence=True)
    rows_all = list(csv.DictReader(io.StringIO(csv_all)))
    assert len(rows_all) == 4
    assert any(r["low_asr_confidence"] == "Low ASR conf." for r in rows_all)

    aud_all = export_daw_markers(analysis, daw="audition", include_low_confidence=True)
    assert "Low ASR conf." in aud_all
    assert len(aud_all.strip().splitlines()) == 5

    # Bundle keeps all issues in JSON & HTML, filters low-ASR from pickups & DAW markers by default.
    bundle_default = write_proof_bundle(
        str(tmp_path / "bundle-default"), analysis, daw="audition"
    )
    json_default = json.loads(Path(bundle_default["json"]).read_text(encoding="utf-8"))
    assert len(json_default["analysis"]["issues"]) == 4
    csv_default_text = Path(bundle_default["csv"]).read_text(encoding="utf-8")
    csv_default_rows = list(csv.DictReader(io.StringIO(csv_default_text)))
    assert len(csv_default_rows) == 2
    assert "filtered out" in Path(bundle_default["markdown"]).read_text(encoding="utf-8")
    assert "Low ASR conf." not in Path(bundle_default["markers"]).read_text(encoding="utf-8")
    bundle_html = Path(bundle_default["html"]).read_text(encoding="utf-8")
    assert 'data-low-asr="true"' in bundle_html
    assert 'id="hide-low-asr" checked' in bundle_html

    bundle_all = write_proof_bundle(
        str(tmp_path / "bundle-all"),
        analysis,
        daw="audition",
        include_low_confidence=True,
    )
    csv_all_rows = list(csv.DictReader(io.StringIO(Path(bundle_all["csv"]).read_text("utf-8"))))
    assert len(csv_all_rows) == 4
    assert "Low ASR conf." in Path(bundle_all["markers"]).read_text(encoding="utf-8")

    html_text = build_proof_html(_report(tmp_path, package, result, tracks), analysis["issues"])
    assert "Low ASR conf." in html_text
    assert 'data-low-asr="true"' in html_text
    assert 'id="hide-low-asr" checked' in html_text


def test_split_track_source_offset_consistency_and_pause_boundaries(tmp_path):
    # Split-chapter monolithic track: source_offset=120.0 must be included once everywhere.
    epub_path = build_epub(
        str(tmp_path / "split.epub"),
        chapters=[
            ("Ch1", "<p>The ship left the harbour at dawn. Sailors checked every line.</p>"),
            ("Ch2", "<p>Morning arrived over calm water. The voyage continued smoothly.</p>"),
        ],
    )
    package = load_epub(epub_path)
    sentences = [s for doc in package.docs for s in doc.sentences]
    words: list[Word] = []
    t = 12.0
    for s_idx, sent in enumerate(sentences):
        if s_idx == 2:
            # 4.0s pause across chapter boundary (doc 0 -> doc 1) must NOT be flagged.
            t += 4.0
        for w_idx, tok in enumerate(sent.words):
            spoken = "pier" if (s_idx == 0 and tok == "harbour") else tok
            if s_idx == 3 and w_idx == 2:
                # 3.5s pause mid-sentence in same file and chapter MUST be flagged.
                t += 3.5
            words.append(Word(spoken, t, t + 0.3, 0.94))
            t += 0.35
        t += 0.25

    mono_audio = tmp_path / "mono.m4b"
    mono_audio.write_bytes(b"fake-m4b")
    tracks = make_tracks([t + 5.0])
    tracks[0].source = str(mono_audio)
    tracks[0].offset = 10.0
    tracks[0].source_offset = 120.0
    result = align(sentences, words, tracks, log=lambda *_: None)
    doc_hrefs = {idx: doc.href for idx, doc in enumerate(package.docs)}
    analysis = analyze_narration(
        sentences, words, result, tracks, long_pause_seconds=2.5, doc_hrefs=doc_hrefs
    )

    pauses = [it for it in analysis["issues"] if it["kind"] == "long_pause"]
    assert len(pauses) == 1
    assert pauses[0]["document"] == "chapter2.xhtml"

    sub = next(it for it in analysis["issues"] if it["kind"] == "substitution")
    expected_track_time = round((sub["book_time"] - 10.0) + 120.0, 3)
    assert sub["track_time"] == pytest.approx(expected_track_time)

    bundle = write_proof_bundle(str(tmp_path / "bundle"), analysis, daw="audition")
    json_data = json.loads(Path(bundle["json"]).read_text(encoding="utf-8"))
    json_sub = next(it for it in json_data["analysis"]["issues"] if it["kind"] == "substitution")
    assert json_sub["track_time"] == pytest.approx(expected_track_time)
    assert f"{expected_track_time:.3f}" in Path(bundle["html"]).read_text(encoding="utf-8")
    # Never double-add source_offset (would be +240.0).
    assert f"{expected_track_time + 120.0:.3f}" not in Path(bundle["html"]).read_text("utf-8")
    assert f"{expected_track_time}" in Path(bundle["csv"]).read_text(encoding="utf-8")
    assert "0:02:" in Path(bundle["markdown"]).read_text(encoding="utf-8")
    assert "mono.m4b @ 0:02:" in Path(bundle["markers"]).read_text(encoding="utf-8")

    # Multi-file pause across two different audio files must NEVER be flagged.
    multi_epub = build_epub(
        str(tmp_path / "multi.epub"),
        chapters=[("One", "<p>First sentence here. Second sentence follows.</p>")],
    )
    mpkg = load_epub(multi_epub)
    msents = [s for doc in mpkg.docs for s in doc.sentences]
    mwords = [
        Word("First", 1.0, 1.3, 0.95),
        Word("sentence", 1.4, 1.7, 0.95),
        Word("here.", 1.8, 2.1, 0.95),
        Word("Second", 6.5, 6.8, 0.95),
        Word("sentence", 6.9, 7.2, 0.95),
        Word("follows.", 7.3, 7.6, 0.95),
    ]
    mtracks = make_tracks([5.0, 5.0])
    mtracks[0].source = str(tmp_path / "part1.mp3")
    mtracks[1].source = str(tmp_path / "part2.mp3")
    mres = align(msents, mwords, mtracks, log=lambda *_: None)
    manalysis = analyze_narration(
        msents, mwords, mres, mtracks, long_pause_seconds=2.5, doc_hrefs={0: mpkg.docs[0].href}
    )
    assert [it for it in manalysis["issues"] if it["kind"] == "long_pause"] == []


def test_proof_html_renders_inline_pause_chip_never_no_text(tmp_path):
    package, _, _, tracks, result = _prepared(tmp_path)
    report = _report(tmp_path, package, result, tracks)
    issues = [
        {
            "id": "P-0001",
            "kind": "long_pause",
            "document": "chapter1.xhtml",
            "sentence_id": "ra-1-2",
            "track_index": 1,
            "audio_file": "part001.mp3",
            "book_time": 12.0,
            "track_time": 12.0,
            "duration": 3.15,
            "book_text": "",
            "spoken_text": "",
            "context": "...caught a small fish. [pause 3.15s] A Fisherman...",
            "context_before": "...caught a small fish.",
            "context_after": "A Fisherman...",
        },
        {
            "id": "P-0002",
            "kind": "long_pause",
            "document": "chapter1.xhtml",
            "sentence_id": "ra-1-3",
            "track_index": 1,
            "audio_file": "part001.mp3",
            "book_time": 22.0,
            "track_time": 22.0,
            "duration": 2.8,
            "book_text": "",
            "spoken_text": "",
            "context": "...legacy end [pause 2.80s] legacy start...",
        },
    ]
    page = build_proof_html(report, issues)
    assert '<span class="pause-chip">3.15s pause</span>' in page
    assert '<span class="pause-chip">2.80s pause</span>' in page
    assert "caught a small fish." in page
    assert "legacy end" in page and "legacy start..." in page
    assert "(no text)" not in page


def test_proof_html_embeds_safe_json_and_readalong_sentences(tmp_path):
    package, sentences, words, tracks, result = _prepared(tmp_path)
    report = _report(tmp_path, package, result, tracks)

    # Zero flagged issues with sentences auto-opens Read-Along tab.
    report_path = tmp_path / "zero-issues.html"
    write_proof_report(
        str(report_path),
        package=package,
        result=result,
        tracks=tracks,
        asr_words=words,
        report=report,
    )
    html_text = report_path.read_text(encoding="utf-8")
    data_match = re.search(
        r'<script id="readalign-data" type="application/json">(.*?)</script>',
        html_text,
        re.DOTALL,
    )
    assert data_match is not None
    payload = json.loads(data_match.group(1))
    assert payload["meta"]["default_tab"] == "readalong"
    assert len(payload["sentences"]) == len(result.timed)

    # Bundle also embeds sentences from analyze_narration.
    doc_hrefs = {idx: doc.href for idx, doc in enumerate(package.docs)}
    analysis = analyze_narration(sentences, words, result, tracks, doc_hrefs=doc_hrefs)
    bundle = write_proof_bundle(str(tmp_path / "bundle"), analysis, report=report)
    bundle_html = Path(bundle["html"]).read_text(encoding="utf-8")
    b_match = re.search(
        r'<script id="readalign-data" type="application/json">(.*?)</script>',
        bundle_html,
        re.DOTALL,
    )
    assert b_match is not None
    b_payload = json.loads(b_match.group(1))
    assert len(b_payload["sentences"]) == len(result.timed)

    # XSS payload is safely escaped in both SSR HTML and embedded JSON.
    xss = '</script><script>alert("xss")</script><img src=x onerror=alert(1)>'
    xss_page = build_proof_html(
        report,
        [
            {
                "id": "P-0001",
                "kind": "substitution",
                "document": "c1.xhtml",
                "sentence_id": "s1",
                "track_index": 1,
                "audio_file": "a.mp3",
                "book_time": 1.0,
                "track_time": 1.0,
                "duration": 0.5,
                "book_text": xss,
                "spoken_text": "safe",
                "context": xss,
            }
        ],
        title=xss,
        sentences=[
            {
                "id": "s1",
                "document": "c1.xhtml",
                "doc_index": 0,
                "text": xss,
                "track_index": 1,
                "audio_file": "a.mp3",
                "book_time": 1.0,
                "track_time": 1.0,
                "duration": 1.0,
            }
        ],
    )
    assert "<script>alert(" not in xss_page
    assert "<img src=x" not in xss_page
    xss_match = re.search(
        r'<script id="readalign-data" type="application/json">(.*?)</script>',
        xss_page,
        re.DOTALL,
    )
    assert xss_match is not None
    assert json.loads(xss_match.group(1))["meta"]["title"] == xss


def test_proof_html_theme_toggle_triage_and_exports_syntax_valid(tmp_path):
    package, _, _, tracks, result = _prepared(tmp_path)
    report = _report(tmp_path, package, result, tracks)
    page = build_proof_html(report, [], audio_sources={1: "audio/p1.mp3"})
    # Booyaka Instrument v3 Pure Paper / Crisp Obsidian + Signal Terracotta tokens
    assert "#f8f8f9" in page and "#0c0c0d" in page
    assert "#d94e2a" in page and "#f06a43" in page
    assert "--surface-2" in page and "--shadow-sm" in page and "--shadow-md" in page
    assert "accent-color: var(--accent)" in page
    assert "#0f172a" not in page.lower() and "#1e293b" not in page.lower()
    assert "booyaka:theme" in page
    assert '<svg class="brand-mark"' in page
    assert 'html[data-embed="1"]' in page
    assert 'get("embed") === "1"' in page
    assert 'addEventListener("message"' in page
    assert "ev.origin !== window.location.origin" in page
    assert 'class="sw-track"' in page
    assert 'class="sw-thumb"' in page
    assert "Booyaka101 \u00b7 Local-first proofing workbench \u00b7 Press ? for shortcuts" in page
    assert 'data-action="toggle-theme"' in page
    assert 'data-theme="dark"' in page
    assert "PRE_ROLL = 0.6" in page
    assert "POST_ROLL = 0.6" in page
    assert "pickups-confirmed.md" in page
    assert "pickups-confirmed.csv" in page
    assert "markers-reaper.csv" in page
    assert "onclick=" not in page.lower()
    assert "\u2014" not in page

    node = shutil.which("node")
    if node:
        script_match = re.search(r"<script>(.*?)</script>", page, re.DOTALL)
        assert script_match is not None
        js_file = tmp_path / "studio-check.js"
        js_file.write_text(script_match.group(1), encoding="utf-8")
        proc = subprocess.run([node, "--check", str(js_file)], capture_output=True, text=True)
        assert proc.returncode == 0, proc.stderr


def test_analyze_narration_suppresses_long_pause_after_heading(tmp_path):
    epub_path = build_epub(
        str(tmp_path / "heading_pause.epub"),
        chapters=[
            (
                "Fables",
                "<h1>The Fox and the Crow</h1>"
                "<p>A fox once saw a crow with cheese.</p>"
                "<h2>The Moral</h2>"
                "<p>Do not trust flatterers in the woods.</p>",
            )
        ],
    )
    package = load_epub(epub_path)
    sentences = [s for doc in package.docs for s in doc.sentences]
    assert [s.is_heading for s in sentences] == [True, False, True, False]

    words: list[Word] = []
    t = 0.5
    for s_idx, sent in enumerate(sentences):
        for w_idx, tok in enumerate(sent.words):
            if s_idx == 3 and w_idx == 3:
                # 3.6s mid-paragraph pause MUST still be flagged.
                t += 3.6
            words.append(Word(tok, t, t + 0.3, 0.96))
            t += 0.35
        if sent.is_heading:
            # 3.2s pause after <h1> and <h2> is normal pacing and must NOT be flagged.
            t += 3.2
        else:
            t += 0.4

    tracks = make_tracks([t + 2.0])
    result = align(sentences, words, tracks, log=lambda *_: None)
    analysis = analyze_narration(
        sentences,
        words,
        result,
        tracks,
        long_pause_seconds=2.5,
        doc_hrefs={0: package.docs[0].href},
    )
    pauses = [it for it in analysis["issues"] if it["kind"] == "long_pause"]
    assert len(pauses) == 1
    assert pauses[0]["sentence_id"] == sentences[3].fragment_id


def test_proof_html_all_low_asr_empty_state_and_markdown_notice(tmp_path):
    package, _, _, tracks, result = _prepared(tmp_path)
    report = _report(tmp_path, package, result, tracks)
    low_only_issues = [
        {
            "id": "P-0001",
            "kind": "substitution",
            "document": "chapter1.xhtml",
            "sentence_id": "ra-1-1",
            "track_index": 1,
            "audio_file": "part001.mp3",
            "book_time": 1.0,
            "track_time": 1.0,
            "duration": 0.4,
            "book_text": "harbour",
            "spoken_text": "arbor",
            "context": "The ship left the harbour.",
            "asr_confidence": 0.31,
            "low_asr_confidence": True,
        },
        {
            "id": "P-0002",
            "kind": "insertion",
            "document": "chapter1.xhtml",
            "sentence_id": "ra-1-2",
            "track_index": 1,
            "audio_file": "part001.mp3",
            "book_time": 5.0,
            "track_time": 5.0,
            "duration": 0.3,
            "book_text": "",
            "spoken_text": "uh",
            "context": "Dawn broke early.",
            "asr_confidence": 0.18,
            "low_asr_confidence": True,
        },
    ]
    page = build_proof_html(report, low_only_issues, audio_sources={1: "audio/p1.mp3"})
    assert 'id="hide-low-asr" checked' in page
    assert 'class="issue-list hidden" id="issue-list"' in page
    assert 'class="empty" id="filter-empty"' in page
    assert "All 2 flagged items are low-confidence ASR guesses (likely transcriber noise)." in page
    assert "Uncheck 'Hide low-ASR noise' above to inspect them" in page
    assert "\u2014" not in page
    assert "#0f172a" not in page.lower() and "#1e293b" not in page.lower()

    # When there are no low-ASR issues, the checkbox is not checked by default.
    high_only = [{**low_only_issues[0], "asr_confidence": 0.94, "low_asr_confidence": False}]
    clean_page = build_proof_html(report, high_only)
    assert 'id="hide-low-asr" checked' not in clean_page
    assert 'id="hide-low-asr">' in clean_page

    # Markdown export reports the filtered-out count cleanly when all issues are low-ASR.
    analysis = {
        "version": 1,
        "summary": {
            "total_issues": 2,
            "omission": 0,
            "insertion": 1,
            "substitution": 1,
            "long_pause": 0,
            "low_asr_confidence": 2,
            "sentences_checked": 2,
            "skipped_sentences": 0,
            "long_pause_seconds": 2.5,
            "min_confidence": 0.75,
        },
        "issues": low_only_issues,
        "tracks": [],
    }
    md = export_pickups_markdown(analysis)
    assert "No high-confidence narration discrepancies detected" in md
    assert "2 low-confidence ASR guesses filtered out" in md
    assert "P-0001" not in md and "P-0002" not in md

    node = shutil.which("node")
    if node:
        script_match = re.search(r"<script>(.*?)</script>", page, re.DOTALL)
        assert script_match is not None
        js_file = tmp_path / "low-asr-check.js"
        js_file.write_text(script_match.group(1), encoding="utf-8")
        proc = subprocess.run([node, "--check", str(js_file)], capture_output=True, text=True)
        assert proc.returncode == 0, proc.stderr


def test_proof_html_word_granularity_embeds_word_timings_and_omits_in_sentence_mode(tmp_path):
    package, _, words, tracks, result = _prepared(tmp_path)
    assert any(entry.word_timings for entry in result.timed)

    # Word granularity embeds "w" word arrays, "granularity": "word", and Word-by-word sync badge.
    word_report = _report(tmp_path, package, result, tracks)
    word_report["granularity"] = "word"
    word_html_path = tmp_path / "proof-word.html"
    write_proof_report(
        str(word_html_path),
        package=package,
        result=result,
        tracks=tracks,
        asr_words=words,
        report=word_report,
    )
    word_html = word_html_path.read_text(encoding="utf-8")
    assert "Word-by-word sync" in word_html
    assert ".ra-word" in word_html
    assert "active-word" in word_html
    assert "requestAnimationFrame" in word_html
    assert "cancelAnimationFrame" in word_html
    assert "wList[wFound].end + 0.06" in word_html
    assert "wList[wFound].end + 0.2" not in word_html
    assert "highlightActiveSentence(String(s.track_index), wStart)" in word_html

    word_match = re.search(
        r'<script id="readalign-data" type="application/json">(.*?)</script>',
        word_html,
        re.DOTALL,
    )
    assert word_match is not None
    word_payload = json.loads(word_match.group(1))
    assert word_payload["granularity"] == "word"
    assert word_payload["sentences"]
    for sent in word_payload["sentences"]:
        assert "w" in sent and len(sent["w"]) > 0
        for item in sent["w"]:
            assert len(item) == 3
            assert isinstance(item[0], str)
            assert isinstance(item[1], (int, float))
            assert isinstance(item[2], (int, float))
            assert item[2] >= item[1] >= 0.0

    # Sentence granularity omits "w" arrays to keep HTML compact and shows Sentence sync badge.
    sent_report = _report(tmp_path, package, result, tracks)
    sent_report["granularity"] = "sentence"
    sent_html_path = tmp_path / "proof-sentence.html"
    write_proof_report(
        str(sent_html_path),
        package=package,
        result=result,
        tracks=tracks,
        asr_words=words,
        report=sent_report,
    )
    sent_html = sent_html_path.read_text(encoding="utf-8")
    assert "Sentence sync" in sent_html
    sent_match = re.search(
        r'<script id="readalign-data" type="application/json">(.*?)</script>',
        sent_html,
        re.DOTALL,
    )
    assert sent_match is not None
    sent_payload = json.loads(sent_match.group(1))
    assert sent_payload["granularity"] == "sentence"
    assert sent_payload["sentences"]
    assert all("w" not in sent for sent in sent_payload["sentences"])

    node = shutil.which("node")
    if node:
        script_match = re.search(r"<script>(.*?)</script>", word_html, re.DOTALL)
        assert script_match is not None
        js_file = tmp_path / "word-hl-check.js"
        js_file.write_text(script_match.group(1), encoding="utf-8")
        proc = subprocess.run([node, "--check", str(js_file)], capture_output=True, text=True)
        assert proc.returncode == 0, proc.stderr


def test_analyze_narration_emits_word_timings_by_default_and_respects_sentence_mode(tmp_path):
    from readalign.errors import InputError

    package, sentences, words, tracks, result = _prepared(tmp_path)
    assert any(entry.word_timings for entry in result.timed)
    doc_hrefs = {idx: doc.href for idx, doc in enumerate(package.docs)}

    word_analysis = analyze_narration(sentences, words, result, tracks, doc_hrefs=doc_hrefs)
    assert word_analysis["granularity"] == "word"
    assert word_analysis["sentences"]
    assert "w" in word_analysis["sentences"][0]
    first_words = word_analysis["sentences"][0]["w"]
    assert len(first_words) > 0
    for triple in first_words:
        assert len(triple) == 3
        assert isinstance(triple[0], str)
        assert triple[2] >= triple[1] >= 0.0

    # write_proof_bundle preserves word granularity in proof.html payload.
    report = _report(tmp_path, package, result, tracks)
    bundle = write_proof_bundle(str(tmp_path / "word-bundle"), word_analysis, report=report)
    bundle_html = Path(bundle["html"]).read_text(encoding="utf-8")
    payload = json.loads(
        re.search(
            r'<script id="readalign-data" type="application/json">(.*?)</script>',
            bundle_html,
            re.DOTALL,
        ).group(1)
    )
    assert payload["granularity"] == "word"
    assert "w" in payload["sentences"][0]

    sent_analysis = analyze_narration(
        sentences, words, result, tracks, doc_hrefs=doc_hrefs, granularity="sentence"
    )
    assert sent_analysis["granularity"] == "sentence"
    assert all("w" not in row for row in sent_analysis["sentences"])

    with pytest.raises(InputError, match="granularity"):
        analyze_narration(sentences, words, result, tracks, granularity="paragraph")
