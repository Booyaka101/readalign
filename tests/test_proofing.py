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
    assert analysis["issues"] == []
    assert "No narration discrepancies detected." in export_pickups_markdown(analysis)
