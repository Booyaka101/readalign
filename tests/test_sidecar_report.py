"""Sidecars and the report: the parts a user reads to decide whether to trust the build."""

import json
from dataclasses import replace
from pathlib import Path

import pytest

from conftest import build_epub, make_tracks, speak
from readalign.align import align
from readalign.epub import load_epub
from readalign.report import build_report, document_stats, format_summary
from readalign.sidecar import build_align_json, build_vtt, vtt_timestamp, write_sidecars


@pytest.mark.parametrize("hrefs", [
    {0: "part1/chapter.xhtml", 1: "part2/chapter.xhtml"},
    {0: "part1/Chapter.xhtml", 1: "part2/chapter.xhtml"},
])
def test_same_basename_chapters_keep_both_vtt_files(tmp_path, hrefs):
    _, result, tracks = prepared(tmp_path)
    paths = write_sidecars(str(tmp_path / "sidecars"), result, tracks, hrefs, {})
    vtts = [Path(path) for path in paths if path.endswith(".vtt")]
    assert len(vtts) == 2
    assert len({path.name.casefold() for path in vtts}) == 2
    for doc_index, path in enumerate(vtts):
        content = path.read_text(encoding="utf-8")
        expected = [entry for entry in result.timed if entry.sentence.doc_index == doc_index]
        assert expected
        assert all(entry.sentence.fragment_id in content for entry in expected)


def test_collision_suffix_does_not_overwrite_an_existing_chapter_name(tmp_path):
    _, result, tracks = prepared(tmp_path)
    entry = result.timed[0]
    result.timed.append(replace(entry, sentence=replace(entry.sentence, doc_index=2)))
    hrefs = {0: "a/chapter.xhtml", 1: "b/chapter.xhtml", 2: "chapter.doc000.xhtml"}
    paths = write_sidecars(str(tmp_path / "sidecars"), result, tracks, hrefs, {})
    names = [Path(path).name.casefold() for path in paths if path.endswith(".vtt")]
    assert len(names) == len(set(names)) == 3
    assert "chapter.doc000.vtt" in names
    assert all(Path(path).is_file() for path in paths)


@pytest.mark.parametrize("href", [
    r"..\escaped.xhtml", r"C:\escaped.xhtml", "CON.xhtml", "NUL.part.xhtml",
    "chapter:one.xhtml", "chapter?.xhtml", "...xhtml", "COM1.xhtml", "LPT².xhtml",
    "CONIN$.xhtml", "control\x01.xhtml",
])
def test_sidecar_names_are_safe_local_leaves(tmp_path, href):
    _, result, tracks = prepared(tmp_path)
    directory = tmp_path / "sidecars"
    paths = write_sidecars(str(directory), result, tracks, {0: href, 1: "chapter2.xhtml"}, {})
    assert all(Path(path).resolve().parent == directory.resolve() for path in paths)
    assert all(Path(path).is_file() for path in paths)
    assert not (tmp_path / "escaped.vtt").exists()
    names = [Path(path).name for path in paths]
    assert all(not any(c in name for c in '<>:"|?*\\') for name in names)
    devices = {"CON", "NUL", "COM1", "LPT²", "CONIN$"}
    assert all(name.split(".", 1)[0].upper() not in devices for name in names)


def test_sanitized_chapter_names_remain_unique(tmp_path):
    _, result, tracks = prepared(tmp_path)
    paths = write_sidecars(str(tmp_path / "sidecars"), result, tracks,
                           {0: "chapter?.xhtml", 1: "chapter*.xhtml"}, {})
    assert len(paths) == len({Path(path).name.casefold() for path in paths}) == 3


def prepared(tmp_path):
    package = load_epub(build_epub(str(tmp_path / "in.epub")))
    sentences = [sentence for doc in package.docs for sentence in doc.sentences]
    words = speak(sentences)
    tracks = make_tracks([words[-1].end + 2.0])
    return package, align(sentences, words, tracks, log=lambda *_: None), tracks


def test_vtt_timestamp_pads_the_hour():
    assert vtt_timestamp(0) == "00:00:00.000"
    assert vtt_timestamp(3661.5) == "01:01:01.500"


def test_vtt_is_in_track_time_not_book_time(tmp_path):
    _, result, tracks = prepared(tmp_path)
    tracks[0].offset = 1000.0
    for entry in result.timed:
        entry.start += 1000.0
        entry.end += 1000.0
    text = build_vtt(result.timed, tracks[0], "audio/part001.mp3")
    assert text.startswith("WEBVTT")
    assert "NOTE audio audio/part001.mp3" in text
    assert text.splitlines()[5].startswith("00:00:0")
    assert text.count("-->") == len(result.timed)


def test_align_json_has_one_row_per_timed_sentence(tmp_path):
    package, result, tracks = prepared(tmp_path)
    payload = json.loads(
        build_align_json(
            result,
            {track.index: track for track in tracks},
            {index: doc.href for index, doc in enumerate(package.docs)},
            {1: "audio/part001.mp3"},
            title=package.title(),
        )
    )
    assert payload["title"] == "A Test Voyage"
    assert payload["sentences"] == len(result.timed)
    row = payload["alignment"][0]
    assert row["id"] == "ra-1-1"
    assert row["document"] == "chapter1.xhtml"
    assert row["audio"] == "audio/part001.mp3"
    assert row["clip_end"] > row["clip_begin"]


def test_write_sidecars_writes_one_vtt_per_document(tmp_path):
    package, result, tracks = prepared(tmp_path)
    written = write_sidecars(
        str(tmp_path / "side"), result, tracks,
        {index: doc.href for index, doc in enumerate(package.docs)},
        {1: "audio/part001.mp3"},
    )
    names = sorted(path.rsplit("\\", 1)[-1].rsplit("/", 1)[-1] for path in written)
    assert names == ["align.json", "chapter1.vtt", "chapter2.vtt"]


def test_write_sidecars_clears_the_previous_run(tmp_path):
    package, result, tracks = prepared(tmp_path)
    directory = tmp_path / "side"
    directory.mkdir()
    (directory / "chapter1.part007.vtt").write_text("WEBVTT", encoding="utf-8")
    (directory / "notes.txt").write_text("keep me", encoding="utf-8")
    write_sidecars(
        str(directory), result, tracks,
        {index: doc.href for index, doc in enumerate(package.docs)},
        {1: "audio/part001.mp3"},
    )
    names = sorted(path.name for path in directory.iterdir())
    assert names == ["align.json", "chapter1.vtt", "chapter2.vtt", "notes.txt"]


def reported(tmp_path, warnings=()):
    """Align the fixture book and report on it, the way a build does."""
    package, result, tracks = prepared(tmp_path)
    def report():
        return build_report(
            package, result, tracks, document_stats(package, result),
            output=str(tmp_path / "out.epub"),
            asr_info={"device": "cpu", "model": "tiny"},
            drift_threshold=2.5,
            warnings=list(warnings),
        )
    return package, result, report


def test_report_counts_and_drift_gate(tmp_path):
    package, result, report = reported(tmp_path)
    payload = report()
    assert payload["coverage"]["sentences"] == sum(len(doc.sentences) for doc in package.docs)
    assert payload["coverage"]["aligned"] == len(result.timed)
    assert payload["drift"]["within_threshold"]
    assert payload["documents_without_overlay"] == []
    assert len(payload["documents"]) == len(package.docs)
    assert payload["input"]["source_files"] == 1
    assert payload["input"]["prepared_tracks"] == 1


def test_report_counts_distinct_source_files_across_split_tracks(tmp_path):
    package, result, tracks = prepared(tmp_path)
    tracks[0].source = "book.m4a"
    second = replace(tracks[0], index=2, offset=tracks[0].duration, href="audio/part002.m4a")
    payload = build_report(
        package, result, [tracks[0], second], document_stats(package, result),
        output=str(tmp_path / "out.epub"),
        asr_info={"device": "cpu", "model": "tiny"},
        drift_threshold=2.5,
        warnings=[],
        split_chapters="auto",
    )
    assert payload["input"]["source_files"] == 1
    assert payload["input"]["prepared_tracks"] == 2
    assert payload["input"]["split_chapters"] == "auto"
    assert payload["input"]["audio_files"] == ["book.m4a"]


def test_report_flags_drift_over_the_threshold(tmp_path):
    _, result, report = reported(tmp_path, warnings=["something to say"])
    result.timed[2].drift = 9.0
    payload = report()
    assert not payload["drift"]["within_threshold"]
    assert payload["drift"]["max"] == 9.0
    assert "something to say" in format_summary(payload)


def test_report_names_documents_with_no_overlay(tmp_path):
    _, result, report = reported(tmp_path)
    result.timed = [entry for entry in result.timed if entry.sentence.doc_index == 0]
    payload = report()
    assert payload["documents_without_overlay"] == ["chapter2.xhtml"]
    assert "no overlay" in format_summary(payload)


def test_align_json_include_words_defaults_off_and_emits_word_rows(tmp_path):
    package, result, tracks = prepared(tmp_path)
    track_map = {track.index: track for track in tracks}
    doc_hrefs = {index: doc.href for index, doc in enumerate(package.docs)}
    audio_hrefs = {1: "audio/part001.mp3"}

    default_payload = json.loads(
        build_align_json(result, track_map, doc_hrefs, audio_hrefs, title=package.title())
    )
    assert "words" not in default_payload["alignment"][0]

    word_payload = json.loads(
        build_align_json(
            result,
            track_map,
            doc_hrefs,
            audio_hrefs,
            title=package.title(),
            include_words=True,
        )
    )
    row = word_payload["alignment"][0]
    assert "words" in row
    assert len(row["words"]) == len(result.timed[0].word_timings)
    assert row["words"]
    word = row["words"][0]
    assert set(word) == {"id", "text", "start", "end", "clip_begin", "clip_end", "interpolated"}
    assert word["id"].startswith(row["id"])
    assert 0.0 <= word["clip_begin"] <= word["clip_end"]


def test_vtt_karaoke_word_timestamps_are_monotonic_and_escaped(tmp_path):
    import re

    from readalign.align import TimedWord

    _, result, tracks = prepared(tmp_path)
    tracks[0].offset = 100.0
    entry = result.timed[0]
    entry.start += 100.0
    entry.end += 100.0
    entry.word_timings = [
        TimedWord(0, "A&B", entry.start, entry.start + 0.2, 1, False, "ra-1-1-w1"),
        TimedWord(1, "<ship>", entry.start + 0.2, entry.end, 1, False, "ra-1-1-w2"),
    ]
    vtt = build_vtt([entry], tracks[0], "audio/part001.mp3", word_level=True)
    assert vtt.startswith("WEBVTT")
    lines = vtt.splitlines()
    cue_line = lines[6]
    tags = re.findall(r"<(\d{2}:\d{2}:\d{2}\.\d{3})>", cue_line)
    assert len(tags) == 2
    assert tags == sorted(tags)
    assert "A&amp;B" in cue_line
    assert "&lt;ship&gt;" in cue_line
    assert "<ship>" not in cue_line


def test_write_sidecars_word_granularity_and_invalid_choice(tmp_path):
    from readalign.errors import InputError

    package, result, tracks = prepared(tmp_path)
    doc_hrefs = {index: doc.href for index, doc in enumerate(package.docs)}
    written = write_sidecars(
        str(tmp_path / "word-side"),
        result,
        tracks,
        doc_hrefs,
        {1: "audio/part001.mp3"},
        granularity="word",
    )
    align_path = next(Path(p) for p in written if p.endswith("align.json"))
    payload = json.loads(align_path.read_text(encoding="utf-8"))
    assert "words" in payload["alignment"][0]
    vtt_path = next(Path(p) for p in written if p.endswith("chapter1.vtt"))
    assert "<00:00:" in vtt_path.read_text(encoding="utf-8")

    with pytest.raises(InputError, match="granularity"):
        write_sidecars(
            str(tmp_path / "bad-side"),
            result,
            tracks,
            doc_hrefs,
            {1: "audio/part001.mp3"},
            granularity="paragraph",
        )
