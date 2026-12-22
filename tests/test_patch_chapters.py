"""Tests for incremental patching (readalign.patch) without running ASR."""

from __future__ import annotations

import json
import os
import shutil
import sys

import pytest

from conftest import build_epub, make_tracks
from readalign.cli import check_epub
from readalign.epub import load_epub
from readalign.errors import InputError
from readalign.patch import _match_rows, load_align_json, patch_epub

EXAMPLES_DIR = os.path.join(
    os.path.dirname(os.path.dirname(__file__)), "examples", "aesop"
)
AESOP_EPUB = os.path.join(EXAMPLES_DIR, "aesop-two-fables.epub")
AESOP_MP3 = os.path.join(EXAMPLES_DIR, "aesop-section-37.mp3")


def _write_json(path, payload) -> str:
    path.write_text(json.dumps(payload), encoding="utf-8")
    return str(path)


def test_load_align_json_valid_with_words(tmp_path):
    align_path = _write_json(
        tmp_path / "align.json",
        {
            "version": 1,
            "title": "Demo",
            "audio": [
                {
                    "index": 1,
                    "href": "audio/part001.mp3",
                    "source": "part001.mp3",
                    "offset": 0.0,
                    "duration": 10.0,
                }
            ],
            "alignment": [
                {
                    "id": "ra-1-1",
                    "document": "chapter1.xhtml",
                    "audio": "audio/part001.mp3",
                    "start": 0.0,
                    "end": 2.5,
                    "clip_begin": 0.0,
                    "clip_end": 2.5,
                    "confidence": 0.95,
                    "interpolated": False,
                    "drift": 0.1,
                    "text": "Hello world.",
                    "words": [
                        {
                            "id": "w1",
                            "text": "Hello",
                            "start": 0.0,
                            "end": 1.0,
                            "clip_begin": 0.0,
                            "clip_end": 1.0,
                            "interpolated": False,
                        },
                        {
                            "id": "w2",
                            "text": "world.",
                            "start": 1.0,
                            "end": 2.5,
                            "interpolated": True,
                        },
                    ],
                }
            ],
        },
    )
    loaded = load_align_json(align_path)
    assert loaded["sentences"] == 1
    assert len(loaded["alignment"][0]["words"]) == 2
    assert loaded["alignment"][0]["words"][1]["interpolated"] is True


@pytest.mark.parametrize(
    "bad_payload",
    [
        [],
        {},
        {"alignment": "not-a-list"},
        {"alignment": [{"document": "c.xhtml", "start": 0.0, "end": 1.0}]},
        {"alignment": [{"id": "ra-1-1", "start": 0.0, "end": 1.0}]},
        {"alignment": [{"id": "ra-1-1", "document": "c.xhtml", "start": 2.0, "end": 2.0}]},
        {"alignment": [{"id": "ra-1-1", "document": "c.xhtml", "start": 3.0, "end": 1.0}]},
        {"alignment": [{"id": "ra-1-1", "document": "c.xhtml", "start": -0.5, "end": 1.0}]},
        {"alignment": [{"id": "ra-1-1", "document": "c.xhtml", "start": 0.0, "end": True}]},
        {
            "alignment": [
                {
                    "id": "ra-1-1",
                    "document": "c.xhtml",
                    "start": 0.0,
                    "end": 2.0,
                    "clip_begin": 1.5,
                    "clip_end": 1.0,
                }
            ]
        },
        {
            "alignment": [
                {
                    "id": "ra-1-1",
                    "document": "c.xhtml",
                    "start": 0.0,
                    "end": 2.0,
                    "confidence": 1.5,
                }
            ]
        },
        {
            "alignment": [
                {
                    "id": "ra-1-1",
                    "document": "c.xhtml",
                    "start": 0.0,
                    "end": 2.0,
                    "words": [{"text": "hi", "start": 1.0, "end": 0.5}],
                }
            ]
        },
    ],
)
def test_load_align_json_rejects_invalid_payloads(tmp_path, bad_payload):
    align_path = _write_json(tmp_path / "bad.json", bad_payload)
    with pytest.raises(InputError):
        load_align_json(align_path)


def test_load_align_json_rejects_non_finite_timestamps(tmp_path):
    bad = tmp_path / "nan.json"
    bad.write_text(
        '{"alignment": [{"id": "ra-1-1", "document": "c.xhtml", "start": 0, "end": NaN}]}',
        encoding="utf-8",
    )
    with pytest.raises(InputError, match="finite"):
        load_align_json(str(bad))


@pytest.mark.skipif(
    not (os.path.exists(AESOP_EPUB) and os.path.exists(AESOP_MP3) and shutil.which("ffmpeg")),
    reason="requires bundled aesop sample and ffmpeg",
)
def test_patch_epub_roundtrip_without_asr(tmp_path):
    package = load_epub(AESOP_EPUB)
    doc = package.docs[0]
    first_sentences = doc.sentences[:4]
    alignment_rows = []
    for idx, sent in enumerate(first_sentences):
        start = idx * 2.0
        end = start + 1.8
        row = {
            "id": sent.fragment_id if idx == 0 else f"renamed-{idx}",
            "document": doc.href,
            "audio": "audio/part001.mp3",
            "start": start,
            "end": end,
            "clip_begin": start,
            "clip_end": end,
            "confidence": 0.9,
            "interpolated": False,
            "drift": 0.0,
            "text": sent.text if idx in (0, 1) else "",
        }
        if idx == 0 and sent.words:
            step = (end - start) / len(sent.words)
            row["words"] = [
                {
                    "id": f"w-{w_idx}",
                    "text": word,
                    "start": round(start + w_idx * step, 3),
                    "end": round(start + (w_idx + 1) * step, 3),
                    "interpolated": False,
                }
                for w_idx, word in enumerate(sent.words)
            ]
        alignment_rows.append(row)

    align_path = _write_json(
        tmp_path / "align.json",
        {
            "version": 1,
            "title": package.title(),
            "audio": [{"index": 1, "href": "audio/part001.mp3", "offset": 0.0, "duration": 20.0}],
            "alignment": alignment_rows,
        },
    )
    out_epub = str(tmp_path / "patched.epub")
    summary = patch_epub(
        AESOP_EPUB,
        AESOP_MP3,
        align_path,
        out_epub,
        split_chapters="never",
        granularity="word",
        narrator="Test Narrator",
        log=lambda *_: None,
    )
    assert summary["asr_skipped"] is True
    assert summary["matched_by_id"] == 1
    assert summary["matched_by_text"] == 1
    assert summary["matched_by_index"] == 2
    assert summary["word_timings_loaded"] == len(first_sentences[0].words)
    assert summary["overlays"] == 1
    assert "faster_whisper" not in sys.modules

    report = check_epub(out_epub, probe_audio=True)
    assert report["ok"], report["errors"]


def test_patch_epub_refuses_overwriting_input(tmp_path):
    epub_path = build_epub(str(tmp_path / "book.epub"))
    align_path = _write_json(
        tmp_path / "align.json",
        {"alignment": [{"id": "ra-1-1", "document": "chapter1.xhtml", "start": 0.0, "end": 1.0}]},
    )
    with pytest.raises(InputError, match="same file"):
        patch_epub(epub_path, "unused.mp3", align_path, epub_path)
    with pytest.raises(InputError, match="overwrite"):
        patch_epub(epub_path, "unused.mp3", align_path, align_path)


def test_patch_epub_rejects_work_dir_overwriting_input_or_output(tmp_path, monkeypatch):
    from readalign import patch as patch_mod

    epub_path = build_epub(str(tmp_path / "book.epub"))
    align_path = _write_json(
        tmp_path / "align.json",
        {"alignment": [{"id": "ra-1-1", "document": "chapter1.xhtml", "start": 0.0, "end": 1.0}]},
    )
    work_dir = tmp_path / "work"
    audio_dir = work_dir / "audio"
    audio_dir.mkdir(parents=True)
    source_mp3 = audio_dir / "part001.mp3"
    source_mp3.write_bytes(b"ID3")

    monkeypatch.setattr(patch_mod, "require_ffmpeg", lambda: None)
    monkeypatch.setattr(patch_mod, "discover_inputs", lambda path: [str(source_mp3)])

    def fail_plan(*args, **kwargs):
        raise AssertionError("plan_tracks/ffmpeg must not run when work_dir collides")

    monkeypatch.setattr(patch_mod, "plan_tracks", fail_plan)

    with pytest.raises(InputError, match="work directory would overwrite"):
        patch_epub(
            epub_path,
            str(source_mp3),
            align_path,
            str(tmp_path / "out.epub"),
            work_dir=str(work_dir),
        )

    other_mp3 = tmp_path / "safe.mp3"
    other_mp3.write_bytes(b"ID3")
    monkeypatch.setattr(patch_mod, "discover_inputs", lambda path: [str(other_mp3)])
    with pytest.raises(InputError, match="work directory would overwrite"):
        patch_epub(
            epub_path,
            str(other_mp3),
            align_path,
            str(source_mp3),
            work_dir=str(work_dir),
        )


def test_patch_rescales_word_timings_when_sentence_shifted(tmp_path):
    epub_path = build_epub(str(tmp_path / "book.epub"))
    package = load_epub(epub_path)
    doc = package.docs[0]
    sent = doc.sentences[0]
    tracks = make_tracks([10.0])

    # Original words span [1.0, 2.0] with unequal durations (0.2s, 0.5s, 0.3s...).
    base_words = []
    weights = [2.0, 5.0, 3.0]
    cursor = 1.0
    total_weight = sum(weights[i % len(weights)] for i in range(len(sent.words)))
    for idx, text in enumerate(sent.words):
        dur = 1.0 * (weights[idx % len(weights)] / total_weight)
        base_words.append(
            {"id": f"w-{idx}", "text": text, "start": cursor, "end": cursor + dur}
        )
        cursor += dur
    orig_durations = [w["end"] - w["start"] for w in base_words]

    # User shifts ra-1-1 by +0.5s without editing row["words"].
    align_path = _write_json(
        tmp_path / "align.json",
        {
            "audio": [{"index": 1, "href": "audio/part001.mp3", "offset": 0.0, "duration": 10.0}],
            "alignment": [
                {
                    "id": sent.fragment_id,
                    "document": doc.href,
                    "audio": "audio/part001.mp3",
                    "start": 1.5,
                    "end": 2.5,
                    "words": base_words,
                }
            ],
        },
    )
    payload = load_align_json(align_path)
    timed_slots, stats = _match_rows(package, payload, tracks, "word")
    entry = next(slot for slot in timed_slots if slot is not None)
    assert stats["word_timings_loaded"] == len(sent.words)
    assert entry.word_timings[0].start == pytest.approx(1.5, abs=1e-3)
    assert entry.word_timings[-1].end == pytest.approx(2.5, abs=1e-3)
    for word, orig_dur in zip(entry.word_timings, orig_durations, strict=True):
        span = word.end - word.start
        assert span > 0.001
        assert span == pytest.approx(orig_dur, abs=1e-3)


def test_patch_supports_clip_only_rows_and_prefer_clip_times(tmp_path):
    epub_path = build_epub(str(tmp_path / "book.epub"))
    package = load_epub(epub_path)
    doc = package.docs[0]
    sent1, sent2 = doc.sentences[0], doc.sentences[1]
    tracks = make_tracks([5.0, 5.0])

    # 1. Clip-only row (no start/end keys).
    clip_only_path = _write_json(
        tmp_path / "clip_only.json",
        {
            "audio": [
                {"index": 1, "href": "audio/part001.mp3", "offset": 0.0, "duration": 5.0},
                {"index": 2, "href": "audio/part002.mp3", "offset": 5.0, "duration": 5.0},
            ],
            "alignment": [
                {
                    "id": sent1.fragment_id,
                    "document": doc.href,
                    "audio": "audio/part002.mp3",
                    "clip_begin": 1.0,
                    "clip_end": 2.5,
                }
            ],
        },
    )
    loaded = load_align_json(clip_only_path)
    timed_slots, _ = _match_rows(package, loaded, tracks, "sentence")
    entry = next(slot for slot in timed_slots if slot is not None)
    assert entry.track_index == 2
    assert entry.start == pytest.approx(6.0, abs=1e-3)
    assert entry.end == pytest.approx(7.5, abs=1e-3)

    # 2. Both start/end and clip_begin/clip_end present and disagreeing.
    conflict_path = _write_json(
        tmp_path / "conflict.json",
        {
            "audio": [
                {"index": 1, "href": "audio/part001.mp3", "offset": 0.0, "duration": 5.0},
            ],
            "alignment": [
                {
                    "id": sent2.fragment_id,
                    "document": doc.href,
                    "audio": "audio/part001.mp3",
                    "start": 1.0,
                    "end": 2.0,
                    "clip_begin": 2.5,
                    "clip_end": 4.0,
                }
            ],
        },
    )
    conflict = load_align_json(conflict_path)
    warnings: list[str] = []
    default_slots, _ = _match_rows(
        package, conflict, tracks, "sentence", prefer_clip_times=False, log=warnings.append
    )
    default_entry = next(slot for slot in default_slots if slot is not None)
    assert default_entry.start == pytest.approx(1.0, abs=1e-3)
    assert any("disagree" in msg for msg in warnings)

    clip_slots, _ = _match_rows(
        package, conflict, tracks, "sentence", prefer_clip_times=True, log=lambda *_: None
    )
    clip_entry = next(slot for slot in clip_slots if slot is not None)
    assert clip_entry.start == pytest.approx(2.5, abs=1e-3)
    assert clip_entry.end == pytest.approx(4.0, abs=1e-3)


def test_patch_load_align_json_rejects_partial_time_pairs(tmp_path):
    for bad_row in (
        {"id": "ra-1-1", "document": "c.xhtml"},
        {"id": "ra-1-1", "document": "c.xhtml", "start": 0.0},
        {"id": "ra-1-1", "document": "c.xhtml", "clip_begin": 0.0},
        {"id": "ra-1-1", "document": "c.xhtml", "start": 0.0, "end": 1.0, "clip_begin": 0.5},
        {"id": "ra-1-1", "document": "c.xhtml", "clip_begin": 2.0, "clip_end": 1.0},
    ):
        align_path = _write_json(tmp_path / "partial.json", {"alignment": [bad_row]})
        with pytest.raises(InputError):
            load_align_json(align_path)


def test_patch_reassigns_track_when_start_crosses_boundary(tmp_path):
    epub_path = build_epub(str(tmp_path / "book.epub"))
    package = load_epub(epub_path)
    doc = package.docs[0]
    sent1, sent2 = doc.sentences[0], doc.sentences[1]
    tracks = make_tracks([5.0, 5.0])

    # sent2 still references track 1 (0..5s) even though start/end moved to 6.0..8.0 (track 2).
    align_path = _write_json(
        tmp_path / "cross.json",
        {
            "audio": [
                {"index": 1, "href": "audio/part001.mp3", "offset": 0.0, "duration": 5.0},
                {"index": 2, "href": "audio/part002.mp3", "offset": 5.0, "duration": 5.0},
            ],
            "alignment": [
                {
                    "id": sent1.fragment_id,
                    "document": doc.href,
                    "audio": "audio/part001.mp3",
                    "start": 1.0,
                    "end": 3.0,
                },
                {
                    "id": sent2.fragment_id,
                    "document": doc.href,
                    "audio": "audio/part001.mp3",
                    "start": 6.0,
                    "end": 8.0,
                },
            ],
        },
    )
    notes: list[str] = []
    timed_slots, _ = _match_rows(
        package, load_align_json(align_path), tracks, "sentence", log=notes.append
    )
    entries = [slot for slot in timed_slots if slot is not None]
    assert len(entries) == 2
    assert entries[0].track_index == 1
    assert entries[1].track_index == 2
    assert entries[1].start == pytest.approx(6.0, abs=1e-3)
    assert entries[1].end == pytest.approx(8.0, abs=1e-3)
    assert any("reassigning to track 2" in note for note in notes)


def test_patch_epub_forwards_skip_docs_language_and_transcodes_opus_for_apple_books(
    tmp_path, monkeypatch
):
    from readalign import patch as patch_mod
    from readalign.audio import PlannedTrack

    epub_path = build_epub(str(tmp_path / "book.epub"))
    align_path = _write_json(
        tmp_path / "align.json",
        {"alignment": [{"id": "ra-1-1", "document": "chapter2.xhtml", "start": 0.0, "end": 1.0}]},
    )
    captured_load: dict = {}
    orig_load = patch_mod.load_epub

    def spy_load(path, **kwargs):
        captured_load.update(kwargs)
        return orig_load(path, **kwargs)

    seen_calls: list[tuple[str, bool]] = []

    def fake_plan(
        sources,
        *,
        audio_format="auto",
        split_chapters="auto",
        max_track_minutes=45.0,
        allow_opus=True,
    ):
        seen_calls.append((audio_format, allow_opus))
        return [
            PlannedTrack(
                index=1,
                source=sources[0],
                probe={},
                suffix=".m4a",
                media_type="audio/mp4",
                transcode=True,
            )
        ]

    src_opus = tmp_path / "book.opus"
    src_opus.write_bytes(b"OggS")
    prepared_m4a = tmp_path / "part001.m4a"
    prepared_m4a.write_bytes(b"\x00\x00\x00\x18ftypM4A ")
    track = make_tracks([5.0], suffix=".m4a")[0]
    track.media_type = "audio/mp4"
    track.path = str(prepared_m4a)

    seen_prepare_allow_opus: list[bool] = []

    def fake_prepare(*args, **kwargs):
        seen_prepare_allow_opus.append(kwargs["allow_opus"])
        return [track]

    monkeypatch.setattr(patch_mod, "load_epub", spy_load)
    monkeypatch.setattr(patch_mod, "require_ffmpeg", lambda: None)
    monkeypatch.setattr(patch_mod, "discover_inputs", lambda path: [str(src_opus)])
    monkeypatch.setattr(patch_mod, "plan_tracks", fake_plan)
    monkeypatch.setattr(patch_mod, "prepare_tracks", fake_prepare)

    out_path = str(tmp_path / "patched.epub")
    summary = patch_epub(
        epub_path,
        str(src_opus),
        align_path,
        out_path,
        preset="apple-books",
        skip_docs=("chapter1.xhtml",),
        language="de",
        log=lambda *_: None,
    )
    assert captured_load["skip_docs"] == ("chapter1.xhtml",)
    assert captured_load["language"] == "de"
    assert seen_calls == [("auto", False)]
    assert seen_prepare_allow_opus == [False]
    assert summary["matched_sentences"] == 1
    assert summary["audio_hrefs"] == {1: "audio/part001.m4a"}
