"""Tests for incremental patching (readalign.patch) without running ASR."""

from __future__ import annotations

import json
import os
import shutil
import sys

import pytest

from conftest import build_epub
from readalign.cli import check_epub
from readalign.epub import load_epub
from readalign.errors import InputError
from readalign.patch import load_align_json, patch_epub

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
