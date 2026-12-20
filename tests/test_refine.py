"""Tests for optional forced-alignment refinement (MMS_FA and Apache-2.0 Qwen3)."""

from __future__ import annotations

import builtins
import struct
import wave
from dataclasses import dataclass

import numpy as np
import pytest

from conftest import build_epub, make_tracks, speak
from readalign import refine as refine_mod
from readalign.align import align
from readalign.audio import SAMPLE_RATE
from readalign.epub import load_epub
from readalign.errors import DependencyError, InputError


@dataclass
class _FakeQwenWord:
    text: str
    start_time: float
    end_time: float


def _write_silent_wav(path: str, duration_sec: float) -> str:
    frames = round(duration_sec * SAMPLE_RATE)
    with wave.open(path, "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(SAMPLE_RATE)
        handle.writeframes(struct.pack("<h", 0) * frames)
    return path


def test_resolve_qwen3_language_maps_iso_and_region_codes():
    assert refine_mod.resolve_qwen3_language(None) == "English"
    assert refine_mod.resolve_qwen3_language("en") == "English"
    assert refine_mod.resolve_qwen3_language("en-GB") == "English"
    assert refine_mod.resolve_qwen3_language("fr") == "French"
    assert refine_mod.resolve_qwen3_language("zh-CN") == "Chinese"
    assert refine_mod.resolve_qwen3_language("Japanese") == "Japanese"


def test_missing_qwen3_dependency_raises_graceful_error(monkeypatch):
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "qwen_asr" or name.startswith("qwen_asr."):
            raise ImportError("No module named 'qwen_asr'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    with pytest.raises(DependencyError, match=r"readalign\[qwen3\]"):
        refine_mod._load_qwen3_aligner("cpu")


def test_missing_mms_dependency_raises_graceful_error(monkeypatch):
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "torchaudio" or name.startswith("torchaudio."):
            raise ImportError("No module named 'torchaudio'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    with pytest.raises(DependencyError, match=r"readalign\[refine\]"):
        refine_mod._load_bundle("cpu")


def test_unknown_aligner_raises_input_error(tmp_path):
    package = load_epub(build_epub(str(tmp_path / "book.epub")))
    sentences = [s for doc in package.docs for s in doc.sentences]
    tracks = make_tracks([30.0])
    result = align(sentences, speak(sentences), tracks, log=lambda *_: None)
    with pytest.raises(InputError, match="unknown forced aligner"):
        refine_mod.refine(result, tracks, aligner="bogus", log=lambda *_: None)


def test_align_words_qwen3_normalizes_objects_dicts_and_bounds():
    class FakeModel:
        def align(self, *, audio, text, language):
            assert isinstance(audio, tuple) and audio[1] == SAMPLE_RATE
            assert language == "English"
            return [[
                _FakeQwenWord("The", -0.1, 0.25),
                {"text": "ship", "start": 0.26, "end": 0.60},
                {"text": "bad", "start_time": float("nan"), "end_time": 0.9},
                _FakeQwenWord("left", 0.62, 5.0),
                _FakeQwenWord("   ", 0.7, 0.8),
            ]]

    samples = np.zeros(SAMPLE_RATE * 2, dtype=np.float32)
    items = refine_mod.align_words_qwen3(FakeModel(), samples, SAMPLE_RATE, "The ship left")
    assert items == [
        ("The", 0.0, 0.25),
        ("ship", 0.26, 0.60),
        ("left", 0.62, 2.0),
    ]


def test_refine_with_mocked_qwen3_updates_sentence_and_word_timings(tmp_path, monkeypatch):
    package = load_epub(build_epub(str(tmp_path / "book.epub")))
    sentences = [s for doc in package.docs for s in doc.sentences]
    words = speak(sentences, start=1.0)
    duration = words[-1].end + 2.0
    tracks = make_tracks([duration])
    tracks[0].wav_path = _write_silent_wav(str(tmp_path / "part001.wav"), duration)
    result = align(sentences, words, tracks, log=lambda *_: None)

    original_starts = [entry.start for entry in result.timed]

    class FakeQwenModel:
        def __init__(self) -> None:
            self.calls = 0

        def align(self, *, audio, text, language):
            self.calls += 1
            assert language == "English"
            # Shift every sentence's word timings slightly (+0.08s) within MAX_SHIFT.
            chunk_words = text.split()
            waveform, sr = audio
            chunk_dur = waveform.size / float(sr)
            out = []
            # Map each word back to its current position inside the chunk with a +0.08s tweak.
            step = max(0.05, (chunk_dur - 1.0) / max(1, len(chunk_words)))
            for idx, token in enumerate(chunk_words):
                s = min(chunk_dur - 0.02, 0.5 + idx * step + 0.08)
                e = min(chunk_dur, s + step * 0.8)
                out.append(_FakeQwenWord(token, s, e))
            return [out]

    fake_model = FakeQwenModel()
    monkeypatch.setattr(
        refine_mod,
        "_load_qwen3_aligner",
        lambda device, model_id=refine_mod.QWEN3_MODEL_ID: (fake_model, "cpu"),
    )

    info = refine_mod.refine(
        result,
        tracks,
        device="cpu",
        aligner="qwen3",
        language="en",
        log=lambda *_: None,
    )

    assert fake_model.calls >= 1
    assert info["aligner"] == "qwen3"
    assert info["model"] == refine_mod.QWEN3_MODEL_ID
    assert info["device"] == "cpu"
    assert info["failed_chunks"] == 0
    assert info["adjusted"] > 0
    assert "Apache-2.0" in info["licence"]
    assert "CC BY-NC" not in info["licence"]
    assert any(
        entry.start != before
        for entry, before in zip(result.timed, original_starts, strict=True)
    )
    for entry in result.timed:
        assert entry.word_timings
        assert len(entry.word_timings) == len(entry.sentence.words)
        assert entry.word_timings[0].start >= entry.start - 1e-6
        assert entry.word_timings[-1].end <= entry.end + 1e-6


def test_refine_qwen3_rejects_excessive_shift_and_survives_chunk_errors(tmp_path, monkeypatch):
    epub = build_epub(
        str(tmp_path / "single.epub"),
        chapters=[("One", "<p>The ship left the harbour at dawn.</p>")],
    )
    package = load_epub(epub)
    sentences = [s for doc in package.docs for s in doc.sentences]
    words = speak(sentences, start=5.0)
    duration = words[-1].end + 5.0
    tracks = make_tracks([duration])
    tracks[0].wav_path = _write_silent_wav(str(tmp_path / "part001.wav"), duration)
    result = align(sentences, words, tracks, log=lambda *_: None)
    original_starts = [entry.start for entry in result.timed]

    class ExplodingOrWildModel:
        def __init__(self, fail: bool) -> None:
            self.fail = fail

        def align(self, *, audio, text, language):
            if self.fail:
                raise RuntimeError("synthetic model error")
            # Segment starts at t=4.5s and spans ~3.5s, so placing words near the end shifts
            # entry.start by > MAX_SHIFT (2.0s) and must be rejected.
            tokens = text.split()
            waveform, sr = audio
            dur = waveform.size / float(sr)
            base = max(0.0, dur - 0.3)
            return [[
                _FakeQwenWord(tok, base + i * 0.01, base + i * 0.01 + 0.005)
                for i, tok in enumerate(tokens)
            ]]

    monkeypatch.setattr(
        refine_mod,
        "_load_qwen3_aligner",
        lambda device, model_id=refine_mod.QWEN3_MODEL_ID: (
            ExplodingOrWildModel(fail=False),
            "cpu",
        ),
    )
    info = refine_mod.refine(result, tracks, aligner="qwen3", log=lambda *_: None)
    assert info["adjusted"] == 0
    assert [entry.start for entry in result.timed] == original_starts

    monkeypatch.setattr(
        refine_mod,
        "_load_qwen3_aligner",
        lambda device, model_id=refine_mod.QWEN3_MODEL_ID: (
            ExplodingOrWildModel(fail=True),
            "cpu",
        ),
    )
    err_info = refine_mod.refine(result, tracks, aligner="qwen3", log=lambda *_: None)
    assert err_info["failed_chunks"] >= 1
    assert err_info["adjusted"] == 0
