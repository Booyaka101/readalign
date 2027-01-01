"""The recogniser: device handling when CUDA is broken, and the transcript cache."""

import json

import pytest

from conftest import make_tracks
from readalign import asr
from readalign.audio import Chapter
from readalign.errors import DependencyError

CUBLAS = "Library cublas64_12.dll is not found or cannot be loaded"


def gpu_that_fails(monkeypatch, failures):
    """Pretend CUDA is available, then fail the first ``failures`` transcription attempts."""
    attempts = []

    def transcribe(model, track, count, settings, **_):
        attempts.append(track.index)
        if len(attempts) <= failures:
            raise RuntimeError(CUBLAS)
        return [asr.Word("hello", 0.0, 0.4, 0.9)]

    monkeypatch.setattr(asr, "pick_device", lambda requested: ("cuda", "float16"))
    monkeypatch.setattr(asr, "load_model", lambda *a: object())
    monkeypatch.setattr(asr, "_transcribe_track", transcribe)
    return attempts


def test_a_broken_cuda_install_falls_back_to_the_cpu(monkeypatch, capsys):
    attempts = gpu_that_fails(monkeypatch, failures=1)
    words, info = asr.transcribe_tracks(
        make_tracks([10.0]), model_name="tiny", device="auto", log=print
    )
    assert len(words) == 1
    assert info["device"] == "cpu"
    assert CUBLAS in info["cuda_fallback"]
    assert attempts == [1, 1]
    assert "falling back to the CPU" in capsys.readouterr().out


def test_device_cuda_says_what_to_install_instead_of_falling_back(monkeypatch):
    gpu_that_fails(monkeypatch, failures=1)
    with pytest.raises(DependencyError) as caught:
        asr.transcribe_tracks(
            make_tracks([10.0]), model_name="tiny", device="cuda", log=lambda *_: None
        )
    assert "nvidia-cublas-cu12" in str(caught.value)
    assert caught.value.exit_code == 1


def test_a_failure_that_is_not_cuda_is_not_retried(monkeypatch):
    def transcribe(*_a, **_k):
        raise RuntimeError("the wav file went missing")

    monkeypatch.setattr(asr, "pick_device", lambda requested: ("cuda", "float16"))
    monkeypatch.setattr(asr, "load_model", lambda *a: object())
    monkeypatch.setattr(asr, "_transcribe_track", transcribe)
    with pytest.raises(RuntimeError, match="wav file went missing"):
        asr.transcribe_tracks(
            make_tracks([10.0]), model_name="tiny", device="auto", log=lambda *_: None
        )


def recogniser(monkeypatch, detected="en"):
    """Stand in for the model: one word per track, latching a detected language as the real one."""

    def transcribe(model, track, count, settings, **_):
        settings.language = settings.language or detected
        return [asr.Word("hello", 0.0, 0.4, 0.9)]

    monkeypatch.setattr(asr, "pick_device", lambda requested: ("cpu", "int8"))
    monkeypatch.setattr(asr, "load_model", lambda *a: object())
    monkeypatch.setattr(asr, "_transcribe_track", transcribe)


def one_track(tmp_path):
    tracks = make_tracks([10.0])
    audio = tmp_path / "part001.mp3"
    audio.write_bytes(b"not really an mp3, but it has to have a size")
    tracks[0].path = str(audio)
    return tracks


def run(tracks, cache):
    return asr.transcribe_tracks(
        tracks, model_name="tiny", device="auto", cache_dir=str(cache), log=lambda *_: None
    )


def test_a_cached_run_reports_the_language_the_first_run_detected(monkeypatch, tmp_path):
    """The report's asr.language must not go null just because nothing needed transcribing."""
    recogniser(monkeypatch)
    tracks = one_track(tmp_path)
    cache = tmp_path / "cache"
    _, first = run(tracks, cache)
    assert (first["cached_tracks"], first["language"]) == (0, "en")
    words, second = run(tracks, cache)
    assert (second["cached_tracks"], second["language"]) == (1, "en")
    assert [word.text for word in words] == ["hello"]


def test_the_cache_key_covers_every_setting_that_changes_the_transcript(tmp_path):
    """A different beam size or window plan transcribes differently, so the key must differ."""
    track = one_track(tmp_path)[0]
    base = asr._cache_key(track, "tiny", None, True, 5, 3600.0)
    assert asr._cache_key(track, "tiny", None, True, 5, 3600.0) == base
    assert asr._cache_key(track, "tiny", None, True, 1, 3600.0) != base
    assert asr._cache_key(track, "tiny", None, True, 5, 1800.0) != base
    assert asr._cache_key(track, "tiny", "de", True, 5, 3600.0) != base
    assert asr._cache_key(track, "tiny", None, False, 5, 3600.0) != base


def test_cache_identity_uses_audio_bytes_and_chapter_plan(tmp_path):
    track = one_track(tmp_path)[0]
    original = asr._cache_key(track, "tiny", None, True, 5, 3600.0)
    audio = tmp_path / "part001.mp3"
    data = audio.read_bytes()
    audio.write_bytes(b"X" * len(data))
    assert asr._cache_key(track, "tiny", None, True, 5, 3600.0) != original
    audio.write_bytes(data)
    track.chapters = [Chapter(0.0, 5.0, "One"), Chapter(5.0, 10.0, "Two")]
    assert asr._cache_key(track, "tiny", None, True, 5, 3600.0) != original


@pytest.mark.parametrize("data", [
    None, 7, "words", {"words": None}, {"words": [], "language": 9},
    {"words": [{"text": 7, "start": 0, "end": 1, "probability": 1}]},
    {"words": [{"text": "x", "start": "0", "end": 1, "probability": 1}]},
    {"words": [{"text": "x", "start": 0, "end": float("nan"), "probability": 1}]},
    {"words": [{"text": "x", "start": 2, "end": 1, "probability": 1}]},
    {"words": [{"text": "x", "start": 0, "end": 1, "probability": 2}]},
])
def test_malformed_cache_is_a_miss_not_a_crash(tmp_path, data):
    (tmp_path / "key.json").write_text(json.dumps(data), encoding="utf-8")
    assert asr._load_cached(str(tmp_path), "key") is None


def test_non_utf8_cache_is_ignored(tmp_path):
    (tmp_path / "key.json").write_bytes(b"\xff")
    assert asr._load_cached(str(tmp_path), "key") is None


def test_cached_language_affects_following_track_cache_key(tmp_path, monkeypatch):
    recogniser(monkeypatch, detected="en")
    first = one_track(tmp_path)[0]
    second = make_tracks([10.0, 10.0])[1]
    second.path = first.path
    cache = tmp_path / "cache"
    _, initial = run([first, second], cache)
    assert initial["cached_tracks"] == 0
    _, again = run([first, second], cache)
    assert again["cached_tracks"] == 2
    recogniser(monkeypatch, detected="de")
    _, changed = asr.transcribe_tracks(
        [first, second], model_name="tiny", language="de",
        cache_dir=str(cache), log=lambda *_: None,
    )
    # Both recordings now have an explicitly selected language and cannot use the English cache.
    # The identical second track reuses the just-written German entry.
    assert changed["cached_tracks"] == 1


def test_a_cache_write_failure_is_reported_through_the_log(tmp_path, capsys):
    """--quiet swaps the log for a no-op, so cache warnings must not print behind its back."""
    cache = tmp_path / "cache"
    cache.write_bytes(b"")  # a file where the cache directory should be
    asr._store_cached(str(cache), "key", [asr.Word("x", 0.0, 0.1, 1.0)], None, log=print)
    assert "could not write the transcript cache" in capsys.readouterr().out
    # And it stays quiet, and harmless, when the log is the quiet no-op.
    asr._store_cached(str(cache), "key", [], None, log=lambda *_: None)


def _written_before_languages(data):
    """A cache from an older readalign: a bare list of words with no language beside them."""
    return data["words"]


def _unreadable(data):
    """An entry whose words no longer match the fields Word takes."""
    return {"words": [{"nope": 1}]}


@pytest.mark.parametrize(
    ("mangle", "cached_tracks"), [(_written_before_languages, 1), (_unreadable, 0)]
)
def test_a_cache_entry_that_is_old_or_broken(monkeypatch, tmp_path, mangle, cached_tracks):
    """An older entry still reads; an unreadable one is transcribed again rather than raising."""
    recogniser(monkeypatch)
    tracks = one_track(tmp_path)
    cache = tmp_path / "cache"
    run(tracks, cache)
    entry = next(iter(cache.glob("*.json")))
    entry.write_text(json.dumps(mangle(json.loads(entry.read_text()))), encoding="utf-8")
    words, info = run(tracks, cache)
    assert info["cached_tracks"] == cached_tracks
    assert [word.text for word in words] == ["hello"]
    assert info["language"] == (None if cached_tracks else "en")


def test_transcribe_track_sanitizes_word_bounds_for_cache(monkeypatch, tmp_path):
    """Negative starts, inverted ends or out-of-range probabilities never poison the cache."""
    from types import SimpleNamespace

    from readalign import audio

    class FakeModel:
        def transcribe(self, *_a, **_k):
            words = [
                SimpleNamespace(word=" hello ", start=-0.02, end=-0.01, probability=1.05),
                SimpleNamespace(word="world", start=0.5, end=0.4, probability=-0.1),
                SimpleNamespace(word="nanword", start=float("nan"), end=1.0, probability=0.9),
            ]
            return [SimpleNamespace(words=words)], SimpleNamespace(language="en")

    tracks = one_track(tmp_path)
    tracks[0].wav_path = str(tmp_path / "part001.wav")
    monkeypatch.setattr(audio, "plan_windows", lambda track, max_s: [(0.0, track.duration)])
    monkeypatch.setattr(asr, "read_wav_segment", lambda *_: b"")
    settings = asr._Settings("tiny", None, True, 5, 3600.0)
    words = asr._transcribe_track(
        FakeModel(), tracks[0], 1, settings, before=0.0, total=10.0, started=0.0,
        log=lambda *_: None,
    )
    assert [(w.text, w.start, w.end, w.probability) for w in words] == [
        ("hello", 0.0, 0.0, 1.0),
        ("world", 0.5, 0.5, 0.0),
    ]
    cache = tmp_path / "cache"
    asr._store_cached(str(cache), "k", words, "en", log=lambda *_: None)
    loaded = asr._load_cached(str(cache), "k")
    assert loaded == (words, "en")


def test_pick_backend_and_validation(monkeypatch):
    monkeypatch.setattr(asr.sys, "platform", "darwin")
    monkeypatch.setattr(asr.platform, "machine", lambda: "arm64")
    monkeypatch.setattr(asr, "_mlx_available", lambda: True)
    assert asr.pick_backend("auto") == "mlx"
    monkeypatch.setattr(asr, "_mlx_available", lambda: False)
    assert asr.pick_backend("auto") == "faster-whisper"
    monkeypatch.setattr(asr.sys, "platform", "linux")
    monkeypatch.setattr(asr, "_mlx_available", lambda: True)
    assert asr.pick_backend("auto") == "faster-whisper"
    assert asr.pick_backend("mlx") == "mlx"
    assert asr.pick_backend("faster-whisper") == "faster-whisper"
    with pytest.raises(ValueError, match="unsupported ASR backend"):
        asr.pick_backend("unknown")
    with pytest.raises(ValueError, match="batch_size must be >= 1"):
        asr.transcribe_tracks(make_tracks([10.0]), model_name="tiny", batch_size=0)


def test_mlx_backend_missing_dependency_raises_dependency_error(monkeypatch):
    import sys

    monkeypatch.setitem(sys.modules, "mlx_whisper", None)
    with pytest.raises(DependencyError, match="mlx-whisper") as caught:
        asr.transcribe_tracks(
            make_tracks([10.0]), model_name="tiny", backend="mlx", log=lambda *_: None
        )
    assert caught.value.exit_code == 1


def test_mlx_backend_transcribes_and_sanitizes(monkeypatch, tmp_path):
    import sys
    from types import SimpleNamespace

    from readalign import audio

    calls = []

    def fake_transcribe(arr, **kwargs):
        calls.append(kwargs)
        return {
            "language": "ja",
            "segments": [
                {
                    "words": [
                        {"word": " こんにちは ", "start": -0.05, "end": 0.4, "probability": None},
                        {"word": "世界", "start": 0.5, "end": 0.3, "probability": 1.4},
                        {"word": "missing", "start": None, "end": 1.0, "probability": 0.8},
                    ]
                }
            ],
        }

    monkeypatch.setitem(sys.modules, "mlx_whisper", SimpleNamespace(transcribe=fake_transcribe))
    tracks = one_track(tmp_path)
    tracks[0].wav_path = str(tmp_path / "part001.wav")
    monkeypatch.setattr(audio, "plan_windows", lambda track, max_s: [(0.0, track.duration)])
    monkeypatch.setattr(asr, "read_wav_segment", lambda *_: [0.0])

    words, info = asr.transcribe_tracks(
        tracks, model_name="mlx-community/whisper-tiny-mlx", backend="mlx", batch_size=4,
        log=lambda *_: None,
    )
    assert calls[0]["word_timestamps"] is True
    assert calls[0]["path_or_hf_repo"] == "mlx-community/whisper-tiny-mlx"
    assert [(w.text, w.start, w.end, w.probability) for w in words] == [
        ("こんにちは", 0.0, 0.4, 1.0),
        ("世界", 0.5, 0.5, 1.0),
    ]
    assert info["backend"] == "mlx"
    assert info["device"] == "mlx"
    assert info["batch_size"] == 1
    assert info["language"] == "ja"


def test_batched_whisper_pipeline_used_and_recorded(monkeypatch, tmp_path):
    import sys
    from types import SimpleNamespace

    from readalign import audio

    seen = {}

    class FakePipeline:
        def __init__(self, model):
            seen["model"] = model

        def transcribe(self, _audio, **kwargs):
            seen["kwargs"] = kwargs
            seg = SimpleNamespace(
                words=[SimpleNamespace(word="hi", start=0.1, end=0.3, probability=0.9)]
            )
            return [seg], SimpleNamespace(language="en")

    base_model = object()
    monkeypatch.setitem(
        sys.modules, "faster_whisper", SimpleNamespace(BatchedInferencePipeline=FakePipeline)
    )
    monkeypatch.setattr(asr, "pick_device", lambda requested: ("cpu", "int8"))
    monkeypatch.setattr(asr, "load_model", lambda *a: base_model)
    monkeypatch.setattr(audio, "plan_windows", lambda track, max_s: [(0.0, track.duration)])
    monkeypatch.setattr(asr, "read_wav_segment", lambda *_: b"")

    tracks = one_track(tmp_path)
    tracks[0].wav_path = str(tmp_path / "part001.wav")
    words, info = asr.transcribe_tracks(
        tracks, model_name="tiny", backend="faster-whisper", batch_size=8, log=lambda *_: None
    )
    assert seen["model"] is base_model
    assert seen["kwargs"]["batch_size"] == 8
    assert [w.text for w in words] == ["hi"]
    assert info["backend"] == "faster-whisper"
    assert info["batch_size"] == 8


def test_batched_whisper_falls_back_when_pipeline_unavailable(monkeypatch, tmp_path, capsys):
    import sys
    from types import SimpleNamespace

    from readalign import audio

    seen = {}

    class FakeModel:
        def transcribe(self, _audio, **kwargs):
            seen["kwargs"] = kwargs
            seg = SimpleNamespace(
                words=[SimpleNamespace(word="hi", start=0.1, end=0.3, probability=0.9)]
            )
            return [seg], SimpleNamespace(language="en")

    # Module without BatchedInferencePipeline simulates older faster-whisper.
    monkeypatch.setitem(sys.modules, "faster_whisper", SimpleNamespace())
    monkeypatch.setattr(asr, "pick_device", lambda requested: ("cpu", "int8"))
    monkeypatch.setattr(asr, "load_model", lambda *a: FakeModel())
    monkeypatch.setattr(audio, "plan_windows", lambda track, max_s: [(0.0, track.duration)])
    monkeypatch.setattr(asr, "read_wav_segment", lambda *_: b"")

    tracks = one_track(tmp_path)
    tracks[0].wav_path = str(tmp_path / "part001.wav")
    words, info = asr.transcribe_tracks(
        tracks, model_name="tiny", backend="faster-whisper", batch_size=4, log=print
    )
    assert "batch_size" not in seen["kwargs"]
    assert [w.text for w in words] == ["hi"]
    assert info["batch_size"] == 1
    assert "batched_fallback" in info
    assert "falling back to batch_size=1" in capsys.readouterr().out


def test_cache_key_accounts_for_backend_and_batch_size(tmp_path):
    track = one_track(tmp_path)[0]
    base = asr._cache_key(track, "tiny", None, True, 5, 3600.0)
    assert asr._cache_key(
        track, "tiny", None, True, 5, 3600.0, backend="faster-whisper", batch_size=1
    ) == base
    assert asr._cache_key(track, "tiny", None, True, 5, 3600.0, backend="mlx") != base
    assert asr._cache_key(track, "tiny", None, True, 5, 3600.0, batch_size=4) != base


def test_batched_whisper_with_no_vad_falls_back_gracefully(monkeypatch, tmp_path, capsys):
    import sys
    from types import SimpleNamespace

    from readalign import audio

    seen = {}

    class ExplodingPipeline:
        def __init__(self, model):
            raise AssertionError("BatchedInferencePipeline must not be used when vad=False")

    class FakeModel:
        def transcribe(self, _audio, **kwargs):
            seen["kwargs"] = kwargs
            seg = SimpleNamespace(
                words=[SimpleNamespace(word="hi", start=0.1, end=0.3, probability=0.9)]
            )
            return [seg], SimpleNamespace(language="en")

    monkeypatch.setitem(
        sys.modules, "faster_whisper", SimpleNamespace(BatchedInferencePipeline=ExplodingPipeline)
    )
    monkeypatch.setattr(asr, "pick_device", lambda requested: ("cpu", "int8"))
    monkeypatch.setattr(asr, "load_model", lambda *a: FakeModel())
    monkeypatch.setattr(audio, "plan_windows", lambda track, max_s: [(0.0, track.duration)])
    monkeypatch.setattr(asr, "read_wav_segment", lambda *_: b"")

    tracks = one_track(tmp_path)
    tracks[0].wav_path = str(tmp_path / "part001.wav")
    words, info = asr.transcribe_tracks(
        tracks,
        model_name="tiny",
        backend="faster-whisper",
        batch_size=4,
        vad=False,
        log=print,
    )
    assert [w.text for w in words] == ["hi"]
    assert seen["kwargs"]["vad_filter"] is False
    assert "batch_size" not in seen["kwargs"]
    assert info["batch_size"] == 1
    assert "batched_fallback" in info
    assert "falling back to batch_size=1" in capsys.readouterr().out


def test_mlx_missing_dependency_mentions_asr_backend(monkeypatch):
    import sys

    monkeypatch.setitem(sys.modules, "mlx_whisper", None)
    with pytest.raises(DependencyError, match="--asr-backend faster-whisper"):
        asr.transcribe_tracks(
            make_tracks([10.0]), model_name="tiny", backend="mlx", log=lambda *_: None
        )


def _write_synthetic_wav(path, duration_s: float, bursts: list[tuple[float, float, float]]):
    """Write a 16 kHz mono 16-bit PCM WAV with sine bursts ``(start, end, amplitude)``."""
    import wave

    import numpy as np

    sr = 16000
    n_samples = round(duration_s * sr)
    t = np.arange(n_samples, dtype=np.float32) / sr
    signal = np.zeros(n_samples, dtype=np.float32)
    for b_start, b_end, amp in bursts:
        i0 = max(0, min(n_samples, round(b_start * sr)))
        i1 = max(i0, min(n_samples, round(b_end * sr)))
        signal[i0:i1] += amp * np.sin(2.0 * np.pi * 440.0 * t[i0:i1])
    pcm = np.clip(signal * 32767.0, -32768, 32767).astype("<i2")
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sr)
        handle.writeframes(pcm.tobytes())


def test_snap_words_trims_leading_and_trailing_silence(tmp_path):
    wav_path = tmp_path / "lead_trail.wav"
    # 1.0s dead silence, speech burst at 2.00..2.40s, then dead silence until 4.0s.
    _write_synthetic_wav(wav_path, 4.0, [(2.0, 2.4, 0.25)])
    tracks = make_tracks([4.0])
    tracks[0].wav_path = str(wav_path)

    words = [asr.Word("Hello", 1.0, 3.2, 0.95)]
    snapped = asr.snap_words_to_speech(words, tracks)
    assert len(snapped) == 1
    assert abs(snapped[0].start - 2.0) <= 0.030
    assert abs(snapped[0].end - 2.4) <= 0.030
    assert snapped[0].start < snapped[0].end <= 4.0


def test_snap_words_splits_internal_pause_and_extends_prev_tail(tmp_path):
    wav_path = tmp_path / "internal_pause.wav"
    # Word 1 speaks 0.50..1.10s (cut early at 1.00s), 0.90s silence, Word 2 at 2.00..2.30s.
    _write_synthetic_wav(wav_path, 3.5, [(0.5, 1.1, 0.25), (2.0, 2.3, 0.25)])
    tracks = make_tracks([3.5])
    tracks[0].wav_path = str(wav_path)

    words = [
        asr.Word("Fish", 0.5, 1.0, 0.95),
        asr.Word("A", 1.0, 2.3, 0.90),
    ]
    snapped = asr.snap_words_to_speech(words, tracks)
    assert abs(snapped[0].start - 0.5) <= 0.030
    assert abs(snapped[0].end - 1.1) <= 0.035
    assert abs(snapped[1].start - 2.0) <= 0.030
    assert abs(snapped[1].end - 2.3) <= 0.030
    assert snapped[0].end <= snapped[1].start


def test_snap_words_shifts_wholly_silent_leading_word_to_burst_onset(tmp_path):
    wav_path = tmp_path / "silent_lead.wav"
    # Mirrors Aesop ra-1-1: "The" wholly in silence [0.50..1.10], burst starts at 1.25..1.80.
    _write_synthetic_wav(wav_path, 3.0, [(1.25, 1.80, 0.25)])
    tracks = make_tracks([3.0])
    tracks[0].wav_path = str(wav_path)

    words = [
        asr.Word("The", 0.50, 1.10, 0.85),
        asr.Word("Fisherman", 1.10, 1.80, 0.95),
    ]
    snapped = asr.snap_words_to_speech(words, tracks)
    assert abs(snapped[0].start - 1.25) <= 0.030
    assert snapped[0].start < snapped[0].end <= snapped[1].start < snapped[1].end <= 3.0


def test_snap_words_leaves_clean_speech_and_no_wav_tracks_untouched(tmp_path):
    wav_path = tmp_path / "clean.wav"
    _write_synthetic_wav(wav_path, 3.0, [(0.50, 0.90, 0.25), (0.95, 1.40, 0.25)])
    tracks = make_tracks([3.0])
    tracks[0].wav_path = str(wav_path)

    clean = [
        asr.Word("hello", 0.49, 0.91, 0.99),
        asr.Word("world", 0.94, 1.41, 0.99),
    ]
    snapped = asr.snap_words_to_speech(clean, tracks)
    assert [(w.start, w.end) for w in snapped] == [(0.49, 0.91), (0.94, 1.41)]

    # Tracks with no wav_path or missing file are completely untouched.
    no_wav_tracks = make_tracks([3.0])
    no_wav_tracks[0].wav_path = None
    assert asr.snap_words_to_speech(clean, no_wav_tracks) == clean

    missing_wav_tracks = make_tracks([3.0])
    missing_wav_tracks[0].wav_path = str(tmp_path / "does_not_exist.wav")
    assert asr.snap_words_to_speech(clean, missing_wav_tracks) == clean


def test_transcribe_tracks_snaps_cached_transcripts_without_mutating_cache(monkeypatch, tmp_path):
    wav_path = tmp_path / "cached_snap.wav"
    _write_synthetic_wav(wav_path, 4.0, [(2.0, 2.5, 0.25)])
    tracks = one_track(tmp_path)
    tracks[0].duration = 4.0
    tracks[0].wav_path = str(wav_path)

    def fake_transcribe(model, track, count, settings, **_):
        settings.language = settings.language or "en"
        return [asr.Word("Hello", 1.0, 2.5, 0.95)]

    monkeypatch.setattr(asr, "pick_device", lambda requested: ("cpu", "int8"))
    monkeypatch.setattr(asr, "load_model", lambda *a: object())
    monkeypatch.setattr(asr, "_transcribe_track", fake_transcribe)

    cache = tmp_path / "cache"
    first_words, first_info = run(tracks, cache)
    assert first_info["cached_tracks"] == 0
    assert abs(first_words[0].start - 2.0) <= 0.030

    # Cache stores raw Whisper word (start=1.0), and cached reload snaps it again cleanly.
    cache_file = next(cache.glob("*.json"))
    raw_cached = json.loads(cache_file.read_text(encoding="utf-8"))
    assert raw_cached["words"][0]["start"] == 1.0

    second_words, second_info = run(tracks, cache)
    assert second_info["cached_tracks"] == 1
    assert abs(second_words[0].start - 2.0) <= 0.030


def test_mlx_cache_key_ignores_vad_and_beam_size_and_logs_notice(monkeypatch, tmp_path):
    import sys
    from types import SimpleNamespace

    from readalign import audio

    track = one_track(tmp_path)[0]
    track.wav_path = str(tmp_path / "part001.wav")
    mlx_base = asr._cache_key(track, "mlx-tiny", None, True, 5, 3600.0, backend="mlx")
    assert asr._cache_key(track, "mlx-tiny", None, False, 5, 3600.0, backend="mlx") == mlx_base
    assert asr._cache_key(track, "mlx-tiny", None, True, 2, 3600.0, backend="mlx") == mlx_base
    assert asr._cache_key(track, "mlx-tiny", None, False, 1, 3600.0, backend="mlx") == mlx_base

    # faster-whisper still differentiates vad and beam_size.
    fw_base = asr._cache_key(track, "tiny", None, True, 5, 3600.0, backend="faster-whisper")
    assert (
        asr._cache_key(track, "tiny", None, False, 5, 3600.0, backend="faster-whisper") != fw_base
    )
    assert (
        asr._cache_key(track, "tiny", None, True, 2, 3600.0, backend="faster-whisper") != fw_base
    )

    def fake_transcribe(arr, **kwargs):
        return {
            "language": "en",
            "segments": [{"words": [{"word": "hi", "start": 0.0, "end": 0.2, "probability": 0.9}]}],
        }

    monkeypatch.setitem(sys.modules, "mlx_whisper", SimpleNamespace(transcribe=fake_transcribe))
    monkeypatch.setattr(audio, "plan_windows", lambda t, max_s: [(0.0, t.duration)])
    monkeypatch.setattr(asr, "read_wav_segment", lambda *_: [0.0])

    logs: list[str] = []
    cache = tmp_path / "mlx-cache"
    _, first = asr.transcribe_tracks(
        [track],
        model_name="mlx-tiny",
        backend="mlx",
        vad=True,
        beam_size=5,
        cache_dir=str(cache),
        log=logs.append,
    )
    assert first["cached_tracks"] == 0
    assert not any("mlx backend ignores" in line for line in logs)

    logs.clear()
    _, second = asr.transcribe_tracks(
        [track],
        model_name="mlx-tiny",
        backend="mlx",
        vad=False,
        beam_size=2,
        cache_dir=str(cache),
        log=logs.append,
    )
    assert second["cached_tracks"] == 1
    notices = [line for line in logs if "mlx backend ignores" in line]
    assert len(notices) == 1
    assert "--no-vad" in notices[0]
    assert "--beam-size=2" in notices[0]


def test_run_windowed_track_does_not_mutate_settings_language(monkeypatch, tmp_path):
    from readalign import audio

    tracks = one_track(tmp_path)
    tracks[0].wav_path = str(tmp_path / "part001.wav")
    monkeypatch.setattr(audio, "plan_windows", lambda t, max_s: [(0.0, 5.0), (5.0, 10.0)])
    monkeypatch.setattr(asr, "read_wav_segment", lambda *_: b"")

    seen_langs: list[str | None] = []
    callback_langs: list[str] = []
    settings = asr._Settings("tiny", None, True, 5, 5.0, backend="mlx")

    def fake_window(_audio, start, language):
        seen_langs.append(language)
        return [asr.Word("hi", start, start + 0.3, 0.9)], "es"

    asr._run_windowed_track(
        tracks[0],
        1,
        settings,
        fake_window,
        before=0.0,
        total=10.0,
        started=0.0,
        log=lambda *_: None,
        on_language=callback_langs.append,
    )
    assert settings.language is None
    assert seen_langs == [None, "es"]
    assert callback_langs == ["es"]
