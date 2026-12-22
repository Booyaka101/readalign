"""Transcribe the narration to words with timestamps, in absolute book time.

The result is a flat, ordered list of words spanning every track, which is what the aligner
wants: it never has to know which file a word came from.
"""

from __future__ import annotations

import contextlib
import glob
import hashlib
import importlib.util
import json
import math
import os
import platform
import site
import sys
import time
from dataclasses import asdict, dataclass

from .audio import AudioTrack, read_wav_segment
from .errors import DependencyError
from .fs import atomic_output

_CUDA_READY = False
SUPPORTED_BACKENDS = ("auto", "faster-whisper", "mlx")


def enable_cuda_libraries() -> None:
    """Put the pip-installed NVIDIA runtime DLLs where CTranslate2 can find them.

    CTranslate2 loads cuBLAS with a plain ``LoadLibrary`` that consults ``PATH``, so on Windows
    ``os.add_dll_directory`` alone is not enough: without this, faster-whisper silently falls back
    to the CPU while ``get_cuda_device_count()`` still reports a device.
    """
    global _CUDA_READY
    if _CUDA_READY:
        return
    _CUDA_READY = True
    roots = [*site.getsitepackages(), site.getusersitepackages()]
    directories = []
    for root in roots:
        directories.extend(glob.glob(os.path.join(root, "nvidia", "*", "bin")))
        directories.extend(glob.glob(os.path.join(root, "nvidia", "*", "lib")))
    for directory in directories:
        if os.path.isdir(directory):
            if hasattr(os, "add_dll_directory"):
                with contextlib.suppress(OSError):
                    os.add_dll_directory(directory)
            if directory not in os.environ.get("PATH", "").split(os.pathsep):
                os.environ["PATH"] = directory + os.pathsep + os.environ.get("PATH", "")


@dataclass
class Word:
    """One recognised word, timed against the whole book rather than one file."""

    text: str
    start: float
    end: float
    probability: float


def _mlx_available() -> bool:
    return importlib.util.find_spec("mlx_whisper") is not None


def pick_backend(requested: str = "auto") -> str:
    """Resolve ``auto`` into ``mlx`` (on Apple Silicon when installed) or ``faster-whisper``."""
    if requested not in SUPPORTED_BACKENDS:
        choices = ", ".join(SUPPORTED_BACKENDS)
        raise ValueError(f"unsupported ASR backend '{requested}' (expected one of: {choices})")
    if requested == "auto":
        if sys.platform == "darwin" and platform.machine() == "arm64" and _mlx_available():
            return "mlx"
        return "faster-whisper"
    return requested


def _import_mlx_whisper():
    try:
        import mlx_whisper
    except ImportError as exc:
        raise DependencyError(
            "mlx-whisper is not installed. Install it with 'pip install mlx-whisper' "
            "on Apple Silicon, or use --asr-backend faster-whisper."
        ) from exc
    return mlx_whisper


def _maybe_batch_pipeline(model, batch_size: int, log):
    """Wrap ``model`` in ``BatchedInferencePipeline`` when requested and supported."""
    if batch_size <= 1:
        return model, 1, None
    try:
        from faster_whisper import BatchedInferencePipeline

        return BatchedInferencePipeline(model=model), batch_size, None
    except (ImportError, AttributeError, TypeError) as exc:
        reason = f"{type(exc).__name__}: {exc}"
        log(f"  warning: batched Whisper unavailable ({reason}); falling back to batch_size=1.")
        return model, 1, reason


def _sanitize_word(raw_text, raw_start, raw_end, raw_prob, offset: float) -> Word | None:
    text = str(raw_text).strip()
    if not text:
        return None
    # float() converts numpy scalars so they serialize cleanly into JSON reports and caches.
    word_start = offset + float(raw_start)
    word_end = offset + float(raw_end)
    probability = float(raw_prob)
    if not (math.isfinite(word_start) and math.isfinite(word_end) and math.isfinite(probability)):
        return None
    word_start = max(0.0, word_start)
    word_end = max(word_start, word_end)
    probability = min(1.0, max(0.0, probability))
    return Word(text, word_start, word_end, probability)


def pick_device(requested: str) -> tuple[str, str]:
    """Resolve ``auto`` into a concrete CTranslate2 device and compute type."""
    if requested in {"cuda", "cpu"}:
        device = requested
    else:
        enable_cuda_libraries()
        try:
            import ctranslate2

            device = "cuda" if ctranslate2.get_cuda_device_count() > 0 else "cpu"
        except Exception:
            device = "cpu"
    if device == "cuda":
        enable_cuda_libraries()
    return device, ("float16" if device == "cuda" else "int8")


def load_model(name: str, device: str, compute_type: str):
    try:
        from faster_whisper import WhisperModel
    except ImportError as exc:  # pragma: no cover - dependency is declared, but be explicit
        raise DependencyError(f"faster-whisper is not installed: {exc}") from exc
    try:
        return WhisperModel(name, device=device, compute_type=compute_type)
    except Exception as exc:
        message = str(exc)
        if any(token in message.lower() for token in ("connection", "resolve", "network", "proxy")):
            raise DependencyError(
                f"could not download the '{name}' model. readalign needs network access once to "
                f"fetch it, then works offline. Underlying error: {message}"
            ) from exc
        raise DependencyError(f"could not load the '{name}' model: {message}") from exc


CUDA_HINT = (
    "install the CUDA runtime wheels with "
    "'pip install nvidia-cublas-cu12 nvidia-cudnn-cu12', or use --device cpu"
)


def _is_cuda_failure(exc: Exception) -> bool:
    message = str(exc).lower()
    return any(token in message for token in ("cuda", "cublas", "cudnn", "gpu"))


@dataclass
class _Settings:
    """The recogniser knobs, carried together so the per-track call stays readable."""

    model_name: str
    language: str | None
    vad: bool
    beam_size: int
    window_seconds: float
    backend: str = "faster-whisper"
    batch_size: int = 1


def _run_windowed_track(
    track, count, settings, transcribe_window, *, before, total, started, log, label=""
) -> list[Word]:
    """Iterate windows of ``track``, calling ``transcribe_window(audio, start)`` per window."""
    from .audio import plan_windows

    words: list[Word] = []
    windows = plan_windows(track, settings.window_seconds)
    for window_index, (start, end) in enumerate(windows, start=1):
        audio = read_wav_segment(track.wav_path, start, end)
        suffix = f" window {window_index}/{len(windows)}" if len(windows) > 1 else ""
        log(f"  [{track.index}/{count}] {os.path.basename(track.source)}{suffix}: "
            f"transcribing {_hms(end - start)}{label}")
        window_words, detected = transcribe_window(audio, start)
        words.extend(window_words)
        if isinstance(detected, str) and detected:
            settings.language = settings.language or detected
        elapsed = time.monotonic() - started
        log(f"      {len(words)} words so far, {_hms(before + end)}/{_hms(total)} "
            f"audio in {_hms(elapsed)} ({(before + end) / max(elapsed, 0.001):.1f}x realtime)")
    return words


def _transcribe_track(model, track, count, settings, *, before, total, started, log) -> list[Word]:
    """Transcribe one track, in windows, returning words relative to the start of that track."""
    kwargs = {
        "language": settings.language,
        "word_timestamps": True,
        "vad_filter": settings.vad,
        "beam_size": settings.beam_size,
        "condition_on_previous_text": False,
    }
    if settings.batch_size > 1:
        kwargs["batch_size"] = settings.batch_size

    def _window(audio, start):
        kwargs["language"] = settings.language
        segments, detected = model.transcribe(audio, **kwargs)
        cleaned = [
            item
            for segment in segments
            for word in segment.words or []
            if (item := _sanitize_word(
                word.word, word.start, word.end, word.probability, start
            )) is not None
        ]
        return cleaned, detected.language

    return _run_windowed_track(
        track, count, settings, _window, before=before, total=total, started=started, log=log
    )


def _transcribe_track_mlx(
    mlx_module, track, count, settings, *, before, total, started, log
) -> list[Word]:
    """Transcribe one track with ``mlx_whisper``, returning track-relative words."""

    def _window(audio, start):
        result = mlx_module.transcribe(
            audio,
            path_or_hf_repo=settings.model_name,
            language=settings.language,
            word_timestamps=True,
            condition_on_previous_text=False,
        )
        segments = result.get("segments") if isinstance(result, dict) else []
        cleaned: list[Word] = []
        for segment in segments or []:
            for entry in segment.get("words") or []:
                if entry.get("start") is None or entry.get("end") is None:
                    continue
                prob = entry.get("probability")
                item = _sanitize_word(
                    entry.get("word", ""),
                    entry["start"],
                    entry["end"],
                    1.0 if prob is None else prob,
                    start,
                )
                if item is not None:
                    cleaned.append(item)
        detected = result.get("language") if isinstance(result, dict) else None
        return cleaned, detected

    return _run_windowed_track(
        track, count, settings, _window,
        before=before, total=total, started=started, log=log, label=" (mlx)",
    )


def _cache_key(
    track: AudioTrack, model: str, language: str | None, vad: bool, beam_size: int,
    window_seconds: float, *, backend: str = "faster-whisper", batch_size: int = 1,
) -> str:
    digest = hashlib.sha256()
    # Size and duration are not identities: edited tracks can retain both.
    with open(track.path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    settings: dict = {
        "version": 2, "model": model, "language": language, "vad": vad,
        "beam_size": beam_size, "window_seconds": window_seconds,
        "duration": track.duration,
        "chapters": [(chapter.start, chapter.end) for chapter in track.chapters],
    }
    if backend != "faster-whisper":
        settings["backend"] = backend
    if batch_size != 1:
        settings["batch_size"] = batch_size
    digest.update(json.dumps(settings, sort_keys=True).encode("utf-8"))
    return digest.hexdigest()


def _load_cached(cache_dir: str | None, key: str) -> tuple[list[Word], str | None] | None:
    """The words and the language of a cached track, or None if there is nothing usable."""
    if not cache_dir:
        return None
    path = os.path.join(cache_dir, f"{key}.json")
    try:
        with open(path, encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, ValueError, UnicodeError):
        return None
    try:
        # Caches written before the language was recorded are a bare list of words.
        if not isinstance(data, (dict, list)):
            return None
        rows = data if isinstance(data, list) else data["words"]
        language = None if isinstance(data, list) else data.get("language")
        if not isinstance(rows, list) or (language is not None and not isinstance(language, str)):
            return None
        words = [Word(**entry) for entry in rows]
        for word in words:
            if not isinstance(word.text, str) or not word.text.strip():
                return None
            values = (word.start, word.end, word.probability)
            if any(type(value) not in (int, float) or not math.isfinite(value) for value in values):
                return None
            if word.start < 0 or word.end < word.start or not 0 <= word.probability <= 1:
                return None
        return words, language
    except (KeyError, TypeError):
        return None


def _store_cached(
    cache_dir: str | None, key: str, words: list[Word], language: str | None, *, log=print
) -> None:
    if not cache_dir:
        return
    try:
        os.makedirs(cache_dir, exist_ok=True)
        path = os.path.join(cache_dir, f"{key}.json")
        with atomic_output(path) as temporary, open(temporary, "w", encoding="utf-8") as handle:
            json.dump({"language": language, "words": [asdict(w) for w in words]}, handle)
    except OSError as exc:
        log(f"  warning: could not write the transcript cache: {exc}")


def transcribe_tracks(
    tracks: list[AudioTrack],
    *,
    model_name: str,
    device: str = "auto",
    language: str | None = None,
    vad: bool = True,
    beam_size: int = 5,
    window_seconds: float = 3600.0,
    cache_dir: str | None = None,
    backend: str = "auto",
    batch_size: int = 1,
    log=print,
) -> tuple[list[Word], dict]:
    """Transcribe every track and return the words in absolute book time."""
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    resolved_backend = pick_backend(backend)
    if resolved_backend == "mlx":
        resolved_device, compute_type = "mlx", "mlx"
        can_fall_back = False
        effective_batch_size = 1
    else:
        resolved_device, compute_type = pick_device(device)
        can_fall_back = resolved_device == "cuda" and device != "cuda"
        effective_batch_size = batch_size
    batched_fallback: str | None = None
    if resolved_backend == "faster-whisper" and not vad and effective_batch_size > 1:
        batched_fallback = "batched Whisper requires VAD (--no-vad disables VAD)"
        log(f"  warning: {batched_fallback}; falling back to batch_size=1.")
        effective_batch_size = 1
    settings = _Settings(
        model_name, language, vad, beam_size, window_seconds,
        backend=resolved_backend, batch_size=effective_batch_size,
    )
    words: list[Word] = []
    model = None
    info: dict = {
        "device": resolved_device, "compute_type": compute_type, "model": model_name,
        "backend": resolved_backend, "batch_size": effective_batch_size,
        "cached_tracks": 0, "language": language,
    }
    if batched_fallback is not None:
        info["batched_fallback"] = batched_fallback
    started = time.monotonic()
    audio_total = sum(track.duration for track in tracks) or 1.0
    done = 0.0

    for track in tracks:
        key = (
            _cache_key(
                track, model_name, settings.language, vad, beam_size, window_seconds,
                backend=resolved_backend, batch_size=effective_batch_size,
            )
            if cache_dir
            else ""
        )
        cached = _load_cached(cache_dir, key)
        if cached is not None:
            cached_words, cached_language = cached
            log(f"  [{track.index}/{len(tracks)}] {os.path.basename(track.source)}: "
                f"{len(cached_words)} words from cache")
            settings.language = settings.language or cached_language
            words.extend(
                Word(w.text, w.start + track.offset, w.end + track.offset, w.probability)
                for w in cached_words
            )
            info["cached_tracks"] += 1
            done += track.duration
            continue

        if resolved_backend == "mlx":
            if model is None:
                log(f"  loading mlx-whisper model '{model_name}'")
                model = _import_mlx_whisper()
            track_words = _transcribe_track_mlx(
                model, track, len(tracks), settings,
                before=done, total=audio_total, started=started, log=log,
            )
        else:
            while True:
                try:
                    if model is None:
                        log(f"  loading whisper model '{model_name}' on "
                            f"{resolved_device} ({compute_type})")
                        base_model = load_model(model_name, resolved_device, compute_type)
                        model, actual_batch, fallback = _maybe_batch_pipeline(
                            base_model, effective_batch_size, log
                        )
                        settings.batch_size = actual_batch
                        info["batch_size"] = actual_batch
                        if fallback is not None:
                            info["batched_fallback"] = fallback
                    track_words = _transcribe_track(
                        model, track, len(tracks), settings,
                        before=done, total=audio_total, started=started, log=log,
                    )
                    break
                except (DependencyError, RuntimeError) as exc:
                    # CTranslate2 only touches the GPU on the first encode, so a broken CUDA
                    # install surfaces here and not when the model was constructed.
                    if not _is_cuda_failure(exc):
                        raise
                    if not can_fall_back:
                        raise DependencyError(
                            f"the GPU could not be used: {exc}. {CUDA_HINT}"
                        ) from exc
                    log(f"  warning: the GPU could not be used ({exc}), falling back to the CPU. "
                        f"To use the GPU, {CUDA_HINT}.")
                    can_fall_back = False
                    model = None
                    resolved_device, compute_type = "cpu", "int8"
                    info["device"], info["compute_type"] = resolved_device, compute_type
                    info["cuda_fallback"] = str(exc)
        _store_cached(cache_dir, key, track_words, settings.language, log=log)
        words.extend(
            Word(w.text, w.start + track.offset, w.end + track.offset, w.probability)
            for w in track_words
        )
        done += track.duration

    words.sort(key=lambda word: (word.start, word.end))
    info["language"] = settings.language
    info["words"] = len(words)
    info["seconds"] = round(time.monotonic() - started, 1)
    return words, info


def _hms(seconds: float) -> str:
    seconds = max(0.0, seconds)
    hours, rest = divmod(int(seconds), 3600)
    minutes, secs = divmod(rest, 60)
    return f"{hours}:{minutes:02d}:{secs:02d}" if hours else f"{minutes}:{secs:02d}"
