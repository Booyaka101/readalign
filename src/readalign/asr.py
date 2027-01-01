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
import wave
from dataclasses import asdict, dataclass

import numpy as np

from .audio import AudioTrack, compute_rms_envelope, read_wav_segment
from .errors import DependencyError
from .fs import atomic_output

_CUDA_READY = False
SUPPORTED_BACKENDS = ("auto", "faster-whisper", "mlx")

_SNAP_FRAME_MS = 10
_SNAP_PAD_ONSET = 0.025
_SNAP_PAD_OFFSET = 0.025
_SNAP_MIN_TRIM_SILENCE = 0.030
_SNAP_MIN_INTERNAL_SILENCE = 0.120
_SNAP_MAX_SILENT_LOOKAHEAD = 1.20
_SNAP_MAX_TAIL_BRIDGE = 0.040
_SNAP_MAX_TAIL_EXTEND = 0.250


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
    track,
    count,
    settings,
    transcribe_window,
    *,
    before,
    total,
    started,
    log,
    label="",
    on_language=None,
) -> list[Word]:
    """Iterate windows of ``track``, calling ``transcribe_window(audio, start, language)``."""
    from .audio import plan_windows

    words: list[Word] = []
    effective_language = settings.language
    windows = plan_windows(track, settings.window_seconds)
    for window_index, (start, end) in enumerate(windows, start=1):
        audio = read_wav_segment(track.wav_path, start, end)
        suffix = f" window {window_index}/{len(windows)}" if len(windows) > 1 else ""
        log(f"  [{track.index}/{count}] {os.path.basename(track.source)}{suffix}: "
            f"transcribing {_hms(end - start)}{label}")
        window_words, detected = transcribe_window(audio, start, effective_language)
        words.extend(window_words)
        if isinstance(detected, str) and detected and not effective_language:
            effective_language = detected
            if on_language is not None:
                on_language(detected)
        elapsed = time.monotonic() - started
        log(f"      {len(words)} words so far, {_hms(before + end)}/{_hms(total)} "
            f"audio in {_hms(elapsed)} ({(before + end) / max(elapsed, 0.001):.1f}x realtime)")
    return words


def _transcribe_track(
    model, track, count, settings, *, before, total, started, log, on_language=None
) -> list[Word]:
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

    def _window(audio, start, language):
        kwargs["language"] = language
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
        track,
        count,
        settings,
        _window,
        before=before,
        total=total,
        started=started,
        log=log,
        on_language=on_language,
    )


def _transcribe_track_mlx(
    mlx_module, track, count, settings, *, before, total, started, log, on_language=None
) -> list[Word]:
    """Transcribe one track with ``mlx_whisper``, returning track-relative words."""

    def _window(audio, start, language):
        result = mlx_module.transcribe(
            audio,
            path_or_hf_repo=settings.model_name,
            language=language,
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
        track,
        count,
        settings,
        _window,
        before=before,
        total=total,
        started=started,
        log=log,
        label=" (mlx)",
        on_language=on_language,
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
    norm_vad = None if backend == "mlx" else vad
    norm_beam_size = None if backend == "mlx" else beam_size
    settings: dict = {
        "version": 2, "model": model, "language": language, "vad": norm_vad,
        "beam_size": norm_beam_size, "window_seconds": window_seconds,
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


def _snap_track_words_to_rms(
    track_words: list[Word],
    rms: np.ndarray,
    frame_dt: float,
    duration: float,
) -> list[Word]:
    """Snap track-local word boundaries to real acoustic speech onsets and offsets."""
    n_frames = rms.size
    if not track_words or n_frames == 0 or frame_dt <= 0 or duration <= 0:
        return list(track_words)

    p15 = float(np.percentile(rms, 15))
    p90 = float(np.percentile(rms, 90))
    if not (math.isfinite(p15) and math.isfinite(p90)) or p90 < 1e-4:
        return list(track_words)

    base_floor = min(0.012, p90 * 0.2)
    cap = min(0.06, max(0.015, p90 * 0.35))
    thresh = min(cap, max(p15 * 3.5, base_floor))
    active = rms >= thresh

    min_gap_frames = max(1, round(_SNAP_MIN_INTERNAL_SILENCE / frame_dt))
    max_tail_bridge = max(1, round(_SNAP_MAX_TAIL_BRIDGE / frame_dt))

    starts = [
        max(0.0, min(duration, float(w.start))) if math.isfinite(w.start) else 0.0
        for w in track_words
    ]
    ends = [
        max(starts[i], min(duration, float(w.end))) if math.isfinite(w.end) else starts[i]
        for i, w in enumerate(track_words)
    ]
    silent_flags = [False] * len(track_words)

    # Pass 1: split internal pause gaps and trim leading/trailing dead silence.
    for i in range(len(track_words)):
        s, e = starts[i], ends[i]
        f0 = max(0, min(n_frames - 1, math.floor(s / frame_dt)))
        f1 = max(f0 + 1, min(n_frames, math.ceil(e / frame_dt)))
        idx = np.flatnonzero(active[f0:f1])
        if idx.size == 0:
            silent_flags[i] = True
            continue

        chosen_onset_frame = f0 + int(idx[0])
        has_internal_gap = False
        if idx.size >= 2:
            diffs = np.diff(idx)
            gap_positions = np.flatnonzero(diffs - 1 >= min_gap_frames)
            for gp in reversed(gap_positions):
                after_count = idx.size - (int(gp) + 1)
                after_span = int(idx[-1]) - int(idx[gp + 1]) + 1
                if after_count >= 2 or after_span >= 2:
                    chosen_onset_frame = f0 + int(idx[gp + 1])
                    has_internal_gap = True
                    break

        onset_t = chosen_onset_frame * frame_dt
        offset_t = (f0 + int(idx[-1]) + 1) * frame_dt

        new_s = s
        if onset_t - s > _SNAP_MIN_TRIM_SILENCE:
            new_s = max(s, onset_t - _SNAP_PAD_ONSET)
        new_e = e
        if e - offset_t > _SNAP_MIN_TRIM_SILENCE:
            new_e = min(e, offset_t + _SNAP_PAD_OFFSET)
        if new_e < new_s:
            new_e = max(new_s, min(e, offset_t))

        # When Whisper split early before a pause, extend the previous word across only its
        # immediately contiguous trailing speech tail (never crossing silence into a breath).
        if (
            has_internal_gap
            and i > 0
            and not silent_flags[i - 1]
            and s - ends[i - 1] <= 0.08
            and int(idx[0]) <= 2
        ):
            tail_pos = int(idx[0])
            for k in range(1, idx.size):
                if f0 + int(idx[k]) >= chosen_onset_frame:
                    break
                if int(idx[k]) - tail_pos - 1 > max_tail_bridge:
                    break
                tail_pos = int(idx[k])
            tail_end = min(
                (f0 + tail_pos + 1) * frame_dt + _SNAP_PAD_OFFSET,
                new_s,
                ends[i - 1] + _SNAP_MAX_TAIL_EXTEND,
            )
            if tail_end > ends[i - 1]:
                ends[i - 1] = tail_end

        starts[i] = new_s
        ends[i] = new_e

    # Pass 2: shift wholly silent leading word(s) onto the next speech burst within 1.2s.
    i = 0
    count = len(track_words)
    while i < count:
        if not silent_flags[i]:
            i += 1
            continue
        run_start = i
        while i < count and silent_flags[i]:
            i += 1
        run_end = i

        search_from = ends[run_end - 1]
        search_to = min(duration, search_from + _SNAP_MAX_SILENT_LOOKAHEAD)
        f_from = max(0, min(n_frames, math.floor(search_from / frame_dt)))
        f_to = max(f_from, min(n_frames, math.ceil(search_to / frame_dt)))
        burst_f: int | None = None
        if f_to > f_from:
            rel = np.flatnonzero(active[f_from:f_to])
            for pos_idx in range(rel.size):
                cand = f_from + int(rel[pos_idx])
                win_end = min(n_frames, cand + 4)
                if int(np.count_nonzero(active[cand:win_end])) >= 2:
                    burst_f = cand
                    break
            if burst_f is None and rel.size > 0:
                burst_f = f_from + int(rel[0])

        if burst_f is None:
            continue

        burst_onset = max(0.0, burst_f * frame_dt - _SNAP_PAD_ONSET)
        if run_start > 0:
            burst_onset = max(burst_onset, ends[run_start - 1])

        if run_end < count:
            next_s = starts[run_end]
            next_e = ends[run_end]
            if burst_onset < next_s - 0.02:
                avail = next_s - burst_onset
                weights = [
                    max(1, len(track_words[k].text.strip())) for k in range(run_start, run_end)
                ]
                total_w = sum(weights)
                cursor = burst_onset
                for k, wt in zip(range(run_start, run_end), weights, strict=True):
                    span = avail * (wt / total_w)
                    starts[k] = cursor
                    ends[k] = cursor + span
                    cursor += span
            elif abs(burst_onset - next_s) <= 0.10 or burst_onset < next_e:
                span_start = (
                    min(burst_onset, next_s) if next_s >= burst_onset - 0.05 else burst_onset
                )
                span_end = max(span_start, next_e)
                group = list(range(run_start, run_end + 1))
                weights = [max(1, len(track_words[k].text.strip())) for k in group]
                total_w = sum(weights)
                cursor = span_start
                for k, wt in zip(group, weights, strict=True):
                    seg_dur = (span_end - span_start) * (wt / total_w)
                    starts[k] = cursor
                    ends[k] = cursor + seg_dur
                    cursor += seg_dur
        else:
            avail = max(0.0, duration - burst_onset)
            est = min(
                avail,
                sum(max(0.05, ends[k] - starts[k]) for k in range(run_start, run_end)),
            )
            weights = [max(1, len(track_words[k].text.strip())) for k in range(run_start, run_end)]
            total_w = sum(weights)
            cursor = burst_onset
            for k, wt in zip(range(run_start, run_end), weights, strict=True):
                span = est * (wt / total_w)
                starts[k] = cursor
                ends[k] = cursor + span
                cursor += span

    # Pass 3: guarantee finite, monotonic, track-clamped timestamps.
    snapped: list[Word] = []
    prev_end = 0.0
    for idx_w, word in enumerate(track_words):
        s = starts[idx_w] if math.isfinite(starts[idx_w]) else prev_end
        e = ends[idx_w] if math.isfinite(ends[idx_w]) else s
        s = max(prev_end, min(duration, max(0.0, s)))
        e = max(s, min(duration, e))
        snapped.append(Word(word.text, s, e, word.probability))
        prev_end = e
    return snapped


def _snap_track_words(track_words: list[Word], track: AudioTrack) -> list[Word]:
    """Refine track-local word timings against ``track.wav_path`` when available on disk."""
    if not track_words or not track.wav_path or not os.path.isfile(track.wav_path):
        return track_words
    try:
        rms, frame_dt = compute_rms_envelope(track.wav_path, frame_ms=_SNAP_FRAME_MS)
    except (OSError, ValueError, EOFError, wave.Error):
        return track_words
    if rms.size == 0:
        return track_words
    return _snap_track_words_to_rms(track_words, rms, frame_dt, track.duration)


def snap_words_to_speech(words: list[Word], tracks: list[AudioTrack]) -> list[Word]:
    """Snap book-time word timestamps to real acoustic speech envelopes across tracks.

    Tracks without a readable ``wav_path`` on disk are left untouched so synthetic unit tests
    and non-WAV pipelines behave identically.
    """
    if not words or not tracks:
        return list(words)
    ordered_tracks = sorted(tracks, key=lambda t: (t.offset, t.index))
    buckets: dict[int, list[Word]] = {track.index: [] for track in ordered_tracks}
    for word in words:
        owner = ordered_tracks[-1]
        for track in ordered_tracks:
            if word.start < track.end:
                owner = track
                break
        buckets[owner.index].append(
            Word(
                word.text,
                max(0.0, word.start - owner.offset),
                max(0.0, word.end - owner.offset),
                word.probability,
            )
        )

    result: list[Word] = []
    for track in ordered_tracks:
        local = buckets[track.index]
        if not local:
            continue
        local.sort(key=lambda w: (w.start, w.end))
        refined = _snap_track_words(local, track)
        result.extend(
            Word(w.text, w.start + track.offset, w.end + track.offset, w.probability)
            for w in refined
        )
    result.sort(key=lambda w: (w.start, w.end))
    return result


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
        ignored: list[str] = []
        if not vad:
            ignored.append("--no-vad")
        if beam_size != 5:
            ignored.append(f"--beam-size={beam_size}")
        if ignored:
            log(f"  note: mlx backend ignores {', '.join(ignored)}.")
    else:
        resolved_device, compute_type = pick_device(device)
        can_fall_back = resolved_device == "cuda" and device != "cuda"
        effective_batch_size = batch_size
    batched_fallback: str | None = None
    if resolved_backend == "faster-whisper" and not vad and effective_batch_size > 1:
        batched_fallback = "batched Whisper requires VAD (--no-vad disables VAD)"
        log(f"  warning: {batched_fallback}; falling back to batch_size=1.")
        effective_batch_size = 1
    effective_language = language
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

    def _record_detected(detected_lang: str) -> None:
        nonlocal effective_language
        if isinstance(detected_lang, str) and detected_lang and not effective_language:
            effective_language = detected_lang

    for track in tracks:
        key = (
            _cache_key(
                track, model_name, effective_language, vad, beam_size, window_seconds,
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
            if cached_language:
                _record_detected(cached_language)
            snapped_words = _snap_track_words(cached_words, track)
            words.extend(
                Word(w.text, w.start + track.offset, w.end + track.offset, w.probability)
                for w in snapped_words
            )
            info["cached_tracks"] += 1
            done += track.duration
            continue

        track_settings = _Settings(
            model_name, effective_language, vad, beam_size, window_seconds,
            backend=resolved_backend, batch_size=effective_batch_size,
        )
        if resolved_backend == "mlx":
            if model is None:
                log(f"  loading mlx-whisper model '{model_name}'")
                model = _import_mlx_whisper()
            track_words = _transcribe_track_mlx(
                model, track, len(tracks), track_settings,
                before=done, total=audio_total, started=started, log=log,
                on_language=_record_detected,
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
                        effective_batch_size = actual_batch
                        track_settings.batch_size = actual_batch
                        info["batch_size"] = actual_batch
                        if fallback is not None:
                            info["batched_fallback"] = fallback
                    track_words = _transcribe_track(
                        model, track, len(tracks), track_settings,
                        before=done, total=audio_total, started=started, log=log,
                        on_language=_record_detected,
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
        if track_settings.language:
            _record_detected(track_settings.language)
        _store_cached(cache_dir, key, track_words, effective_language, log=log)
        snapped_words = _snap_track_words(track_words, track)
        words.extend(
            Word(w.text, w.start + track.offset, w.end + track.offset, w.probability)
            for w in snapped_words
        )
        done += track.duration

    words.sort(key=lambda word: (word.start, word.end))
    info["language"] = effective_language
    info["words"] = len(words)
    info["seconds"] = round(time.monotonic() - started, 1)
    return words, info


def _hms(seconds: float) -> str:
    seconds = max(0.0, seconds)
    hours, rest = divmod(int(seconds), 3600)
    minutes, secs = divmod(rest, 60)
    return f"{hours}:{minutes:02d}:{secs:02d}" if hours else f"{minutes}:{secs:02d}"
