"""Enumerate the narration, measure it with ffprobe, and prepare what actually ships.

Original files are never modified. Everything that goes into the EPUB is either a stream copy or
a transcode written into the work directory, and every timestamp readalign produces is measured
against those prepared files, so the clock values always describe the audio the reader plays.
"""

from __future__ import annotations

import glob as globlib
import json
import math
import os
import re
import shutil
import subprocess
import wave
from dataclasses import dataclass, field

import numpy as np

from .errors import DependencyError, DRMError, InputError
from .fs import same_path

AUDIO_EXTENSIONS = {
    ".mp3", ".m4a", ".m4b", ".mp4", ".flac", ".ogg", ".oga", ".opus", ".wav", ".aiff", ".aif",
    ".wma", ".aac",
}
DRM_EXTENSIONS = {".aax", ".aa", ".acsm", ".aaxc"}

#: Codec tags Apple FairPlay uses; ffprobe reports these for a protected track.
_DRM_CODEC_TAGS = {"drmi", "drms", "enca", "encv"}

SAMPLE_RATE = 16000

_SILENCE_RE = re.compile(r"silence_(start|end): (-?[\d.]+)")
_NUMBER_RE = re.compile(r"(\d+)")


@dataclass
class Chapter:
    start: float
    end: float
    title: str


@dataclass
class AudioTrack:
    """One prepared audio file, plus where it sits in the book's overall timeline."""

    index: int
    source: str
    path: str
    href: str
    media_type: str
    duration: float
    offset: float
    chapters: list[Chapter] = field(default_factory=list)
    transcoded: bool = False
    wav_path: str | None = None
    source_offset: float = 0.0

    @property
    def end(self) -> float:
        return self.offset + self.duration


@dataclass
class PlannedTrack:
    """One prepared track planned from a source file before running ffmpeg."""

    index: int
    source: str
    probe: dict
    suffix: str
    media_type: str
    transcode: bool
    start: float = 0.0
    end: float | None = None
    title: str | None = None
    split: bool = False
    segment_number: int = 1
    source_total_segments: int = 1


def natural_key(name: str) -> tuple:
    """Sort ``track2`` before ``track10``, the way a person names audiobook parts."""
    parts = _NUMBER_RE.split(os.path.basename(name).casefold())
    return tuple(int(part) if part.isdigit() else part for part in parts)


def require_ffmpeg() -> None:
    missing = [tool for tool in ("ffmpeg", "ffprobe") if shutil.which(tool) is None]
    if missing:
        raise DependencyError(
            f"{' and '.join(missing)} not found on PATH. readalign needs ffmpeg installed: "
            "https://ffmpeg.org/download.html"
        )


def _run(command: list[str], what: str) -> subprocess.CompletedProcess:
    try:
        return subprocess.run(command, capture_output=True, text=True, encoding="utf-8",
                              errors="replace", check=False)
    except OSError as exc:
        raise DependencyError(f"could not run {command[0]} ({what}): {exc}") from exc


def ffprobe(path: str) -> dict:
    """Probe a media file, returning the parsed ffprobe JSON."""
    result = _run(
        [
            "ffprobe", "-v", "error", "-print_format", "json",
            "-show_format", "-show_streams", "-show_chapters", path,
        ],
        f"probing {path}",
    )
    if result.returncode != 0:
        detail = (result.stderr or "").strip().splitlines()
        message = detail[-1] if detail else f"exit code {result.returncode}"
        raise InputError(f"ffprobe could not read {path}: {message}")
    try:
        return json.loads(result.stdout)
    except json.JSONDecodeError as exc:
        raise InputError(f"ffprobe returned unreadable output for {path}: {exc}") from exc


def _audio_stream(probe: dict, path: str) -> dict:
    streams = [s for s in probe.get("streams", []) if s.get("codec_type") == "audio"]
    if not streams:
        raise InputError(f"{path} contains no audio stream")
    return streams[0]


def _duration_of(probe: dict, path: str) -> float:
    for source in (probe.get("format", {}), _audio_stream(probe, path)):
        value = source.get("duration")
        if value:
            try:
                duration = float(value)
            except (TypeError, ValueError):
                continue
            if math.isfinite(duration) and duration > 0:
                return duration
    raise InputError(f"{path} has no readable duration; is it a complete audio file?")


def _reject_drm(path: str, probe: dict | None = None) -> None:
    name = os.path.basename(path)
    if os.path.splitext(path)[1].lower() in DRM_EXTENSIONS:
        raise DRMError(f"readalign does not handle DRM-protected files: {name}")
    if probe is None:
        return
    for stream in probe.get("streams", []):
        if (stream.get("codec_tag_string") or "").lower() in _DRM_CODEC_TAGS:
            raise DRMError(f"readalign does not handle DRM-protected files: {name}")
    raw_tags = probe.get("format", {}).get("tags") or {}
    tags = {key.lower(): value for key, value in raw_tags.items()}
    if any("drm" in key for key in tags):
        raise DRMError(f"readalign does not handle DRM-protected files: {name}")


def discover_inputs(path: str) -> list[str]:
    """Return the audio files to use, in playback order."""
    if os.path.exists(path):
        if os.path.isfile(path):
            _reject_drm(path)
            if os.path.splitext(path)[1].lower() not in AUDIO_EXTENSIONS:
                raise InputError(
                    f"{path} does not look like an audio file "
                    f"(expected one of {', '.join(sorted(AUDIO_EXTENSIONS))})"
                )
            return [path]
        entries = []
        for name in os.listdir(path):
            suffix = os.path.splitext(name)[1].lower()
            if suffix in DRM_EXTENSIONS:
                # Refuse the whole directory rather than transcribe around a protected file.
                raise DRMError(f"readalign does not handle DRM-protected files: {name}")
            if suffix in AUDIO_EXTENSIONS and os.path.isfile(os.path.join(path, name)):
                entries.append(os.path.join(path, name))
        if not entries:
            wanted = ", ".join(sorted(AUDIO_EXTENSIONS))
            raise InputError(f"no audio files in {path} (looked for {wanted})")
        return sorted(entries, key=natural_key)
    if globlib.has_magic(path):
        # The shell does not expand patterns handed to a native command on Windows, so the
        # glob has to be read here rather than left to argv.
        matches = [match for match in globlib.glob(path) if os.path.isfile(match)]
        for match in matches:
            _reject_drm(match)
        entries = [
            match
            for match in matches
            if os.path.splitext(match)[1].lower() in AUDIO_EXTENSIONS
        ]
        if not entries:
            raise InputError(
                f"--audio matched no audio files: {path} "
                f"(expected one of {', '.join(sorted(AUDIO_EXTENSIONS))})"
            )
        return sorted(entries, key=natural_key)
    raise InputError(f"audio not found: {path}")


def _chapters_from(probe: dict) -> list[Chapter]:
    chapters: list[Chapter] = []
    for entry in probe.get("chapters", []):
        try:
            start = float(entry.get("start_time", 0.0))
            end = float(entry.get("end_time", 0.0))
        except (TypeError, ValueError):
            continue
        if not math.isfinite(start) or not math.isfinite(end) or start < 0 or end <= start:
            continue
        title = (entry.get("tags") or {}).get("title") or f"Chapter {len(chapters) + 1}"
        chapters.append(Chapter(start=start, end=end, title=title))
    return chapters


def _output_plan(
    path: str, probe: dict, audio_format: str = "auto", *, allow_opus: bool = True
) -> tuple[str, str, bool]:
    """Pick the extension, media type and whether a transcode is needed for a source file."""
    stream = _audio_stream(probe, path)
    codec = (stream.get("codec_name") or "").lower()
    if audio_format == "mp3":
        return ".mp3", "audio/mpeg", codec != "mp3"
    names = (probe.get("format", {}).get("format_name") or "").split(",")
    container = {name.strip() for name in names}
    if audio_format == "aac":
        is_m4a = codec == "aac" and bool(container & {"mov", "mp4", "m4a", "3gp", "3g2", "mj2"})
        return ".m4a", "audio/mp4", not is_m4a
    if codec == "mp3":
        return ".mp3", "audio/mpeg", False
    if codec == "aac" and container & {"mov", "mp4", "m4a", "3gp", "3g2", "mj2"}:
        return ".m4a", "audio/mp4", False
    if allow_opus and codec == "opus" and container & {"ogg"}:
        return ".opus", "audio/ogg; codecs=opus", False
    return ".m4a", "audio/mp4", True


def _valid_chapters(probe: dict | None, duration: float) -> list[Chapter]:
    if not probe or duration <= 0:
        return []
    valid: list[Chapter] = []
    for chapter in _chapters_from(probe):
        start = max(0.0, min(duration, chapter.start))
        end = max(0.0, min(duration, chapter.end))
        if end - start <= 0.01:
            continue
        valid.append(Chapter(start=start, end=end, title=chapter.title))
    valid.sort(key=lambda chapter: (chapter.start, chapter.end))
    return valid


def _segment_title(chapters: list[Chapter], start: float, end: float, index: int) -> str:
    best_title = f"Part {index}"
    best_score = (0.0, float("-inf"))
    for chapter in chapters:
        overlap = min(end, chapter.end) - max(start, chapter.start)
        if overlap <= 0:
            continue
        # Prefer the narrowest chapter when an enclosing book-level chapter ties on overlap.
        score = (overlap, -(chapter.end - chapter.start))
        if score > best_score:
            best_score = score
            best_title = chapter.title
    return best_title


def plan_tracks(
    sources: list[str],
    *,
    audio_format: str = "auto",
    split_chapters: str = "auto",
    max_track_minutes: float = 45.0,
    allow_opus: bool = True,
) -> list[PlannedTrack]:
    """Probe every source and plan the prepared output tracks and split intervals."""
    if audio_format not in {"auto", "mp3", "aac"}:
        raise InputError("audio format must be auto, mp3, or aac")
    if split_chapters not in {"auto", "always", "never"}:
        raise InputError("split chapters policy must be auto, always, or never")
    if not math.isfinite(max_track_minutes) or max_track_minutes < 0:
        raise InputError("max track minutes must be finite and non-negative")

    max_seconds = max_track_minutes * 60.0
    planned: list[PlannedTrack] = []
    next_index = 1
    for source in sources:
        probe = ffprobe(source)
        _reject_drm(source, probe)
        suffix, media_type, transcode = _output_plan(
            source, probe, audio_format, allow_opus=allow_opus
        )
        if split_chapters == "never":
            planned.append(
                PlannedTrack(
                    index=next_index,
                    source=source,
                    probe=probe,
                    suffix=suffix,
                    media_type=media_type,
                    transcode=transcode,
                )
            )
            next_index += 1
            continue

        duration = _duration_of(probe, source)
        valid_chapters = _valid_chapters(probe, duration)
        should_split = len(valid_chapters) >= 2 or (max_seconds > 0 and duration > max_seconds)
        intervals = (
            plan_split_boundaries(
                probe,
                source,
                duration,
                max_seconds=max_seconds,
                use_chapters=True,
                use_silences=True,
            )
            if should_split
            else [(0.0, duration)]
        )
        is_split = len(intervals) > 1
        for segment_number, (start, end) in enumerate(intervals, start=1):
            title = (
                _segment_title(valid_chapters, start, end, next_index) if is_split else None
            )
            planned.append(
                PlannedTrack(
                    index=next_index,
                    source=source,
                    probe=probe,
                    suffix=suffix,
                    media_type=media_type,
                    transcode=transcode,
                    start=start,
                    end=end,
                    title=title,
                    split=is_split,
                    segment_number=segment_number,
                    source_total_segments=len(intervals),
                )
            )
            next_index += 1
    return planned


def prepare_tracks(
    sources: list[str],
    workdir: str,
    bitrate: str,
    log=print,
    *,
    audio_format: str = "auto",
    split_chapters: str = "never",
    max_track_minutes: float = 45.0,
    allow_opus: bool = True,
    planned: list[PlannedTrack] | None = None,
) -> list[AudioTrack]:
    """Copy, transcode, or split every source into EPUB core media types and measure them.

    MP3, AAC-in-MP4 and Opus-in-Ogg are core media types in EPUB 3, so they are stream-copied.
    Anything else (FLAC, WAV, ALAC, WMA) is transcoded to AAC, because a reading system is not
    required to play it. Explicit MP3 output avoids AAC/Opus decoder limitations in some readers.
    Setting ``allow_opus=False`` or ``audio_format="aac"`` forces Opus to transcode to AAC for
    reading systems such as Apple Books that reject Ogg Opus.
    """
    if planned is None:
        planned = plan_tracks(
            sources,
            audio_format=audio_format,
            split_chapters=split_chapters,
            max_track_minutes=max_track_minutes,
            allow_opus=allow_opus,
        )
    audio_dir = os.path.join(workdir, "audio")
    for item in planned:
        target = os.path.join(audio_dir, f"part{item.index:03d}{item.suffix}")
        if any(same_path(target, original) for original in sources):
            raise InputError(f"the work directory would overwrite source audio: {target}")
    os.makedirs(audio_dir, exist_ok=True)
    tracks: list[AudioTrack] = []
    offset = 0.0
    total = len(planned)
    for item in planned:
        target = os.path.join(audio_dir, f"part{item.index:03d}{item.suffix}")
        if item.split:
            label = (
                f"[{item.index}/{total}] {os.path.basename(item.source)} "
                f"({item.segment_number}/{item.source_total_segments}: {item.title})"
            )
        else:
            label = f"[{item.index}/{total}] {os.path.basename(item.source)}"
        codec_label = "MP3" if item.suffix == ".mp3" else "AAC"
        mode = "transcoding to " + codec_label if item.transcode else "stream copy"
        log(f"  {label} -> {mode}")
        command = ["ffmpeg", "-nostdin", "-v", "error", "-y"]
        if item.split:
            command += ["-ss", f"{item.start:.6f}"]
        command += ["-i", item.source]
        if item.split and item.end is not None:
            command += ["-t", f"{item.end - item.start:.6f}"]
        command += [
            "-map", "0:a:0", "-map_chapters", "-1" if item.split else "0", "-vn",
        ]
        codec = "libmp3lame" if item.suffix == ".mp3" else "aac"
        command += ["-c:a", codec, "-b:a", bitrate] if item.transcode else ["-c:a", "copy"]
        if item.split and not item.transcode:
            command += ["-avoid_negative_ts", "make_zero"]
        if item.suffix == ".m4a":
            command += ["-movflags", "+faststart"]
        result = _run([*command, target], f"preparing {item.source}")
        if result.returncode != 0 or not os.path.exists(target):
            detail = (result.stderr or "").strip().splitlines()
            raise InputError(
                f"ffmpeg could not prepare {item.source}: "
                f"{detail[-1] if detail else 'unknown error'}"
            )
        prepared = ffprobe(target)
        duration = _duration_of(prepared, target)
        chapters = (
            [Chapter(start=0.0, end=duration, title=item.title or f"Part {item.index}")]
            if item.split
            else (_chapters_from(prepared) or _chapters_from(item.probe))
        )
        tracks.append(
            AudioTrack(
                index=item.index,
                source=item.source,
                path=target,
                href=f"audio/part{item.index:03d}{item.suffix}",
                media_type=item.media_type,
                duration=duration,
                offset=offset,
                chapters=chapters,
                transcoded=item.transcode,
                source_offset=item.start if item.split else 0.0,
            )
        )
        offset += duration
    return tracks


def decode_wav(track: AudioTrack, workdir: str) -> str:
    """Decode a prepared track to 16 kHz mono PCM for the recogniser."""
    wav_dir = os.path.join(workdir, "wav")
    os.makedirs(wav_dir, exist_ok=True)
    target = os.path.join(wav_dir, f"part{track.index:03d}.wav")
    if same_path(target, track.source):
        raise InputError(f"the work directory would overwrite source audio: {target}")
    result = _run(
        [
            "ffmpeg", "-nostdin", "-v", "error", "-y", "-i", track.path,
            "-ac", "1", "-ar", str(SAMPLE_RATE), "-c:a", "pcm_s16le", "-f", "wav", target,
        ],
        f"decoding {track.path}",
    )
    if result.returncode != 0 or not os.path.exists(target):
        detail = (result.stderr or "").strip().splitlines()
        raise InputError(
            f"ffmpeg could not decode {track.source}: {detail[-1] if detail else 'unknown error'}"
        )
    track.wav_path = target
    return target


def read_wav_segment(wav_path: str, start: float, end: float) -> np.ndarray:
    """Read ``[start, end)`` seconds of a 16 kHz mono WAV as float32 in -1..1."""
    with wave.open(wav_path, "rb") as handle:
        frames = handle.getnframes()
        first = max(0, min(frames, int(start * SAMPLE_RATE)))
        last = max(first, min(frames, int(end * SAMPLE_RATE)))
        handle.setpos(first)
        raw = handle.readframes(last - first)
    return np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0


def compute_rms_envelope(wav_path: str, frame_ms: int = 10) -> tuple[np.ndarray, float]:
    """Compute a streaming per-frame RMS energy envelope from a 16-bit PCM WAV file.

    Returns ``(rms, frame_dt)`` where ``rms`` is a 1-D float32 array in ``[0, 1]`` and
    ``frame_dt`` is the frame hop duration in seconds. Streaming in chunks keeps peak
    memory near 1 MB even for multi-hour tracks.
    """
    with wave.open(wav_path, "rb") as handle:
        sample_rate = handle.getframerate()
        channels = handle.getnchannels()
        sampwidth = handle.getsampwidth()
        total_frames = handle.getnframes()
        if sample_rate <= 0 or total_frames <= 0 or sampwidth != 2 or channels < 1:
            return np.empty(0, dtype=np.float32), frame_ms / 1000.0
        hop = max(1, round(sample_rate * frame_ms / 1000.0))
        frame_dt = hop / float(sample_rate)
        chunk_samples = 6000 * hop  # ~60s per chunk
        rms_chunks: list[np.ndarray] = []
        leftover = np.empty(0, dtype=np.float32)
        while True:
            raw = handle.readframes(chunk_samples)
            if not raw:
                break
            samples = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
            if channels > 1:
                usable = (samples.size // channels) * channels
                samples = samples[:usable].reshape(-1, channels).mean(axis=1)
            if leftover.size:
                samples = np.concatenate((leftover, samples))
            full_frames = samples.size // hop
            if full_frames > 0:
                matrix = samples[: full_frames * hop].reshape(full_frames, hop)
                rms_chunks.append(np.sqrt(np.mean(matrix * matrix, axis=1)))
            leftover = samples[full_frames * hop :]
        if leftover.size >= max(1, hop // 2):
            tail_rms = float(np.sqrt(np.mean(leftover * leftover)))
            rms_chunks.append(np.array([tail_rms], dtype=np.float32))
    if not rms_chunks:
        return np.empty(0, dtype=np.float32), frame_dt
    return np.concatenate(rms_chunks), frame_dt


def detect_silences(
    wav_path: str, noise_db: int = -32, min_duration: float = 0.35
) -> list[tuple[float, float]]:
    """Find silent stretches, used to cut long files where no word is being spoken."""
    result = _run(
        [
            "ffmpeg", "-nostdin", "-v", "info", "-i", wav_path,
            "-af", f"silencedetect=noise={noise_db}dB:d={min_duration}", "-f", "null", "-",
        ],
        f"scanning {wav_path} for silence",
    )
    silences: list[tuple[float, float]] = []
    start: float | None = None
    for kind, value in _SILENCE_RE.findall(result.stderr or ""):
        moment = float(value)
        if kind == "start":
            start = moment
        elif start is not None:
            silences.append((start, moment))
            start = None
    return silences


def plan_split_boundaries(
    probe: dict | None,
    wav_or_source: str | None,
    duration: float,
    *,
    max_seconds: float,
    use_chapters: bool = True,
    use_silences: bool = True,
) -> list[tuple[float, float]]:
    """Return contiguous ``(start, end)`` intervals covering ``[0.0, duration]``.

    Valid embedded chapters are used when at least two exist. Any span exceeding
    ``max_seconds`` (when ``max_seconds > 0``) is subdivided at silences near multiples of
    ``max_seconds``; when fewer than two chapters exist and ``duration > max_seconds``, cuts
    are placed at silences near ``max_seconds`` multiples.
    """
    if duration <= 0:
        return []
    valid = _valid_chapters(probe, duration) if use_chapters else []
    boundaries = (
        [chapter.start for chapter in valid if 0.0 < chapter.start < duration]
        if len(valid) >= 2
        else []
    )
    if max_seconds and max_seconds > 0 and not _covers(boundaries, duration, max_seconds):
        silences = detect_silences(wav_or_source) if (use_silences and wav_or_source) else []
        boundaries = _merge_boundaries(boundaries, silences, duration, max_seconds)

    intervals: list[tuple[float, float]] = []
    cursor = 0.0
    for boundary in [*sorted(boundaries), duration]:
        if boundary - cursor <= 0.01:
            continue
        intervals.append((cursor, boundary))
        cursor = boundary
    if intervals and intervals[-1][1] < duration:
        intervals[-1] = (intervals[-1][0], duration)
    return intervals or [(0.0, duration)]


def plan_windows(track: AudioTrack, max_seconds: float) -> list[tuple[float, float]]:
    """Split a track into recogniser-sized windows that never cut through speech.

    Chapter marks are used when the file has them; otherwise the cut lands in the middle of the
    longest silence near the target boundary. This keeps peak memory flat for a 20-hour m4b.
    """
    if track.duration <= max_seconds:
        return [(0.0, track.duration)]
    probe = {
        "chapters": [
            {
                "start_time": chapter.start,
                "end_time": chapter.end,
                "tags": {"title": chapter.title},
            }
            for chapter in track.chapters
        ]
    }
    return plan_split_boundaries(
        probe,
        track.wav_path or track.path,
        track.duration,
        max_seconds=max_seconds,
    )


def _covers(boundaries: list[float], duration: float, max_seconds: float) -> bool:
    cursor = 0.0
    for boundary in [*sorted(boundaries), duration]:
        if boundary - cursor > max_seconds:
            return False
        cursor = boundary
    return True


def _merge_boundaries(
    boundaries: list[float],
    silences: list[tuple[float, float]],
    duration: float,
    max_seconds: float,
) -> list[float]:
    chosen = sorted(boundaries)
    cursor = 0.0
    result: list[float] = []
    pending = [*chosen, duration]
    slack = min(120.0, max_seconds * 0.2)
    for boundary in pending:
        while boundary - cursor > max_seconds:
            target = cursor + max_seconds
            candidates = [
                (end - start, (start + end) / 2)
                for start, end in silences
                if end > start
                and cursor + max_seconds * 0.5 < (start + end) / 2 < min(target + slack, boundary)
            ]
            cut = max(candidates)[1] if candidates else target
            result.append(cut)
            cursor = cut
        if boundary < duration:
            result.append(boundary)
        cursor = boundary
    return result
