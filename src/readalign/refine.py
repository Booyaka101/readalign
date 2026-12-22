"""Optional forced-alignment pass that sharpens sentence and word boundaries.

Whisper's word timestamps come from attention weights and are typically good to a few tenths of
a second. A dedicated forced aligner does better, so ``--aligner qwen3`` (Apache-2.0,
``Qwen/Qwen3-ForcedAligner-0.6B``) or ``--refine`` / ``--aligner mms`` (torchaudio ``MMS_FA``,
CC BY-NC 4.0) runs over each already-aligned stretch and replaces the boundaries it is confident
about.

Optional dependencies are never imported unless refinement is explicitly requested, and model
weights are never downloaded otherwise.
"""

from __future__ import annotations

import contextlib
import difflib
import math
import os
import sys
from typing import Any

import numpy as np

from .align import (
    AlignmentResult,
    TimedSentence,
    _build_sentence_word_timings,
    enforce_monotonic,
)
from .audio import SAMPLE_RATE, AudioTrack, read_wav_segment
from .errors import DependencyError, InputError
from .textnorm import tokenize_words

#: Seconds of audio handed to the aligner at once. Keeping chunks bounded caps peak memory
#: independently of how long the book is.
CHUNK_SECONDS = 40.0

#: Context added either side of a chunk so a boundary word is never cut in half.
PAD_SECONDS = 0.5

#: Boundaries are only replaced when the new value is within this many seconds of the old one.
MAX_SHIFT = 2.0

ALIGNER_BACKENDS = ("mms", "qwen3")

QWEN3_MODEL_ID = "Qwen/Qwen3-ForcedAligner-0.6B"

LICENCE_NOTE = (
    "the MMS-300m forced aligner is licensed CC BY-NC 4.0 (non-commercial). "
    "Output timings refined with it inherit that restriction."
)

QWEN3_LICENCE_NOTE = (
    "Qwen/Qwen3-ForcedAligner-0.6B is licensed Apache-2.0 (commercial use permitted)."
)

#: Map ISO 639-1/639-3 codes and names to the language strings expected by Qwen3ForcedAligner.
QWEN3_LANGUAGE_MAP = {
    "en": "English",
    "eng": "English",
    "english": "English",
    "zh": "Chinese",
    "zho": "Chinese",
    "chi": "Chinese",
    "cmn": "Chinese",
    "chinese": "Chinese",
    "yue": "Cantonese",
    "cantonese": "Cantonese",
    "fr": "French",
    "fra": "French",
    "fre": "French",
    "french": "French",
    "de": "German",
    "deu": "German",
    "ger": "German",
    "german": "German",
    "it": "Italian",
    "ita": "Italian",
    "italian": "Italian",
    "ja": "Japanese",
    "jpn": "Japanese",
    "japanese": "Japanese",
    "ko": "Korean",
    "kor": "Korean",
    "korean": "Korean",
    "pt": "Portuguese",
    "por": "Portuguese",
    "portuguese": "Portuguese",
    "ru": "Russian",
    "rus": "Russian",
    "russian": "Russian",
    "es": "Spanish",
    "spa": "Spanish",
    "spanish": "Spanish",
    "ar": "Arabic",
    "ara": "Arabic",
    "arabic": "Arabic",
    "nl": "Dutch",
    "nld": "Dutch",
    "dut": "Dutch",
    "dutch": "Dutch",
    "pl": "Polish",
    "pol": "Polish",
    "polish": "Polish",
    "tr": "Turkish",
    "tur": "Turkish",
    "turkish": "Turkish",
    "sv": "Swedish",
    "swe": "Swedish",
    "swedish": "Swedish",
    "hi": "Hindi",
    "hin": "Hindi",
    "hindi": "Hindi",
    "id": "Indonesian",
    "ind": "Indonesian",
    "indonesian": "Indonesian",
    "vi": "Vietnamese",
    "vie": "Vietnamese",
    "vietnamese": "Vietnamese",
    "th": "Thai",
    "tha": "Thai",
    "thai": "Thai",
}


def resolve_qwen3_language(language: str | None) -> str:
    """Resolve an ISO language code or name to a Qwen3ForcedAligner language label."""
    if not language:
        return "English"
    cleaned = language.strip().lower().split("-")[0].split("_")[0]
    return QWEN3_LANGUAGE_MAP.get(cleaned, language.strip())


def _load_bundle(device: str):
    try:
        import torch
        import torchaudio
    except ImportError as exc:
        raise DependencyError(
            "--refine needs the optional extra: pip install 'readalign[refine]'"
        ) from exc
    try:
        bundle = torchaudio.pipelines.MMS_FA
        model = bundle.get_model()
    except Exception as exc:
        message = str(exc)
        raise DependencyError(
            f"could not load the MMS forced aligner. It is downloaded once from "
            f"download.pytorch.org, so this needs network access. Underlying error: {message}"
        ) from exc
    resolved = device
    if device == "auto":
        resolved = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(resolved).eval()
    return torch, bundle, model, resolved


def _load_qwen3_aligner(device: str, model_id: str = QWEN3_MODEL_ID) -> tuple[Any, str]:
    """Load Apache-2.0 Qwen3-ForcedAligner-0.6B via the optional ``readalign[qwen3]`` extra."""
    try:
        import torch
        from qwen_asr import Qwen3ForcedAligner
    except ImportError as exc:
        raise DependencyError(
            "--aligner qwen3 needs the optional extra: pip install 'readalign[qwen3]'"
        ) from exc

    resolved = device
    if device == "auto":
        resolved = "cuda" if torch.cuda.is_available() else "cpu"
    if resolved == "cuda":
        bf16_ok = bool(getattr(torch.cuda, "is_bf16_supported", lambda: False)())
        dtype = torch.bfloat16 if bf16_ok else torch.float16
        device_map = "cuda:0"
    else:
        dtype = torch.float32
        device_map = resolved

    try:
        model = Qwen3ForcedAligner.from_pretrained(
            model_id,
            dtype=dtype,
            device_map=device_map,
        )
    except Exception as exc:
        raise DependencyError(
            f"could not load the Qwen3 forced aligner ({model_id}). It is downloaded once from "
            f"Hugging Face, so this needs network access or a cached snapshot. "
            f"Underlying error: {exc}"
        ) from exc
    return model, resolved


def align_words_qwen3(
    model: Any,
    samples: np.ndarray,
    sample_rate: int,
    text: str,
    *,
    language: str | None = None,
) -> list[tuple[str, float, float]]:
    """Run ``Qwen3ForcedAligner.align`` on a waveform segment and normalize word timestamps.

    Returns ``(word_text, start_sec, end_sec)`` tuples relative to ``samples[0]``.
    """
    if not text.strip() or samples.size == 0:
        return []
    resolved_lang = resolve_qwen3_language(language)
    waveform = np.ascontiguousarray(samples, dtype=np.float32)
    raw = model.align(
        audio=(waveform, int(sample_rate)),
        text=text,
        language=resolved_lang,
    )
    items = (
        raw[0]
        if isinstance(raw, (list, tuple)) and raw and isinstance(raw[0], (list, tuple))
        else raw
    )
    if not items:
        return []

    duration = float(waveform.size) / float(sample_rate)
    normalized: list[tuple[str, float, float]] = []
    for item in items:
        if isinstance(item, dict):
            word_text = str(item.get("text", "")).strip()
            start = item.get("start_time", item.get("start"))
            end = item.get("end_time", item.get("end"))
        else:
            word_text = str(getattr(item, "text", "")).strip()
            start = getattr(item, "start_time", getattr(item, "start", None))
            end = getattr(item, "end_time", getattr(item, "end", None))
        if not word_text or start is None or end is None:
            continue
        start_f = float(start)
        end_f = float(end)
        if not (math.isfinite(start_f) and math.isfinite(end_f)):
            continue
        start_f = max(0.0, min(start_f, duration))
        end_f = max(start_f, min(end_f, duration))
        normalized.append((word_text, start_f, end_f))
    return normalized


def _chunks(entries: list[TimedSentence]) -> list[list[TimedSentence]]:
    chunks: list[list[TimedSentence]] = []
    current: list[TimedSentence] = []
    for entry in entries:
        if current and entry.end - current[0].start > CHUNK_SECONDS:
            chunks.append(current)
            current = []
        current.append(entry)
    if current:
        chunks.append(current)
    return chunks


def _transcript(
    entries: list[TimedSentence],
    vocabulary: set[str],
    *,
    language: str | None = None,
) -> tuple[list[str], list[tuple[int, int]], list[int]]:
    """Flatten the chunk's sentences into MMS aligner words with sentence spans and word indices."""
    words: list[str] = []
    spans: list[tuple[int, int]] = []
    word_origins: list[int] = []
    for entry in entries:
        tokens, origins = tokenize_words(entry.sentence.words, language=language)
        start = len(words)
        for token, word_idx in zip(tokens, origins, strict=True):
            cleaned = "".join(character for character in token if character in vocabulary)
            if cleaned:
                words.append(cleaned)
                word_origins.append(word_idx)
        spans.append((start, len(words)))
    return words, spans, word_origins


def _map_qwen3_to_chunk(
    chunk: list[TimedSentence],
    aligned: list[tuple[str, float, float]],
    origin: float,
    tracks: list[AudioTrack],
    *,
    language: str | None = None,
) -> tuple[int, float]:
    """Match Qwen3 word timestamps back to the chunk's sentences and update boundaries."""
    book_tokens: list[str] = []
    book_word_indices: list[int] = []
    sentence_spans: list[tuple[int, int]] = []
    for entry in chunk:
        tokens, origins = tokenize_words(entry.sentence.words, language=language)
        start = len(book_tokens)
        book_tokens.extend(tokens)
        book_word_indices.extend(origins)
        sentence_spans.append((start, len(book_tokens)))

    if not book_tokens or not aligned:
        return 0, 0.0

    aligned_tokens, aligned_origins = tokenize_words(
        [item[0] for item in aligned], language=language
    )
    if not aligned_tokens:
        return 0, 0.0

    mapping = [-1] * len(book_tokens)
    if book_tokens == aligned_tokens:
        for idx in range(len(book_tokens)):
            mapping[idx] = aligned_origins[idx]
    else:
        matcher = difflib.SequenceMatcher(None, book_tokens, aligned_tokens, autojunk=False)
        for book_off, aligned_off, length in matcher.get_matching_blocks():
            for step in range(length):
                mapping[book_off + step] = aligned_origins[aligned_off + step]

    adjusted = 0
    total_shift = 0.0
    for entry, (first, last) in zip(chunk, sentence_spans, strict=True):
        if last <= first:
            continue
        matched_positions = [pos for pos in range(first, last) if mapping[pos] >= 0]
        if not matched_positions:
            continue
        first_item = aligned[mapping[matched_positions[0]]]
        last_item = aligned[mapping[matched_positions[-1]]]
        new_start = origin + first_item[1]
        new_end = origin + last_item[2]
        if new_end <= new_start:
            continue
        if abs(new_start - entry.start) > MAX_SHIFT or abs(new_end - entry.end) > MAX_SHIFT:
            continue
        total_shift += abs(new_start - entry.start)
        entry.start, entry.end = new_start, new_end
        entry.interpolated = False
        anchors: dict[int, tuple[float, float]] = {}
        for pos in matched_positions:
            word_idx = book_word_indices[pos]
            _, w_s, w_e = aligned[mapping[pos]]
            abs_s, abs_e = origin + w_s, origin + w_e
            if word_idx in anchors:
                prev_s, prev_e = anchors[word_idx]
                anchors[word_idx] = (min(prev_s, abs_s), max(prev_e, abs_e))
            else:
                anchors[word_idx] = (abs_s, abs_e)
        entry.word_timings = _build_sentence_word_timings(
            entry.sentence, new_start, new_end, anchors, tracks
        )
        adjusted += 1
    return adjusted, total_shift


def _enforce_refined_monotonic(entries: list[TimedSentence], tracks: list[AudioTrack]) -> None:
    """Keep refined bounds monotonic globally, or per document for out-of-order chapter maps."""
    out_of_order = False
    by_doc: dict[int, list[TimedSentence]] = {}
    prev_doc: int | None = None
    prev_start: float | None = None
    for entry in entries:
        by_doc.setdefault(entry.sentence.doc_index, []).append(entry)
        if (
            prev_doc is not None
            and entry.sentence.doc_index != prev_doc
            and prev_start is not None
            and entry.start < prev_start - 0.01
        ):
            out_of_order = True
        prev_doc = entry.sentence.doc_index
        prev_start = entry.start
    if out_of_order:
        for doc_entries in by_doc.values():
            enforce_monotonic(doc_entries, tracks, record_drift=False)
    else:
        enforce_monotonic(entries, tracks, record_drift=False)


def _safe_torch_inference_context(torch_module: Any | None, resolved_device: str):
    """Disable cuDNN on Windows CUDA when ctranslate2 is already loaded to avoid DLL clash."""
    if (
        torch_module is not None
        and os.name == "nt"
        and resolved_device == "cuda"
        and "ctranslate2" in sys.modules
    ):
        backends = getattr(torch_module, "backends", None)
        cudnn = getattr(backends, "cudnn", None)
        flags = getattr(cudnn, "flags", None)
        if callable(flags):
            return flags(enabled=False)
    return contextlib.nullcontext()


def _refine_mms(
    result: AlignmentResult,
    tracks: list[AudioTrack],
    *,
    device: str,
    language: str | None = None,
    log,
) -> dict:
    torch, bundle, model, resolved = _load_bundle(device)
    tokenizer = bundle.get_tokenizer()
    aligner = bundle.get_aligner()
    vocabulary = set(bundle.get_dict())
    by_index = {track.index: track for track in tracks}
    log(f"  refining boundaries with MMS_FA on {resolved}")

    adjusted = 0
    failed = 0
    total_shift = 0.0
    for track_index, track in sorted(by_index.items()):
        if track.wav_path is None:
            continue
        entries = sorted(
            (entry for entry in result.timed if entry.track_index == track_index),
            key=lambda entry: entry.start,
        )
        if not entries:
            continue
        for chunk in _chunks(entries):
            words, spans, word_origins = _transcript(chunk, vocabulary, language=language)
            if not words:
                continue
            begin = max(0.0, chunk[0].start - track.offset - PAD_SECONDS)
            finish = min(track.duration, chunk[-1].end - track.offset + PAD_SECONDS)
            if finish - begin < 0.05:
                continue
            samples = read_wav_segment(track.wav_path, begin, finish)
            if samples.size < SAMPLE_RATE // 10:
                continue
            waveform = torch.from_numpy(samples).unsqueeze(0).to(resolved)
            try:
                with torch.inference_mode(), _safe_torch_inference_context(torch, resolved):
                    emission, _ = model(waveform)
                    token_spans = aligner(emission[0], tokenizer(words))
            except Exception as exc:
                failed += 1
                if failed == 1:
                    log(f"  warning: the refiner failed on one chunk and was skipped: {exc}")
                continue
            ratio = waveform.size(1) / emission.size(1)
            origin = begin + track.offset
            starts = [origin + span[0].start * ratio / SAMPLE_RATE for span in token_spans]
            ends = [origin + span[-1].end * ratio / SAMPLE_RATE for span in token_spans]
            for entry, (first, last) in zip(chunk, spans, strict=True):
                if last <= first or last > len(starts):
                    continue
                new_start, new_end = starts[first], ends[last - 1]
                if new_end <= new_start:
                    continue
                if abs(new_start - entry.start) > MAX_SHIFT or abs(new_end - entry.end) > MAX_SHIFT:
                    continue
                total_shift += abs(new_start - entry.start)
                entry.start, entry.end = new_start, new_end
                entry.interpolated = False
                anchors: dict[int, tuple[float, float]] = {}
                for pos in range(first, last):
                    w_idx = word_origins[pos]
                    if w_idx in anchors:
                        prev_s, prev_e = anchors[w_idx]
                        anchors[w_idx] = (min(prev_s, starts[pos]), max(prev_e, ends[pos]))
                    else:
                        anchors[w_idx] = (starts[pos], ends[pos])
                entry.word_timings = _build_sentence_word_timings(
                    entry.sentence, new_start, new_end, anchors, tracks
                )
                adjusted += 1

    _enforce_refined_monotonic(result.timed, tracks)
    skipped = f", {failed} chunk(s) skipped" if failed else ""
    log(f"  refined {adjusted} sentence boundaries{skipped}")
    return {
        "aligner": "mms",
        "model": "MMS_FA",
        "device": resolved,
        "adjusted": adjusted,
        "failed_chunks": failed,
        "mean_shift": round(total_shift / adjusted, 3) if adjusted else 0.0,
        "licence": LICENCE_NOTE,
    }


def _refine_qwen3(
    result: AlignmentResult,
    tracks: list[AudioTrack],
    *,
    device: str,
    model_id: str,
    language: str | None,
    log,
) -> dict:
    model, resolved = _load_qwen3_aligner(device, model_id=model_id)
    by_index = {track.index: track for track in tracks}
    resolved_lang = resolve_qwen3_language(language)
    log(f"  refining boundaries with {model_id} on {resolved} ({resolved_lang})")

    adjusted = 0
    failed = 0
    total_shift = 0.0
    for track_index, track in sorted(by_index.items()):
        if track.wav_path is None:
            continue
        entries = sorted(
            (entry for entry in result.timed if entry.track_index == track_index),
            key=lambda entry: entry.start,
        )
        if not entries:
            continue
        for chunk in _chunks(entries):
            chunk_text = " ".join(entry.sentence.text for entry in chunk).strip()
            if not chunk_text:
                continue
            begin = max(0.0, chunk[0].start - track.offset - PAD_SECONDS)
            finish = min(track.duration, chunk[-1].end - track.offset + PAD_SECONDS)
            if finish - begin < 0.05:
                continue
            samples = read_wav_segment(track.wav_path, begin, finish)
            if samples.size < SAMPLE_RATE // 10:
                continue
            try:
                with _safe_torch_inference_context(sys.modules.get("torch"), resolved):
                    aligned = align_words_qwen3(
                        model,
                        samples,
                        SAMPLE_RATE,
                        chunk_text,
                        language=resolved_lang,
                    )
            except Exception as exc:
                failed += 1
                if failed == 1:
                    log(f"  warning: the refiner failed on one chunk and was skipped: {exc}")
                continue
            origin = begin + track.offset
            chunk_adjusted, chunk_shift = _map_qwen3_to_chunk(
                chunk, aligned, origin, tracks, language=language
            )
            adjusted += chunk_adjusted
            total_shift += chunk_shift

    _enforce_refined_monotonic(result.timed, tracks)
    skipped = f", {failed} chunk(s) skipped" if failed else ""
    log(f"  refined {adjusted} sentence boundaries{skipped}")
    return {
        "aligner": "qwen3",
        "model": model_id,
        "language": resolved_lang,
        "device": resolved,
        "adjusted": adjusted,
        "failed_chunks": failed,
        "mean_shift": round(total_shift / adjusted, 3) if adjusted else 0.0,
        "licence": QWEN3_LICENCE_NOTE,
    }


def refine(
    result: AlignmentResult,
    tracks: list[AudioTrack],
    *,
    device: str = "auto",
    aligner: str = "mms",
    model_id: str = QWEN3_MODEL_ID,
    language: str | None = None,
    log=print,
) -> dict:
    """Replace Whisper's sentence and word boundaries with forced-aligned ones."""
    if aligner == "mms":
        return _refine_mms(result, tracks, device=device, language=language, log=log)
    if aligner == "qwen3":
        return _refine_qwen3(
            result,
            tracks,
            device=device,
            model_id=model_id,
            language=language,
            log=log,
        )
    raise InputError(
        f"unknown forced aligner '{aligner}': expected one of {', '.join(ALIGNER_BACKENDS)}"
    )
