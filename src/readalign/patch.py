"""Rebuild an EPUB with media overlays from an existing align.json without running ASR."""

from __future__ import annotations

import json
import os
import posixpath
import shutil
import tempfile
from collections import defaultdict
from collections.abc import Collection
from urllib.parse import unquote

from .a11y import _AUDIO_APPLE_BOOKS_OK
from .align import (
    TimedSentence,
    TimedWord,
    _build_sentence_word_timings,
    _is_finite_number,
    _track_for,
    enforce_monotonic,
)
from .audio import AudioTrack, discover_inputs, plan_tracks, prepare_tracks, require_ffmpeg
from .epub import EpubPackage, load_epub
from .errors import InputError
from .fs import ensure_directory, reserve_work_paths, same_path
from .package import build_output, ensure_mimetype, validate_external_audio_base, write_epub
from .smil import GRANULARITIES


def _validate_non_negative_time(value: object, label: str) -> float:
    if not _is_finite_number(value) or value < 0:
        raise InputError(f"{label} must be a finite non-negative number")
    return float(value)


def _validate_word_row(word: object, row_index: int, word_index: int) -> dict:
    label = f"alignment[{row_index}].words[{word_index}]"
    if not isinstance(word, dict):
        raise InputError(f"{label} must be a JSON object")
    if "text" not in word or not isinstance(word["text"], str):
        raise InputError(f"{label}.text must be a string")
    if "start" not in word or "end" not in word:
        raise InputError(f"{label} must include 'start' and 'end'")
    start = _validate_non_negative_time(word["start"], f"{label}.start")
    end = _validate_non_negative_time(word["end"], f"{label}.end")
    if end < start:
        raise InputError(f"{label}.end ({end}) must not be earlier than start ({start})")

    normalized: dict = {
        "text": word["text"],
        "start": start,
        "end": end,
    }
    if "id" in word and word["id"] is not None:
        if not isinstance(word["id"], str):
            raise InputError(f"{label}.id must be a string")
        normalized["id"] = word["id"]
    if "clip_begin" in word and word["clip_begin"] is not None:
        normalized["clip_begin"] = _validate_non_negative_time(
            word["clip_begin"], f"{label}.clip_begin"
        )
    if "clip_end" in word and word["clip_end"] is not None:
        normalized["clip_end"] = _validate_non_negative_time(
            word["clip_end"], f"{label}.clip_end"
        )
    if (
        "clip_begin" in normalized
        and "clip_end" in normalized
        and normalized["clip_end"] < normalized["clip_begin"]
    ):
        raise InputError(
            f"{label}.clip_end ({normalized['clip_end']}) must not be earlier than "
            f"clip_begin ({normalized['clip_begin']})"
        )
    if "interpolated" in word:
        if not isinstance(word["interpolated"], bool):
            raise InputError(f"{label}.interpolated must be a boolean")
        normalized["interpolated"] = word["interpolated"]
    else:
        normalized["interpolated"] = False
    return normalized


def load_align_json(path: str) -> dict:
    """Load and validate an align.json sidecar produced by readalign or edited by hand."""
    if not os.path.exists(path):
        raise InputError(f"alignment file not found: {path}")
    if os.path.isdir(path):
        raise InputError(f"alignment path points at a directory: {path}")
    try:
        with open(path, encoding="utf-8") as handle:
            payload = json.load(handle)
    except OSError as exc:
        raise InputError(f"cannot read alignment file {path}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise InputError(f"alignment file {path} is not valid JSON: {exc}") from exc

    if not isinstance(payload, dict):
        raise InputError(f"alignment file {path} must contain a JSON object")
    if "alignment" not in payload or not isinstance(payload["alignment"], list):
        raise InputError(f"alignment file {path} must contain an 'alignment' list")

    audio_meta: list[dict] = []
    if "audio" in payload and payload["audio"] is not None:
        if not isinstance(payload["audio"], list):
            raise InputError(f"alignment file {path}: 'audio' must be a list")
        for idx, item in enumerate(payload["audio"]):
            if not isinstance(item, dict):
                raise InputError(f"audio[{idx}] must be a JSON object")
            entry: dict = {}
            if "index" in item:
                if isinstance(item["index"], bool) or not isinstance(item["index"], int):
                    raise InputError(f"audio[{idx}].index must be an integer")
                entry["index"] = item["index"]
            if "href" in item and item["href"] is not None:
                if not isinstance(item["href"], str):
                    raise InputError(f"audio[{idx}].href must be a string")
                entry["href"] = item["href"]
            if "source" in item and item["source"] is not None:
                if not isinstance(item["source"], str):
                    raise InputError(f"audio[{idx}].source must be a string")
                entry["source"] = item["source"]
            if "offset" in item and item["offset"] is not None:
                entry["offset"] = _validate_non_negative_time(
                    item["offset"], f"audio[{idx}].offset"
                )
            if "duration" in item and item["duration"] is not None:
                duration = _validate_non_negative_time(item["duration"], f"audio[{idx}].duration")
                if duration <= 0:
                    raise InputError(f"audio[{idx}].duration must be positive")
                entry["duration"] = duration
            audio_meta.append(entry)

    rows: list[dict] = []
    for index, raw in enumerate(payload["alignment"]):
        label = f"alignment[{index}]"
        if not isinstance(raw, dict):
            raise InputError(f"{label} must be a JSON object")
        for required in ("id", "document"):
            if required not in raw:
                raise InputError(f"{label} is missing required key '{required}'")

        fragment_id = raw["id"]
        if not isinstance(fragment_id, str) or not fragment_id.strip():
            raise InputError(f"{label}.id must be a non-empty string")
        document = raw["document"]
        if not isinstance(document, str) or not document.strip():
            raise InputError(f"{label}.document must be a non-empty string")

        has_start = "start" in raw and raw["start"] is not None
        has_end = "end" in raw and raw["end"] is not None
        if has_start != has_end:
            raise InputError(f"{label} must include both 'start' and 'end', or neither")

        has_clip_begin = "clip_begin" in raw and raw["clip_begin"] is not None
        has_clip_end = "clip_end" in raw and raw["clip_end"] is not None
        if has_clip_begin != has_clip_end:
            raise InputError(f"{label} must include both 'clip_begin' and 'clip_end', or neither")

        if not has_start and not has_clip_begin:
            raise InputError(
                f"{label} must include either 'start'/'end' or 'clip_begin'/'clip_end'"
            )

        row: dict = {
            "id": fragment_id.strip(),
            "document": document.strip(),
        }
        if has_start:
            start = _validate_non_negative_time(raw["start"], f"{label}.start")
            end = _validate_non_negative_time(raw["end"], f"{label}.end")
            if end <= start:
                raise InputError(f"{label}.end ({end}) must be greater than start ({start})")
            row["start"] = start
            row["end"] = end
        if "audio" in raw and raw["audio"] is not None:
            if not isinstance(raw["audio"], str):
                raise InputError(f"{label}.audio must be a string")
            row["audio"] = raw["audio"]
        if has_clip_begin:
            clip_begin = _validate_non_negative_time(raw["clip_begin"], f"{label}.clip_begin")
            clip_end = _validate_non_negative_time(raw["clip_end"], f"{label}.clip_end")
            if clip_end <= clip_begin:
                raise InputError(
                    f"{label}.clip_end ({clip_end}) must be greater than clip_begin ({clip_begin})"
                )
            row["clip_begin"] = clip_begin
            row["clip_end"] = clip_end
        if "confidence" in raw and raw["confidence"] is not None:
            confidence = raw["confidence"]
            if not _is_finite_number(confidence) or not 0.0 <= float(confidence) <= 1.0:
                raise InputError(f"{label}.confidence must be a finite number between 0 and 1")
            row["confidence"] = float(confidence)
        if "drift" in raw and raw["drift"] is not None:
            row["drift"] = _validate_non_negative_time(raw["drift"], f"{label}.drift")
        if "interpolated" in raw:
            if not isinstance(raw["interpolated"], bool):
                raise InputError(f"{label}.interpolated must be a boolean")
            row["interpolated"] = raw["interpolated"]
        if "text" in raw and raw["text"] is not None:
            if not isinstance(raw["text"], str):
                raise InputError(f"{label}.text must be a string")
            row["text"] = raw["text"]
        if "words" in raw and raw["words"] is not None:
            if not isinstance(raw["words"], list):
                raise InputError(f"{label}.words must be a list")
            row["words"] = [
                _validate_word_row(word, index, word_idx)
                for word_idx, word in enumerate(raw["words"])
            ]
        rows.append(row)

    return {
        "version": payload.get("version"),
        "title": payload.get("title"),
        "sentences": len(rows),
        "audio": audio_meta,
        "alignment": rows,
    }


def _norm_text(text: str) -> str:
    return " ".join(text.split()).casefold()


def _doc_keys(href: str) -> tuple[str, ...]:
    norm = href.replace("\\", "/")
    decoded = unquote(norm)
    return (
        norm.casefold(),
        decoded.casefold(),
        posixpath.basename(decoded).casefold(),
    )


def _resolve_row_track(
    row: dict,
    tracks: list[AudioTrack],
    audio_index_by_href: dict[str, int],
    audio_offset_by_index: dict[int, float],
    *,
    prefer_clip_times: bool = False,
    log=None,
) -> tuple[AudioTrack, float, float]:
    emit = log if log is not None else (lambda *_: None)
    by_index = {track.index: track for track in tracks}
    by_name: dict[str, AudioTrack] = {}
    for track in tracks:
        for candidate in (
            track.href,
            posixpath.basename(track.href),
            track.source,
            os.path.basename(track.source),
        ):
            by_name.setdefault(candidate.replace("\\", "/").casefold(), track)

    matched_track: AudioTrack | None = None
    audio_ref = row.get("audio")
    if isinstance(audio_ref, str) and audio_ref:
        ref_norm = audio_ref.replace("\\", "/").casefold()
        ref_base = posixpath.basename(ref_norm)
        matched_track = by_name.get(ref_norm) or by_name.get(ref_base)
        if matched_track is None:
            mapped_index = audio_index_by_href.get(ref_norm) or audio_index_by_href.get(ref_base)
            if mapped_index is not None:
                matched_track = by_index.get(mapped_index)

    has_global = "start" in row and "end" in row
    has_clip = "clip_begin" in row and "clip_end" in row
    if matched_track is None:
        if has_global:
            matched_track = _track_for(tracks, row["start"])
        else:
            matched_track = tracks[0]
            if len(tracks) > 1:
                emit(
                    f"warning: {row['id']}: clip-only row has no matching 'audio' ref; "
                    f"assuming track {matched_track.index}"
                )

    recorded_offset = audio_offset_by_index.get(matched_track.index)
    effective_offset = matched_track.offset if recorded_offset is None else recorded_offset
    use_clip = not has_global or (
        has_clip
        and (
            prefer_clip_times
            or (
                recorded_offset is not None
                and abs(recorded_offset - matched_track.offset) > 0.01
            )
        )
    )
    if use_clip:
        start = matched_track.offset + row["clip_begin"]
        end = matched_track.offset + row["clip_end"]
    else:
        start = row["start"]
        end = row["end"]
        if has_clip and (
            abs((start - effective_offset) - row["clip_begin"]) > 0.02
            or abs((end - effective_offset) - row["clip_end"]) > 0.02
        ):
            emit(
                f"warning: {row['id']}: clip_begin/clip_end "
                f"({row['clip_begin']:.3f}, {row['clip_end']:.3f}) disagree with start/end "
                f"relative to track offset ({start - effective_offset:.3f}, "
                f"{end - effective_offset:.3f}); using start/end "
                "(pass prefer_clip_times=True / --use-clip-times to use clip times)"
            )

    if start < matched_track.offset - 0.01 or start >= matched_track.end:
        resolved_track = _track_for(tracks, start)
        if resolved_track.index != matched_track.index:
            emit(
                f"note: {row['id']}: start {start:.3f}s falls outside track "
                f"{matched_track.index} [{matched_track.offset:.3f}, {matched_track.end:.3f}]; "
                f"reassigning to track {resolved_track.index}"
            )
            matched_track = resolved_track

    return matched_track, start, end


def _build_patched_word_timings(
    raw_words: list[dict],
    row: dict,
    start: float,
    end: float,
    track_index: int,
) -> list[TimedWord]:
    """Build TimedWord list, rescaling smoothly when sentence bounds were edited."""
    if not raw_words:
        return []
    shift = start - row["start"] if "start" in row else 0.0
    shifted_starts = [word["start"] + shift for word in raw_words]
    shifted_ends = [word["end"] + shift for word in raw_words]
    orig_start = shifted_starts[0]
    orig_end = shifted_ends[-1]
    needs_rescale = abs(orig_start - start) > 0.01 or abs(orig_end - end) > 0.01

    word_timings: list[TimedWord] = []
    if needs_rescale:
        orig_span = orig_end - orig_start
        target_span = end - start
        count = len(raw_words)
        for word_pos, word in enumerate(raw_words):
            if orig_span > 1e-6:
                scale = target_span / orig_span
                w_start = start + (shifted_starts[word_pos] - orig_start) * scale
                w_end = start + (shifted_ends[word_pos] - orig_start) * scale
            else:
                step = target_span / count
                w_start = start + word_pos * step
                w_end = start + (word_pos + 1) * step
            word_timings.append(
                TimedWord(
                    word_index=word_pos,
                    text=word["text"],
                    start=max(0.0, w_start),
                    end=max(0.0, w_end),
                    track_index=track_index,
                    interpolated=bool(word.get("interpolated", False)),
                    fragment_id=str(word.get("id", "")),
                )
            )
        return word_timings

    for word_pos, word in enumerate(raw_words):
        word_timings.append(
            TimedWord(
                word_index=word_pos,
                text=word["text"],
                start=max(0.0, shifted_starts[word_pos]),
                end=max(0.0, shifted_ends[word_pos]),
                track_index=track_index,
                interpolated=bool(word.get("interpolated", False)),
                fragment_id=str(word.get("id", "")),
            )
        )
    return word_timings


def _match_rows(
    package: EpubPackage,
    payload: dict,
    tracks: list[AudioTrack],
    granularity: str,
    *,
    prefer_clip_times: bool = False,
    log=None,
) -> tuple[list[TimedSentence | None], dict[str, int]]:
    sentences = [sentence for doc in package.docs for sentence in doc.sentences]
    doc_key_to_index: dict[str, int] = {}
    id_lookup: dict[tuple[int, str], int] = {}
    text_lookup: dict[tuple[int, str], list[int]] = defaultdict(list)
    doc_sentence_positions: dict[int, list[int]] = defaultdict(list)

    global_pos = 0
    for doc_index, doc in enumerate(package.docs):
        for key in _doc_keys(doc.href):
            doc_key_to_index.setdefault(key, doc_index)
        for sentence in doc.sentences:
            id_lookup[(doc_index, sentence.fragment_id)] = global_pos
            text_lookup[(doc_index, _norm_text(sentence.text))].append(global_pos)
            doc_sentence_positions[doc_index].append(global_pos)
            global_pos += 1

    audio_index_by_href: dict[str, int] = {}
    audio_offset_by_index: dict[int, float] = {}
    for item in payload.get("audio", ()):
        idx = item.get("index")
        if idx is None:
            continue
        if "offset" in item:
            audio_offset_by_index[idx] = item["offset"]
        for key in ("href", "source"):
            val = item.get(key)
            if isinstance(val, str) and val:
                norm = val.replace("\\", "/").casefold()
                audio_index_by_href.setdefault(norm, idx)
                audio_index_by_href.setdefault(posixpath.basename(norm), idx)

    timed_slots: list[TimedSentence | None] = [None] * len(sentences)
    doc_cursor: dict[int, int] = defaultdict(int)
    stats = {
        "matched_by_id": 0,
        "matched_by_text": 0,
        "matched_by_index": 0,
        "unmatched_rows": 0,
        "word_timings_loaded": 0,
    }

    for row in payload["alignment"]:
        doc_index: int | None = None
        for key in _doc_keys(row["document"]):
            if key in doc_key_to_index:
                doc_index = doc_key_to_index[key]
                break
        if doc_index is None:
            stats["unmatched_rows"] += 1
            continue

        slot_index: int | None = None
        match_kind = ""
        candidate_id = id_lookup.get((doc_index, row["id"]))
        if candidate_id is not None and timed_slots[candidate_id] is None:
            slot_index = candidate_id
            match_kind = "id"
        elif row.get("text"):
            for pos in text_lookup.get((doc_index, _norm_text(row["text"])), ()):
                if timed_slots[pos] is None:
                    slot_index = pos
                    match_kind = "text"
                    break
        if slot_index is None:
            positions = doc_sentence_positions.get(doc_index, ())
            cursor = doc_cursor[doc_index]
            while cursor < len(positions) and timed_slots[positions[cursor]] is not None:
                cursor += 1
            if cursor < len(positions):
                slot_index = positions[cursor]
                cursor += 1
                match_kind = "index"
            doc_cursor[doc_index] = cursor

        if slot_index is None:
            stats["unmatched_rows"] += 1
            continue

        sentence = sentences[slot_index]
        track, start, end = _resolve_row_track(
            row,
            tracks,
            audio_index_by_href,
            audio_offset_by_index,
            prefer_clip_times=prefer_clip_times,
            log=log,
        )
        word_timings: list[TimedWord] = []
        raw_words = row.get("words")
        if raw_words:
            word_timings = _build_patched_word_timings(raw_words, row, start, end, track.index)
            stats["word_timings_loaded"] += len(word_timings)
        elif granularity == "word":
            word_timings = _build_sentence_word_timings(sentence, start, end, {}, tracks)

        timed_slots[slot_index] = TimedSentence(
            sentence=sentence,
            start=start,
            end=end,
            confidence=row.get("confidence", 1.0),
            track_index=track.index,
            interpolated=bool(row.get("interpolated", False)),
            drift=row.get("drift", 0.0),
            word_timings=word_timings,
        )
        stats[f"matched_by_{match_kind}"] += 1

    enforce_monotonic(timed_slots, tracks, record_drift=False)
    stats["unmatched_sentences"] = sum(1 for entry in timed_slots if entry is None)
    return timed_slots, stats


def patch_epub(
    epub_path: str,
    audio_input: str,
    align_json_path: str,
    out_path: str,
    *,
    audio_format: str = "auto",
    audio_bitrate: str = "96k",
    split_chapters: str = "auto",
    max_track_minutes: float = 45.0,
    granularity: str = "sentence",
    narrator: str | None = None,
    external_audio_base: str | None = None,
    highlight_color: str | None = None,
    highlight_css: str | None = None,
    accessibility_metadata: bool = False,
    preset: str | None = None,
    upgrade_epub2: bool = True,
    skip_docs: Collection[str] = (),
    language: str | None = None,
    prefer_clip_times: bool = False,
    work_dir: str | None = None,
    log=print,
) -> dict:
    """Rebuild an EPUB with media overlays from align.json without invoking ASR."""
    if granularity not in GRANULARITIES:
        raise InputError(
            f"unknown SMIL granularity '{granularity}': expected one of {', '.join(GRANULARITIES)}"
        )
    if not _is_finite_number(max_track_minutes) or max_track_minutes < 0:
        raise InputError("max track minutes must be a finite non-negative number")
    remote_base = (
        validate_external_audio_base(external_audio_base)
        if external_audio_base is not None
        else None
    )
    resolved_out = os.path.abspath(out_path)
    if os.path.isdir(resolved_out):
        raise InputError(f"output path points at a directory: {resolved_out}")
    if same_path(resolved_out, epub_path):
        raise InputError("output path is the same file as the input EPUB")
    if same_path(resolved_out, align_json_path):
        raise InputError("output path would overwrite the alignment JSON file")

    payload = load_align_json(align_json_path)
    log(f"reading {epub_path}")
    package = load_epub(
        epub_path,
        upgrade_epub2=upgrade_epub2,
        skip_docs=skip_docs,
        language=language,
    )
    sentences = [sentence for doc in package.docs for sentence in doc.sentences]
    if not sentences:
        raise InputError(f"{epub_path} has spine documents but no sentences to patch")

    require_ffmpeg()
    sources = discover_inputs(audio_input)
    for source in sources:
        if same_path(resolved_out, source):
            raise InputError(f"output path would overwrite source audio: {source}")

    active_work_dir = work_dir or tempfile.mkdtemp(prefix="readalign-patch-")
    temporary = work_dir is None
    ensure_directory(active_work_dir, "work directory")
    try:
        protected = [epub_path, align_json_path, resolved_out, *sources]
        reserve_work_paths(active_work_dir, len(sources), protected)
        effective_audio_format = audio_format
        planned = plan_tracks(
            sources,
            audio_format=effective_audio_format,
            split_chapters=split_chapters,
            max_track_minutes=max_track_minutes,
        )
        if preset == "apple-books" and audio_format == "auto" and any(
            item.media_type.lower() not in _AUDIO_APPLE_BOOKS_OK for item in planned
        ):
            log(
                "note: apple-books preset requires MP3 or AAC audio; "
                "transcoding incompatible input to MP3"
            )
            effective_audio_format = "mp3"
            planned = plan_tracks(
                sources,
                audio_format=effective_audio_format,
                split_chapters=split_chapters,
                max_track_minutes=max_track_minutes,
            )
        reserve_work_paths(active_work_dir, len(planned), protected)
        tracks = prepare_tracks(
            sources,
            active_work_dir,
            audio_bitrate,
            log=log,
            audio_format=effective_audio_format,
            planned=planned,
        )
        timed_slots, stats = _match_rows(
            package,
            payload,
            tracks,
            granularity,
            prefer_clip_times=prefer_clip_times,
            log=log,
        )
        entries_by_doc: dict[str, list[TimedSentence]] = {}
        for entry in timed_slots:
            if entry is None:
                continue
            doc = package.docs[entry.sentence.doc_index]
            entries_by_doc.setdefault(doc.manifest_id, []).append(entry)
        if not entries_by_doc:
            raise InputError(
                f"no entries from {align_json_path} matched sentences in {epub_path}"
            )

        files, build_summary = build_output(
            package,
            entries_by_doc,
            tracks,
            narrator=narrator,
            granularity=granularity,
            external_audio_base=remote_base,
            highlight_color=highlight_color,
            highlight_css=highlight_css,
            accessibility_metadata=accessibility_metadata,
            preset=preset,
        )
        ensure_mimetype(files)
        write_epub(resolved_out, files, package.order)
    finally:
        if temporary:
            shutil.rmtree(active_work_dir, ignore_errors=True)

    matched = stats["matched_by_id"] + stats["matched_by_text"] + stats["matched_by_index"]
    return {
        **build_summary,
        "out": resolved_out,
        "matched_sentences": matched,
        "total_sentences": len(sentences),
        **stats,
        "asr_skipped": True,
    }
