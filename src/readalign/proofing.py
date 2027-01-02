"""Interactive HTML proofing workbench, narrator pickup lists, and DAW marker exports.

Everything here is read-only analysis over an existing alignment result and ASR transcript.
Generated HTML is fully self-contained (zero CDN requests), implements the Booyaka Instrument
v3 design system (Pure Paper / Crisp Obsidian + Signal Terracotta), and escapes all untrusted book
and transcript text.
"""

from __future__ import annotations

import bisect
import csv
import difflib
import hashlib
import html
import io
import json
import os
import re
from collections import Counter
from itertools import pairwise
from pathlib import Path
from urllib.parse import quote, urlparse

from . import __version__
from .align import CONFIDENT, AlignmentResult, TimedSentence, _track_for, align_tokens
from .asr import Word
from .audio import AudioTrack
from .clock import format_clock
from .epub import EpubPackage, Sentence
from .errors import InputError
from .fs import ensure_directory, write_text
from .report import report_metrics
from .textnorm import tokenize_words

SUPPORTED_DAWS = ("reaper", "audition", "protools")

_SAFE_URI_SCHEMES = {"", "http", "https"}

_KIND_COLORS = {
    "omission": "E11D48",
    "substitution": "D97706",
    "insertion": "7C3AED",
    "long_pause": "0284C7",
    "drift": "EA580C",
    "interpolated": "64748B",
    "low_confidence": "CA8A04",
    "unaligned": "DC2626",
}

_KIND_LABELS = {
    "omission": "Omission",
    "substitution": "Substitution",
    "insertion": "Insertion",
    "long_pause": "Long Pause",
    "drift": "Drift",
    "interpolated": "Interpolated",
    "low_confidence": "Low Confidence",
    "unaligned": "Unaligned",
}

_KIND_MICRO_LABELS = {
    "omission": "OMISSION",
    "substitution": "SUBSTITUTION",
    "insertion": "INSERTION",
    "long_pause": "PAUSE",
    "drift": "DRIFT",
    "interpolated": "INTERPOLATED",
    "low_confidence": "LOW CONF",
    "unaligned": "UNALIGNED",
}

_PAUSE_MARKER_RE = re.compile(r"\[pause[^\]]*\]", re.IGNORECASE)
_EXTRA_BEFORE_RE = re.compile(r"^\[extra before\]\s*", re.IGNORECASE)


def _safe_audio_uri(
    uri: str | None, *, trusted_file_uris: set[str] | None = None
) -> str | None:
    """Allow relative paths and safe web URIs; allow file:// only when explicitly trusted."""
    if not uri:
        return None
    cleaned = uri.strip()
    if not cleaned:
        return None
    if any(ord(ch) < 32 for ch in cleaned):
        return None
    scheme = urlparse(cleaned).scheme.lower()
    if scheme == "file":
        return cleaned if trusted_file_uris and cleaned in trusted_file_uris else None
    if scheme not in _SAFE_URI_SCHEMES:
        return None
    return cleaned


def local_audio_uri(source_path: str, base_dir: str) -> str:
    """Return a relative POSIX path from ``base_dir`` to ``source_path``, or a file:// URI."""
    abs_source = os.path.abspath(source_path)
    abs_base = os.path.abspath(base_dir)
    try:
        rel = os.path.relpath(abs_source, abs_base)
    except ValueError:
        return Path(abs_source).resolve().as_uri()
    return quote(Path(rel).as_posix(), safe="/")


def _single_line(text: str) -> str:
    return " ".join(str(text).split())


def _excerpt(text: str, limit: int = 80) -> str:
    compact = _single_line(text)
    if len(compact) <= limit:
        return compact
    return compact[: limit - 3].rstrip() + "..."


def _json_for_script(payload: object) -> str:
    """Serialize JSON safely for embedding inside an HTML ``<script>`` tag."""
    return (
        json.dumps(payload, ensure_ascii=False)
        .replace("&", "\\u0026")
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


def _word_diff_html(book_text: str, spoken_text: str) -> str:
    """Render an escaped inline HTML diff using <del> for book words and <ins> for ASR words."""
    book_words = book_text.split()
    spoken_words = spoken_text.split()
    if not book_words and not spoken_words:
        return ""
    matcher = difflib.SequenceMatcher(None, book_words, spoken_words, autojunk=False)
    parts: list[str] = []
    for tag, b1, b2, a1, a2 in matcher.get_opcodes():
        if tag == "equal":
            parts.append(html.escape(" ".join(book_words[b1:b2])))
        elif tag == "delete":
            removed = html.escape(" ".join(book_words[b1:b2]))
            parts.append(f'<del class="diff-del">{removed}</del>')
        elif tag == "insert":
            added = html.escape(" ".join(spoken_words[a1:a2]))
            parts.append(f'<ins class="diff-ins">{added}</ins>')
        elif tag == "replace":
            removed = html.escape(" ".join(book_words[b1:b2]))
            added = html.escape(" ".join(spoken_words[a1:a2]))
            parts.append(
                f'<del class="diff-del">{removed}</del> <ins class="diff-ins">{added}</ins>'
            )
    return " ".join(parts)


def _words_in_span(sorted_words: list[Word], starts: list[float], start: float, end: float):
    left = bisect.bisect_left(starts, start - 0.05)
    selected: list[Word] = []
    for idx in range(left, len(sorted_words)):
        word = sorted_words[idx]
        if word.start > end + 0.05:
            break
        mid = (word.start + word.end) * 0.5
        if start <= mid <= end:
            selected.append(word)
    return selected


def _context_snippet(words: list[str], start: int, end: int, pad: int = 3) -> str:
    if not words:
        return ""
    left = max(0, start - pad)
    right = min(len(words), end + pad)
    prefix = "... " if left > 0 else ""
    suffix = " ..." if right < len(words) else ""
    return prefix + " ".join(words[left:right]) + suffix


def _track_source_key(track: AudioTrack) -> str:
    return os.path.normcase(os.path.normpath(track.source))


def _make_issue(
    *,
    kind: str,
    document: str,
    sentence_id: str,
    track: AudioTrack,
    book_time: float,
    duration: float,
    book_text: str,
    spoken_text: str,
    context: str,
    sentence_text: str | None = None,
    context_before: str | None = None,
    context_after: str | None = None,
    asr_confidence: float | None = None,
    low_asr_confidence: bool = False,
) -> dict:
    b_time = max(0.0, book_time)
    src_offset = max(0.0, float(track.source_offset))
    t_time = max(0.0, b_time - track.offset) + src_offset
    item: dict = {
        "id": "",
        "kind": kind,
        "document": document,
        "sentence_id": sentence_id,
        "track_index": track.index,
        "audio_file": os.path.basename(track.source),
        "book_time": round(b_time, 3),
        "track_time": round(t_time, 3),
        "source_offset": round(src_offset, 3),
        "duration": round(max(0.0, duration), 3),
        "book_text": _single_line(book_text),
        "spoken_text": _single_line(spoken_text),
        "context": _single_line(context),
        "asr_confidence": round(asr_confidence, 4) if asr_confidence is not None else None,
        "low_asr_confidence": bool(low_asr_confidence),
    }
    if sentence_text is not None:
        item["sentence_text"] = _single_line(sentence_text)
    if context_before is not None:
        item["context_before"] = _single_line(context_before)
    if context_after is not None:
        item["context_after"] = _single_line(context_after)
    return item


def _assign_issue_ids(issues: list[dict], prefix: str = "P") -> list[dict]:
    issues.sort(key=lambda item: (item["book_time"], item["track_index"], item["kind"]))
    for index, issue in enumerate(issues, start=1):
        issue["id"] = f"{prefix}-{index:04d}"
    return issues


def _mean_probability(words: list[Word]) -> float | None:
    if not words:
        return None
    return sum(float(word.probability) for word in words) / len(words)


def _trim_compound_edges(
    book_tokens: list[str],
    asr_tokens: list[str],
    b1: int,
    b2: int,
    a1: int,
    a2: int,
    max_span: int = 3,
) -> tuple[int, int, int, int]:
    """Strip compound/hyphenation spacing matches from both ends of a diff hunk."""
    if b2 > b1 and a2 > a1 and "".join(book_tokens[b1:b2]) == "".join(asr_tokens[a1:a2]):
        return b2, b2, a2, a2

    def _find_edge_match(from_end: bool) -> tuple[int, int] | None:
        b_rem = b2 - b1
        a_rem = a2 - a1
        for k in range(1, min(max_span, b_rem) + 1):
            b_slice = book_tokens[b2 - k : b2] if from_end else book_tokens[b1 : b1 + k]
            b_joined = "".join(b_slice)
            for m in range(1, min(max_span, a_rem) + 1):
                if k == 1 and m == 1:
                    continue
                a_slice = asr_tokens[a2 - m : a2] if from_end else asr_tokens[a1 : a1 + m]
                if b_joined == "".join(a_slice):
                    return k, m
        return None

    while b1 < b2 and a1 < a2:
        match = _find_edge_match(from_end=False)
        if match is None:
            break
        b1 += match[0]
        a1 += match[1]
    while b1 < b2 and a1 < a2:
        match = _find_edge_match(from_end=True)
        if match is None:
            break
        b2 -= match[0]
        a2 -= match[1]
    return b1, b2, a1, a2


def _collect_readalong_sentences(
    result: AlignmentResult,
    tracks: list[AudioTrack],
    doc_hrefs: dict[int, str] | None = None,
    *,
    granularity: str = "sentence",
) -> list[dict]:
    """Collect sorted timed sentences for the Read-Along Preview workbench tab."""
    if not result.timed or not tracks:
        return []
    ordered_tracks = sorted(tracks, key=lambda item: (item.offset, item.index))
    track_by_index = {track.index: track for track in ordered_tracks}
    timed_sorted = sorted(
        result.timed,
        key=lambda item: (item.start, item.end, item.sentence.doc_index, item.sentence.index),
    )
    include_words = str(granularity or "sentence").strip().lower() == "word"
    rows: list[dict] = []
    for entry in timed_sorted:
        track = track_by_index.get(entry.track_index) or _track_for(ordered_tracks, entry.start)
        b_time = max(0.0, entry.start)
        src_offset = max(0.0, float(track.source_offset))
        t_time = max(0.0, b_time - track.offset) + src_offset
        doc = (
            doc_hrefs[entry.sentence.doc_index]
            if doc_hrefs and entry.sentence.doc_index in doc_hrefs
            else f"doc-{entry.sentence.doc_index}"
        )
        row: dict = {
            "id": entry.sentence.fragment_id,
            "document": doc,
            "doc_index": entry.sentence.doc_index,
            "text": _single_line(entry.sentence.text),
            "track_index": track.index,
            "audio_file": os.path.basename(track.source),
            "book_time": round(b_time, 3),
            "track_time": round(t_time, 3),
            "duration": round(max(0.0, entry.end - entry.start), 3),
            "confidence": round(entry.confidence, 4),
            "interpolated": bool(entry.interpolated),
            "drift": round(entry.drift, 3),
        }
        if include_words and entry.word_timings:
            row["w"] = [
                [
                    tw.text,
                    round(max(0.0, tw.start - track.offset + src_offset), 3),
                    round(max(0.0, tw.end - track.offset + src_offset), 3),
                ]
                for tw in entry.word_timings
            ]
        rows.append(row)
    return rows


def _sentence_book_runs(book_sent_idx: list[int], b1: int, b2: int) -> list[tuple[int, int, int]]:
    """Split a book token range into contiguous ``(sent_idx, sb1, sb2)`` slices."""
    runs: list[tuple[int, int, int]] = []
    cursor = b1
    while cursor < b2:
        owner = book_sent_idx[cursor]
        end = cursor + 1
        while end < b2 and book_sent_idx[end] == owner:
            end += 1
        runs.append((owner, cursor, end))
        cursor = end
    return runs


def _assign_asr_to_runs(
    runs: list[tuple[int, int, int]],
    timed_sorted: list[TimedSentence],
    narr_asr_words: list[Word],
    asr_word_idx: list[int],
    a1: int,
    a2: int,
) -> list[tuple[int, int]]:
    """Assign ASR token sub-ranges monotonically across sentences spanned by one hunk."""
    if len(runs) == 1:
        return [(a1, a2)]
    buckets: list[list[int]] = [[] for _ in runs]
    min_run = 0
    for a_pos in range(a1, a2):
        word = narr_asr_words[asr_word_idx[a_pos]]
        mid = (word.start + word.end) * 0.5
        best_run = min_run
        best_dist = float("inf")
        for r_idx in range(min_run, len(runs)):
            entry = timed_sorted[runs[r_idx][0]]
            if entry.start <= mid <= entry.end:
                dist = 0.0
            else:
                dist = min(abs(mid - entry.start), abs(mid - entry.end))
            if dist < best_dist:
                best_dist = dist
                best_run = r_idx
        buckets[best_run].append(a_pos)
        min_run = best_run
    return [(b[0], b[-1] + 1) if b else (a1, a1) for b in buckets]


def _emit_single_sentence_issue(
    *,
    sent_idx: int,
    sb1: int,
    sb2: int,
    sa1: int,
    sa2: int,
    timed_sorted: list[TimedSentence],
    sent_tok_spans: list[tuple[int, int]],
    book_tokens: list[str],
    book_word_idx: list[int],
    asr_tokens: list[str],
    asr_word_idx: list[int],
    narr_asr_words: list[Word],
    ordered_tracks: list[AudioTrack],
    track_by_index: dict[int, AudioTrack],
    doc_name,
    min_confidence: float,
) -> dict | None:
    """Build one omission, insertion, or substitution issue for a single sentence."""
    sb1, sb2, sa1, sa2 = _trim_compound_edges(book_tokens, asr_tokens, sb1, sb2, sa1, sa2)
    if sb1 == sb2 and sa1 == sa2:
        return None

    entry = timed_sorted[sent_idx]
    s_words = entry.sentence.words
    s_tok_start, s_tok_end = sent_tok_spans[sent_idx]
    s_tok_len = max(1, s_tok_end - s_tok_start)
    span_dur = max(0.0, entry.end - entry.start)

    issue_asr_words: list[Word] = []
    spoken_piece = ""
    if sa2 > sa1:
        w_first_idx = asr_word_idx[sa1]
        w_last_idx = asr_word_idx[sa2 - 1]
        issue_asr_words = narr_asr_words[w_first_idx : w_last_idx + 1]
        spoken_piece = " ".join(word.text for word in issue_asr_words)

    if sb2 > sb1:
        w_start = book_word_idx[sb1]
        w_end = book_word_idx[sb2 - 1] + 1
        book_piece = " ".join(s_words[w_start:w_end])
        ctx_before = " ".join(s_words[:w_start])
        ctx_after = " ".join(s_words[w_end:])
        ctx = _context_snippet(s_words, w_start, w_end)
    else:
        book_piece = ""
        ctx_before = ""
        ctx_after = entry.sentence.text
        ctx = entry.sentence.text

    if issue_asr_words:
        issue_time = issue_asr_words[0].start
        issue_dur = max(0.0, issue_asr_words[-1].end - issue_asr_words[0].start)
        track = _track_for(ordered_tracks, issue_time)
    else:
        frac_s = (sb1 - s_tok_start) / s_tok_len
        frac_e = (sb2 - s_tok_start) / s_tok_len
        issue_time = entry.start + span_dur * frac_s
        issue_dur = span_dur * (frac_e - frac_s)
        track = track_by_index.get(entry.track_index) or _track_for(ordered_tracks, issue_time)

    if sb2 > sb1 and sa2 > sa1:
        kind = "substitution"
    elif sb2 > sb1:
        kind = "omission"
    else:
        kind = "insertion"

    asr_conf = _mean_probability(issue_asr_words) if issue_asr_words else None
    low_asr = asr_conf is not None and asr_conf < min_confidence

    return _make_issue(
        kind=kind,
        document=doc_name(entry.sentence),
        sentence_id=entry.sentence.fragment_id,
        track=track,
        book_time=issue_time,
        duration=issue_dur,
        book_text=book_piece,
        spoken_text=spoken_piece,
        context=ctx,
        sentence_text=entry.sentence.text,
        context_before=ctx_before,
        context_after=ctx_after,
        asr_confidence=asr_conf,
        low_asr_confidence=low_asr,
    )


def _emit_insertion_issue(
    *,
    b_pos: int,
    a1: int,
    a2: int,
    timed_sorted: list[TimedSentence],
    book_sent_idx: list[int],
    book_word_idx: list[int],
    asr_word_idx: list[int],
    narr_asr_words: list[Word],
    ordered_tracks: list[AudioTrack],
    doc_name,
    min_confidence: float,
) -> dict:
    """Attach a pure insertion hunk to its owning sentence with inline word context."""
    w_first_idx = asr_word_idx[a1]
    w_last_idx = asr_word_idx[a2 - 1]
    issue_asr_words = narr_asr_words[w_first_idx : w_last_idx + 1]
    first_w, last_w = issue_asr_words[0], issue_asr_words[-1]
    spoken_piece = " ".join(word.text for word in issue_asr_words)
    mid = (first_w.start + first_w.end) * 0.5

    if not book_sent_idx or b_pos <= 0:
        owner_idx = 0
        entry = timed_sorted[owner_idx]
        ctx_before = ""
        ctx_after = entry.sentence.text
    elif b_pos >= len(book_sent_idx):
        owner_idx = len(timed_sorted) - 1
        entry = timed_sorted[owner_idx]
        ctx_before = entry.sentence.text
        ctx_after = ""
    elif book_sent_idx[b_pos - 1] == book_sent_idx[b_pos]:
        owner_idx = book_sent_idx[b_pos]
        entry = timed_sorted[owner_idx]
        split_at = book_word_idx[b_pos]
        ctx_before = " ".join(entry.sentence.words[:split_at])
        ctx_after = " ".join(entry.sentence.words[split_at:])
    else:
        prev_idx = book_sent_idx[b_pos - 1]
        next_idx = book_sent_idx[b_pos]
        prev_entry = timed_sorted[prev_idx]
        next_entry = timed_sorted[next_idx]
        if prev_entry.start <= mid <= prev_entry.end and mid < next_entry.start:
            owner_idx = prev_idx
            entry = prev_entry
            ctx_before = entry.sentence.text
            ctx_after = ""
        else:
            owner_idx = next_idx
            entry = next_entry
            ctx_before = ""
            ctx_after = entry.sentence.text

    track = _track_for(ordered_tracks, first_w.start)
    asr_conf = _mean_probability(issue_asr_words)
    low_asr = asr_conf is not None and asr_conf < min_confidence
    return _make_issue(
        kind="insertion",
        document=doc_name(entry.sentence),
        sentence_id=entry.sentence.fragment_id,
        track=track,
        book_time=first_w.start,
        duration=max(0.0, last_w.end - first_w.start),
        book_text="",
        spoken_text=spoken_piece,
        context=entry.sentence.text,
        sentence_text=entry.sentence.text,
        context_before=ctx_before,
        context_after=ctx_after,
        asr_confidence=asr_conf,
        low_asr_confidence=low_asr,
    )


def _map_asr_word_sentences(
    narr_asr_words: list[Word],
    pairs: list[tuple[int, int]],
    book_sent_idx: list[int],
    asr_word_idx: list[int],
    timed_sorted: list[TimedSentence],
) -> list[int]:
    """Resolve each narrated ASR word to its owning sentence index."""
    owners: list[int | None] = [None] * len(narr_asr_words)
    for b_idx, a_idx in pairs:
        w_idx = asr_word_idx[a_idx]
        if owners[w_idx] is None:
            owners[w_idx] = book_sent_idx[b_idx]

    sent_starts = [item.start for item in timed_sorted]
    last_known: int | None = None
    for idx, word in enumerate(narr_asr_words):
        if owners[idx] is not None:
            last_known = owners[idx]
            continue
        mid = (word.start + word.end) * 0.5
        pos = bisect.bisect_right(sent_starts, mid) - 1
        if 0 <= pos < len(timed_sorted) and timed_sorted[pos].start <= mid <= timed_sorted[pos].end:
            owners[idx] = pos
        elif last_known is not None:
            owners[idx] = last_known
        else:
            owners[idx] = max(0, min(pos + 1, len(timed_sorted) - 1))
    return [owner if owner is not None else 0 for owner in owners]


def analyze_narration(
    sentences: list[Sentence],
    asr_words: list[Word],
    result: AlignmentResult,
    tracks: list[AudioTrack],
    *,
    long_pause_seconds: float = 2.5,
    min_confidence: float = 0.75,
    doc_hrefs: dict[int, str] | None = None,
    language: str | None = None,
    granularity: str = "word",
) -> dict:
    """Compare aligned sentences and ASR words to classify narration discrepancies.

    Aligns the narrated book and ASR token streams globally to avoid sentence-boundary
    bucketing artifacts, suppresses compound/hyphenation spacing noise, tracks ASR word
    confidence against ``min_confidence``, and skips pauses after headings as well as
    cross-file and cross-chapter pauses.
    """
    resolved_granularity = str(granularity or "word").strip().lower()
    if resolved_granularity not in {"sentence", "word"}:
        raise InputError(
            f"unknown proofing granularity '{granularity}': expected 'sentence' or 'word'"
        )
    ordered_tracks = sorted(tracks, key=lambda item: (item.offset, item.index))
    track_by_index = {track.index: track for track in ordered_tracks}
    track_payload = [
        {
            "index": track.index,
            "audio_file": os.path.basename(track.source),
            "href": track.href,
            "source": track.source,
            "offset": round(track.offset, 3),
            "source_offset": round(track.source_offset, 3),
            "duration": round(track.duration, 3),
        }
        for track in ordered_tracks
    ]

    if not result.timed or not ordered_tracks:
        return {
            "version": 1,
            "granularity": resolved_granularity,
            "summary": {
                "total_issues": 0,
                "omission": 0,
                "insertion": 0,
                "substitution": 0,
                "long_pause": 0,
                "low_asr_confidence": 0,
                "sentences_checked": 0,
                "skipped_sentences": len(result.skipped),
                "long_pause_seconds": long_pause_seconds,
                "min_confidence": min_confidence,
            },
            "issues": [],
            "tracks": track_payload,
            "sentences": [],
        }

    timed_sorted = sorted(
        result.timed,
        key=lambda item: (item.start, item.end, item.sentence.doc_index, item.sentence.index),
    )
    narr_start = timed_sorted[0].start
    narr_end = max(item.end for item in timed_sorted)
    sorted_words = sorted(asr_words, key=lambda item: (item.start, item.end))
    narr_asr_words = [
        word
        for word in sorted_words
        if narr_start - 0.001 <= (word.start + word.end) * 0.5 <= narr_end + 0.001
    ]

    book_tokens: list[str] = []
    book_sent_idx: list[int] = []
    book_word_idx: list[int] = []
    sent_tok_spans: list[tuple[int, int]] = []
    for sent_idx, entry in enumerate(timed_sorted):
        tok_start = len(book_tokens)
        s_norm, s_orig = tokenize_words(entry.sentence.words, language=language)
        book_tokens.extend(s_norm)
        book_sent_idx.extend([sent_idx] * len(s_norm))
        book_word_idx.extend(s_orig)
        sent_tok_spans.append((tok_start, len(book_tokens)))

    asr_raw = [word.text for word in narr_asr_words]
    asr_tokens, asr_word_idx = tokenize_words(asr_raw, language=language)
    pairs, _ = align_tokens(book_tokens, asr_tokens)

    def doc_name(sentence: Sentence) -> str:
        if doc_hrefs and sentence.doc_index in doc_hrefs:
            return doc_hrefs[sentence.doc_index]
        return f"doc-{sentence.doc_index}"

    issues: list[dict] = []
    b_cur = 0
    a_cur = 0
    for b_match, a_match in (*pairs, (len(book_tokens), len(asr_tokens))):
        if b_match > b_cur or a_match > a_cur:
            b1, b2, a1, a2 = _trim_compound_edges(
                book_tokens, asr_tokens, b_cur, b_match, a_cur, a_match
            )
            if b1 == b2 and a2 > a1:
                issues.append(
                    _emit_insertion_issue(
                        b_pos=b1,
                        a1=a1,
                        a2=a2,
                        timed_sorted=timed_sorted,
                        book_sent_idx=book_sent_idx,
                        book_word_idx=book_word_idx,
                        asr_word_idx=asr_word_idx,
                        narr_asr_words=narr_asr_words,
                        ordered_tracks=ordered_tracks,
                        doc_name=doc_name,
                        min_confidence=min_confidence,
                    )
                )
            elif b2 > b1:
                runs = _sentence_book_runs(book_sent_idx, b1, b2)
                asr_slices = (
                    _assign_asr_to_runs(runs, timed_sorted, narr_asr_words, asr_word_idx, a1, a2)
                    if a2 > a1
                    else [(a1, a1)] * len(runs)
                )
                for (sent_idx, sb1, sb2), (sa1, sa2) in zip(runs, asr_slices, strict=True):
                    issue = _emit_single_sentence_issue(
                        sent_idx=sent_idx,
                        sb1=sb1,
                        sb2=sb2,
                        sa1=sa1,
                        sa2=sa2,
                        timed_sorted=timed_sorted,
                        sent_tok_spans=sent_tok_spans,
                        book_tokens=book_tokens,
                        book_word_idx=book_word_idx,
                        asr_tokens=asr_tokens,
                        asr_word_idx=asr_word_idx,
                        narr_asr_words=narr_asr_words,
                        ordered_tracks=ordered_tracks,
                        track_by_index=track_by_index,
                        doc_name=doc_name,
                        min_confidence=min_confidence,
                    )
                    if issue is not None:
                        issues.append(issue)
        b_cur = b_match + 1
        a_cur = a_match + 1

    word_owners = _map_asr_word_sentences(
        narr_asr_words, pairs, book_sent_idx, asr_word_idx, timed_sorted
    )
    for idx, (prev_w, next_w) in enumerate(pairwise(narr_asr_words)):
        gap = next_w.start - prev_w.end
        if gap < long_pause_seconds:
            continue
        prev_owner = timed_sorted[word_owners[idx]]
        next_owner = timed_sorted[word_owners[idx + 1]]
        if prev_owner.sentence.doc_index != next_owner.sentence.doc_index:
            continue
        if getattr(prev_owner.sentence, "is_heading", False):
            continue
        prev_track = _track_for(ordered_tracks, prev_w.end)
        next_track = _track_for(ordered_tracks, next_w.start)
        if _track_source_key(prev_track) != _track_source_key(next_track):
            continue
        win_start = max(0, idx - 7)
        win_end = min(len(narr_asr_words), idx + 9)
        before_words = " ".join(w.text for w in narr_asr_words[win_start : idx + 1])
        after_words = " ".join(w.text for w in narr_asr_words[idx + 1 : win_end])
        ctx_before = ("... " if win_start > 0 else "") + before_words
        ctx_after = after_words + (" ..." if win_end < len(narr_asr_words) else "")
        issues.append(
            _make_issue(
                kind="long_pause",
                document=doc_name(prev_owner.sentence),
                sentence_id=prev_owner.sentence.fragment_id,
                track=prev_track,
                book_time=prev_w.end,
                duration=gap,
                book_text="",
                spoken_text="",
                context=f"{ctx_before} [pause {gap:.2f}s] {ctx_after}",
                sentence_text=prev_owner.sentence.text,
                context_before=ctx_before,
                context_after=ctx_after,
            )
        )

    _assign_issue_ids(issues, prefix="P")
    counts = Counter(issue["kind"] for issue in issues)
    low_asr_count = sum(1 for issue in issues if issue.get("low_asr_confidence"))
    return {
        "version": 1,
        "granularity": resolved_granularity,
        "summary": {
            "total_issues": len(issues),
            "omission": counts.get("omission", 0),
            "insertion": counts.get("insertion", 0),
            "substitution": counts.get("substitution", 0),
            "long_pause": counts.get("long_pause", 0),
            "low_asr_confidence": low_asr_count,
            "sentences_checked": len(timed_sorted),
            "skipped_sentences": len(result.skipped),
            "long_pause_seconds": long_pause_seconds,
            "min_confidence": min_confidence,
        },
        "issues": issues,
        "tracks": track_payload,
        "sentences": _collect_readalong_sentences(
            result, ordered_tracks, doc_hrefs, granularity=resolved_granularity
        ),
    }


def _format_asr_conf_label(issue: dict) -> str:
    conf = issue.get("asr_confidence")
    low = bool(issue.get("low_asr_confidence"))
    if conf is None and not low:
        return ""
    pct = f"{float(conf):.0%}" if conf is not None else ""
    if low:
        return f"{pct} (Low ASR conf.)".strip()
    return pct


def _filter_export_issues(
    analysis: dict, *, include_low_confidence: bool = False
) -> tuple[list[dict], int]:
    """Return exportable issues and how many low-ASR-confidence issues were filtered out."""
    all_issues = list(analysis.get("issues", []))
    if include_low_confidence:
        return all_issues, 0
    filtered = [issue for issue in all_issues if not issue.get("low_asr_confidence")]
    return filtered, len(all_issues) - len(filtered)


def export_pickups_markdown(
    analysis: dict, *, include_low_confidence: bool = False
) -> str:
    """Format narrator pickup issues as a readable Markdown table."""
    summary = analysis.get("summary", {})
    all_issues = list(analysis.get("issues", []))
    issues, excluded_low_asr = _filter_export_issues(
        analysis, include_low_confidence=include_low_confidence
    )
    low_asr_count = int(
        summary.get(
            "low_asr_confidence",
            sum(1 for issue in all_issues if issue.get("low_asr_confidence")),
        )
        or 0
    )
    if excluded_low_asr > 0:
        counts = Counter(issue.get("kind") for issue in issues)
        guess_noun = (
            "low-confidence ASR guess"
            if excluded_low_asr == 1
            else "low-confidence ASR guesses"
        )
        total_line = (
            f"- Total issues: **{len(issues)}** "
            f"({excluded_low_asr} {guess_noun} filtered out)"
        )
        omissions = counts.get("omission", 0)
        substitutions = counts.get("substitution", 0)
        insertions = counts.get("insertion", 0)
        long_pauses = counts.get("long_pause", 0)
        low_asr_line = f"- Low ASR confidence: {low_asr_count} ({excluded_low_asr} filtered out)"
    else:
        total_line = f"- Total issues: **{summary.get('total_issues', len(issues))}**"
        omissions = summary.get("omission", 0)
        substitutions = summary.get("substitution", 0)
        insertions = summary.get("insertion", 0)
        long_pauses = summary.get("long_pause", 0)
        low_asr_line = f"- Low ASR confidence: {low_asr_count}"

    lines = [
        "# Audiobook Pickup List",
        "",
        total_line,
        f"- Omissions: {omissions}",
        f"- Substitutions: {substitutions}",
        f"- Insertions: {insertions}",
        f"- Long pauses: {long_pauses}",
        low_asr_line,
        "",
    ]
    if not issues:
        if excluded_low_asr > 0:
            guess_noun = (
                "low-confidence ASR guess"
                if excluded_low_asr == 1
                else "low-confidence ASR guesses"
            )
            lines.append(
                f"No high-confidence narration discrepancies detected "
                f"({excluded_low_asr} {guess_noun} filtered out)."
            )
        else:
            lines.append("No narration discrepancies detected.")
        return "\n".join(lines) + "\n"

    lines.extend(
        [
            "| ID | Kind | Audio | Track Time | Book Time | Duration | Location "
            "| Book | Spoken | ASR Conf |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
    )
    for issue in issues:
        location = f"{issue.get('document', '')}#{issue.get('sentence_id', '')}"
        asr_label = _format_asr_conf_label(issue)
        lines.append(
            "| {id} | {kind} | {audio} | {tt} | {bt} | {dur:.2f}s | {loc} "
            "| {book} | {spoken} | {asr} |".format(
                id=_single_line(issue.get("id", "")).replace("|", "\\|"),
                kind=_single_line(issue.get("kind", "")).replace("|", "\\|"),
                audio=_single_line(issue.get("audio_file", "")).replace("|", "\\|"),
                tt=format_clock(float(issue.get("track_time", 0.0))),
                bt=format_clock(float(issue.get("book_time", 0.0))),
                dur=float(issue.get("duration", 0.0)),
                loc=_single_line(location).replace("|", "\\|"),
                book=_single_line(issue.get("book_text", "")).replace("|", "\\|"),
                spoken=_single_line(issue.get("spoken_text", "")).replace("|", "\\|"),
                asr=_single_line(asr_label).replace("|", "\\|"),
            )
        )
    return "\n".join(lines) + "\n"


def export_pickups_csv(
    analysis: dict, *, include_low_confidence: bool = False
) -> str:
    """Format narrator pickup issues as RFC 4180 CSV."""
    issues, _ = _filter_export_issues(
        analysis, include_low_confidence=include_low_confidence
    )
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    fields = [
        "id",
        "kind",
        "document",
        "sentence_id",
        "track_index",
        "audio_file",
        "book_time",
        "track_time",
        "duration",
        "book_text",
        "spoken_text",
        "context",
        "asr_confidence",
        "low_asr_confidence",
    ]
    writer.writerow(fields)
    for issue in issues:
        row = []
        for field in fields:
            if field == "asr_confidence":
                val = issue.get("asr_confidence")
                row.append("" if val is None else f"{float(val):.4f}")
            elif field == "low_asr_confidence":
                row.append("Low ASR conf." if issue.get("low_asr_confidence") else "")
            else:
                row.append(issue.get(field, ""))
        writer.writerow(row)
    return buffer.getvalue()


def _normalize_daw(daw: str) -> str:
    key = daw.strip().lower()
    if key not in SUPPORTED_DAWS:
        raise InputError(
            f"unsupported DAW marker format {daw!r}; expected one of {', '.join(SUPPORTED_DAWS)}"
        )
    return key


def _marker_name(issue: dict) -> str:
    label = _KIND_LABELS.get(issue.get("kind", ""), issue.get("kind", "issue"))
    snippet = issue.get("book_text") or issue.get("spoken_text") or issue.get("context", "")
    short = _excerpt(snippet, limit=48)
    head = f"{issue.get('id', '')} {label}".strip()
    return f"{head}: {short}" if short else head


def _marker_description(issue: dict) -> str:
    parts = [
        f"{issue.get('audio_file', '')} @ {format_clock(float(issue.get('track_time', 0.0)))}",
        f"{issue.get('document', '')}#{issue.get('sentence_id', '')}",
    ]
    if issue.get("book_text"):
        parts.append(f"book: {_excerpt(issue['book_text'], 60)}")
    if issue.get("spoken_text"):
        parts.append(f"asr: {_excerpt(issue['spoken_text'], 60)}")
    if issue.get("low_asr_confidence"):
        parts.append("Low ASR conf.")
    return " | ".join(part for part in parts if part)


def export_daw_markers(
    analysis: dict, *, daw: str = "reaper", include_low_confidence: bool = False
) -> str:
    """Export pickup issues as Reaper CSV, Adobe Audition TSV, or Pro Tools marker text.

    Marker start/end positions use ``book_time`` for full-book DAW timelines, while marker
    comments include the per-file ``track_time`` (including ``source_offset`` on split tracks).
    """
    key = _normalize_daw(daw)
    issues, _ = _filter_export_issues(
        analysis, include_low_confidence=include_low_confidence
    )

    if key == "reaper":
        buffer = io.StringIO()
        writer = csv.writer(buffer, lineterminator="\n")
        writer.writerow(["#", "Name", "Start", "End", "Length", "Color"])
        for index, issue in enumerate(issues, start=1):
            start = float(issue.get("book_time", 0.0))
            duration = max(0.0, float(issue.get("duration", 0.0)))
            prefix = "R" if duration > 0 else "M"
            color = _KIND_COLORS.get(issue.get("kind", ""), "64748B")
            writer.writerow(
                [
                    f"{prefix}{index}",
                    _marker_name(issue),
                    format_clock(start),
                    format_clock(start + duration),
                    format_clock(duration),
                    color,
                ]
            )
        return buffer.getvalue()

    if key == "audition":
        lines = ["Name\tStart\tDuration\tTime Format\tType\tDescription"]
        for issue in issues:
            start = float(issue.get("book_time", 0.0))
            duration = max(0.0, float(issue.get("duration", 0.0)))
            marker_type = "Range" if duration > 0 else "Cue"
            name = _single_line(_marker_name(issue))
            desc = _single_line(_marker_description(issue))
            lines.append(
                f"{name}\t{format_clock(start)}\t{format_clock(duration)}\tdecimal\t"
                f"{marker_type}\t{desc}"
            )
        return "\n".join(lines) + "\n"

    # Pro Tools tab-delimited markers listing text export (48 kHz sample reference).
    sample_rate = 48000
    lines = [
        "SESSION NAME:\treadalign-proofing",
        f"SAMPLE RATE:\t{sample_rate:.6f}",
        "TIMECODE FORMAT:\t30 Drop",
        "# OF AUDIO TRACKS:\t1",
        "# OF AUDIO CLIPS:\t0",
        "# OF AUDIO FILES:\t0",
        "",
        "M A R K E R S  L I S T I N G",
        "#\tLOCATION\tTIME REFERENCE\tUNITS\tNAME\tCOMMENTS",
    ]
    for index, issue in enumerate(issues, start=1):
        start = float(issue.get("book_time", 0.0))
        ref_samples = round(start * sample_rate)
        name = _single_line(_marker_name(issue))
        comments = _single_line(_marker_description(issue))
        lines.append(
            f"{index}\t{format_clock(start)}\t{ref_samples}\tSamples\t{name}\t{comments}"
        )
    return "\n".join(lines) + "\n"


def _collect_report_issues(
    package: EpubPackage,
    result: AlignmentResult,
    tracks: list[AudioTrack],
    asr_words: list[Word],
    report: dict,
    *,
    drift_threshold: float,
) -> list[dict]:
    ordered_tracks = sorted(tracks, key=lambda item: (item.offset, item.index))
    track_by_index = {track.index: track for track in ordered_tracks}
    doc_hrefs = {idx: doc.href for idx, doc in enumerate(package.docs)}
    sorted_words = sorted(asr_words, key=lambda item: (item.start, item.end))
    starts = [word.start for word in sorted_words]
    issues: list[dict] = []

    for entry in result.timed:
        flags: list[str] = []
        if entry.drift > drift_threshold:
            flags.append("drift")
        if entry.interpolated:
            flags.append("interpolated")
        if not entry.interpolated and entry.confidence < CONFIDENT:
            flags.append("low_confidence")
        if not flags:
            continue
        track = track_by_index.get(entry.track_index) or _track_for(
            ordered_tracks, entry.start
        )
        spoken = " ".join(
            word.text for word in _words_in_span(sorted_words, starts, entry.start, entry.end)
        )
        item = _make_issue(
            kind=flags[0],
            document=doc_hrefs.get(entry.sentence.doc_index, f"doc-{entry.sentence.doc_index}"),
            sentence_id=entry.sentence.fragment_id,
            track=track,
            book_time=entry.start,
            duration=max(0.0, entry.end - entry.start),
            book_text=entry.sentence.text,
            spoken_text=spoken,
            context=entry.sentence.text,
            sentence_text=entry.sentence.text,
        )
        item["flags"] = flags
        item["drift"] = round(entry.drift, 3)
        item["confidence"] = round(entry.confidence, 4)
        issues.append(item)

    regions = report.get("unaligned_regions") or result.unaligned_regions or []
    for region in regions:
        audio_range = region.get("audio_seconds") or [0.0, 0.0]
        start = float(audio_range[0]) if audio_range else 0.0
        end = float(audio_range[1]) if len(audio_range) > 1 else start
        track = _track_for(ordered_tracks, start)
        spoken = " ".join(word.text for word in _words_in_span(sorted_words, starts, start, end))
        item = _make_issue(
            kind="unaligned",
            document="",
            sentence_id="",
            track=track,
            book_time=start,
            duration=max(0.0, end - start),
            book_text=str(region.get("excerpt", "")),
            spoken_text=spoken,
            context=str(region.get("excerpt", "")),
        )
        item["flags"] = ["unaligned"]
        issues.append(item)

    return _assign_issue_ids(issues, prefix="F")


_BOOYAKA_EMBLEM_SVG = (
    '<svg class="brand-mark" width="16" height="16" viewBox="0 0 16 16" fill="none" '
    'aria-hidden="true">'
    '<rect x="0.75" y="0.75" width="14.5" height="14.5" rx="2" stroke="currentColor" '
    'stroke-width="1.25"/>'
    '<rect x="3" y="3" width="5.5" height="5.5" rx="0.75" fill="var(--accent)"/>'
    '<line x1="10.25" y1="3.5" x2="13" y2="3.5" stroke="currentColor" stroke-width="1.25" '
    'stroke-linecap="square"/>'
    '<line x1="10.25" y1="6.5" x2="13" y2="6.5" stroke="currentColor" stroke-width="1.25" '
    'stroke-linecap="square"/>'
    '<line x1="3" y1="11.5" x2="13" y2="11.5" stroke="currentColor" stroke-width="1.25" '
    'stroke-linecap="square"/>'
    "</svg>"
)

_CSS = """
:root {
  color-scheme: light;
  --bg: #f8f8f9;
  --surface: #ffffff;
  --surface-2: #ffffff;
  --surface-subtle: #f1f1f3;
  --surface-hover: #e8e8ec;
  --border: rgba(15, 15, 20, 0.08);
  --border-strong: rgba(15, 15, 20, 0.16);
  --ink: #111113;
  --ink-2: #52525b;
  --ink-3: #71717a;
  --accent: #d94e2a;
  --accent-hover: #c2411f;
  --accent-soft: rgba(217, 78, 42, 0.10);
  --accent-ink: #9f3216;
  --on-accent: #ffffff;
  --forest: #15803d;
  --forest-soft: rgba(21, 128, 61, 0.10);
  --forest-ink: #14532d;
  --ochre: #b45309;
  --ochre-soft: rgba(180, 83, 9, 0.11);
  --ochre-ink: #78350f;
  --crimson: #dc2626;
  --crimson-soft: rgba(220, 38, 38, 0.10);
  --crimson-ink: #991b1b;
  --steel: #0369a1;
  --steel-soft: rgba(3, 105, 161, 0.10);
  --steel-ink: #0c4a6e;
  --pause: #52525b;
  --pause-soft: #f1f1f3;
  --pause-ink: #27272a;
  --switch-off: #d4d4d8;
  --switch-thumb: #ffffff;
  --scrim: rgba(15, 15, 20, 0.34);
  --shadow-sm: 0 1px 2px rgba(15, 15, 20, 0.05);
  --shadow-md: 0 10px 28px rgba(15, 15, 20, 0.10);
  --shadow-bar: 0 -1px 0 rgba(15, 15, 20, 0.06), 0 -6px 20px rgba(15, 15, 20, 0.04);
  --radius-sm: 6px;
  --radius: 10px;
  --radius-lg: 12px;
  --font-ui: system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
  --font-prose: ui-serif, Georgia, "Iowan Old Style", Cambria, serif;
  --font-mono: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  accent-color: var(--accent);
}
@media (prefers-color-scheme: dark) {
  :root:not([data-theme="light"]) {
    color-scheme: dark;
    --bg: #0c0c0d;
    --surface: #131315;
    --surface-2: #1a1a1d;
    --surface-subtle: #1f1f23;
    --surface-hover: #27272c;
    --border: rgba(255, 255, 255, 0.08);
    --border-strong: rgba(255, 255, 255, 0.15);
    --ink: #f4f4f6;
    --ink-2: #a1a1aa;
    --ink-3: #7c7c86;
    --accent: #f06a43;
    --accent-hover: #f5805d;
    --accent-soft: rgba(240, 106, 67, 0.14);
    --accent-ink: #ffb39b;
    --on-accent: #0c0c0d;
    --forest: #34d399;
    --forest-soft: rgba(52, 211, 153, 0.13);
    --forest-ink: #a7f3d0;
    --ochre: #fbbf24;
    --ochre-soft: rgba(251, 191, 36, 0.14);
    --ochre-ink: #fde68a;
    --crimson: #f87171;
    --crimson-soft: rgba(248, 113, 113, 0.14);
    --crimson-ink: #fecaca;
    --steel: #60a5fa;
    --steel-soft: rgba(96, 165, 250, 0.14);
    --steel-ink: #bfdbfe;
    --pause: #a1a1aa;
    --pause-soft: #1f1f23;
    --pause-ink: #d4d4d8;
    --switch-off: #323238;
    --switch-thumb: #f4f4f6;
    --scrim: rgba(0, 0, 0, 0.56);
    --shadow-sm: 0 1px 2px rgba(0, 0, 0, 0.35), 0 1px 0 rgba(255, 255, 255, 0.04) inset;
    --shadow-md: 0 12px 32px rgba(0, 0, 0, 0.50);
    --shadow-bar: 0 -1px 0 rgba(255, 255, 255, 0.06), 0 -8px 24px rgba(0, 0, 0, 0.38);
  }
}
html[data-theme="dark"] {
  color-scheme: dark;
  --bg: #0c0c0d;
  --surface: #131315;
  --surface-2: #1a1a1d;
  --surface-subtle: #1f1f23;
  --surface-hover: #27272c;
  --border: rgba(255, 255, 255, 0.08);
  --border-strong: rgba(255, 255, 255, 0.15);
  --ink: #f4f4f6;
  --ink-2: #a1a1aa;
  --ink-3: #7c7c86;
  --accent: #f06a43;
  --accent-hover: #f5805d;
  --accent-soft: rgba(240, 106, 67, 0.14);
  --accent-ink: #ffb39b;
  --on-accent: #0c0c0d;
  --forest: #34d399;
  --forest-soft: rgba(52, 211, 153, 0.13);
  --forest-ink: #a7f3d0;
  --ochre: #fbbf24;
  --ochre-soft: rgba(251, 191, 36, 0.14);
  --ochre-ink: #fde68a;
  --crimson: #f87171;
  --crimson-soft: rgba(248, 113, 113, 0.14);
  --crimson-ink: #fecaca;
  --steel: #60a5fa;
  --steel-soft: rgba(96, 165, 250, 0.14);
  --steel-ink: #bfdbfe;
  --pause: #a1a1aa;
  --pause-soft: #1f1f23;
  --pause-ink: #d4d4d8;
  --switch-off: #323238;
  --switch-thumb: #f4f4f6;
  --scrim: rgba(0, 0, 0, 0.56);
  --shadow-sm: 0 1px 2px rgba(0, 0, 0, 0.35), 0 1px 0 rgba(255, 255, 255, 0.04) inset;
  --shadow-md: 0 12px 32px rgba(0, 0, 0, 0.50);
  --shadow-bar: 0 -1px 0 rgba(255, 255, 255, 0.06), 0 -8px 24px rgba(0, 0, 0, 0.38);
}
* { box-sizing: border-box; }
html {
  scroll-padding-top: 112px;
  scroll-padding-bottom: 84px;
}
html, body { margin: 0; padding: 0; }
body {
  font: 13.5px/1.45 var(--font-ui);
  background: var(--bg);
  color: var(--ink);
  padding-bottom: 92px;
  -webkit-font-smoothing: antialiased;
}
button, input, select { font: inherit; color: inherit; }
:focus-visible {
  outline: 2px solid var(--accent);
  outline-offset: 1px;
}
.studio-header {
  position: sticky;
  top: 0;
  z-index: 30;
  background: var(--surface);
  border-bottom: 1px solid var(--border);
  box-shadow: var(--shadow-sm);
}
.header-inner {
  max-width: 1120px;
  margin: 0 auto;
  padding: 11px 18px 0;
}
.header-row {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  flex-wrap: wrap;
  padding-bottom: 10px;
}
.title-group { min-width: 0; }
.brand-row {
  display: flex;
  align-items: center;
  gap: 9px;
  flex-wrap: wrap;
}
.brand-mark {
  display: block;
  width: 16px;
  height: 16px;
  color: var(--ink);
  flex-shrink: 0;
}
.title-group h1 {
  margin: 0;
  font-size: 1.02rem;
  font-weight: 650;
  letter-spacing: -0.015em;
  line-height: 1.25;
}
.brand-ver {
  font-family: var(--font-mono);
  font-variant-numeric: tabular-nums;
  font-size: 0.72rem;
  color: var(--ink-3);
  padding: 1px 6px;
  border: 1px solid var(--border);
  border-radius: var(--radius-sm);
  background: var(--surface-subtle);
}
.pill {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  padding: 2px 7px;
  border-radius: var(--radius-sm);
  font-family: var(--font-mono);
  font-variant-numeric: tabular-nums;
  font-size: 0.72rem;
  font-weight: 600;
  border: 1px solid var(--border);
  background: var(--surface-subtle);
  color: var(--ink-2);
}
.pill-ok {
  background: var(--forest-soft);
  color: var(--forest-ink);
  border-color: var(--border);
}
.pill-warn {
  background: var(--ochre-soft);
  color: var(--ochre-ink);
  border-color: var(--border);
}
.pill-dot {
  width: 6px;
  height: 6px;
  border-radius: 50%;
  background: currentColor;
  flex-shrink: 0;
}
.generated-meta {
  margin-top: 2px;
  font-size: 0.74rem;
  color: var(--ink-3);
  font-family: var(--font-mono);
  font-variant-numeric: tabular-nums;
}
.header-controls {
  display: flex;
  align-items: center;
  gap: 6px;
  flex-wrap: wrap;
}
.seg-tabs {
  display: inline-flex;
  border: 1px solid var(--border);
  border-radius: var(--radius);
  background: var(--surface-subtle);
  padding: 2px;
  gap: 2px;
}
.seg-tab {
  border: 1px solid transparent;
  background: transparent;
  color: var(--ink-2);
  padding: 4px 10px;
  border-radius: calc(var(--radius-sm) - 1px);
  font-size: 0.8rem;
  font-weight: 600;
  cursor: pointer;
  transition: background 0.12s ease, color 0.12s ease, border-color 0.12s ease;
}
.seg-tab:hover { color: var(--ink); }
.seg-tab.active {
  background: var(--surface-2);
  color: var(--ink);
  border-color: var(--border-strong);
  box-shadow: var(--shadow-sm);
}
.hdr-btn {
  border: 1px solid var(--border);
  background: var(--surface-2);
  color: var(--ink);
  border-radius: var(--radius-sm);
  padding: 4px 10px;
  font-size: 0.8rem;
  font-weight: 500;
  cursor: pointer;
  display: inline-flex;
  align-items: center;
  gap: 6px;
  transition: background 0.12s ease, border-color 0.12s ease;
}
.hdr-btn:hover:not(:disabled) {
  background: var(--surface-subtle);
  border-color: var(--border-strong);
}
.hdr-btn:disabled {
  background: var(--surface-subtle);
  color: var(--ink-3);
  border-color: var(--border);
  opacity: 1;
  cursor: not-allowed;
}
.count-pill {
  font-family: var(--font-mono);
  font-variant-numeric: tabular-nums;
  font-size: 0.73rem;
  padding: 1px 5px;
  border-radius: var(--radius-sm);
  background: var(--accent-soft);
  color: var(--accent-ink);
  font-weight: 600;
}
.export-wrap { position: relative; }
.export-menu {
  position: absolute;
  right: 0;
  top: calc(100% + 5px);
  min-width: 230px;
  background: var(--surface-2);
  border: 1px solid var(--border-strong);
  border-radius: var(--radius);
  box-shadow: var(--shadow-md);
  padding: 5px;
  z-index: 40;
}
.export-item {
  width: 100%;
  text-align: left;
  border: 0;
  background: transparent;
  padding: 6px 9px;
  border-radius: var(--radius-sm);
  cursor: pointer;
  display: flex;
  justify-content: space-between;
  align-items: center;
  font-size: 0.81rem;
}
.export-item:hover:not(:disabled) { background: var(--surface-subtle); }
.export-item:disabled { color: var(--ink-3); opacity: 1; cursor: not-allowed; }
.export-ext {
  font-family: var(--font-mono);
  font-size: 0.72rem;
  color: var(--ink-3);
}
.metric-bar {
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 6px 0;
  padding: 8px 0 9px;
  border-top: 1px solid var(--border);
  font-family: var(--font-mono);
  font-variant-numeric: tabular-nums;
  font-size: 0.78rem;
  color: var(--ink-2);
}
.metric-seg {
  display: inline-flex;
  align-items: baseline;
  gap: 6px;
  padding-right: 14px;
  white-space: nowrap;
}
.metric-seg + .metric-seg {
  padding-left: 14px;
  border-left: 1px solid var(--border);
}
.metric-k {
  font-size: 10.5px;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  color: var(--ink-3);
  font-weight: 600;
}
.metric-v {
  color: var(--ink);
  font-family: var(--font-mono);
  font-variant-numeric: tabular-nums;
  font-weight: 650;
}
.metric-sub {
  font-size: 0.73rem;
  color: var(--ink-3);
}
.metric-ok { color: var(--forest); }
.metric-warn { color: var(--crimson); }
.mini-meter {
  display: inline-block;
  width: 44px;
  height: 4px;
  border-radius: 999px;
  background: var(--surface-subtle);
  border: 1px solid var(--border);
  overflow: hidden;
  align-self: center;
}
.mini-meter-fill {
  display: block;
  height: 100%;
  border-radius: 999px;
  background: var(--forest);
}
.mini-meter-fill.is-warn { background: var(--ochre); }
.workspace {
  max-width: 1120px;
  margin: 0 auto;
  padding: 16px 18px 28px;
}
.toolbar {
  display: flex;
  align-items: center;
  gap: 8px;
  flex-wrap: wrap;
  margin-bottom: 12px;
}
.toolbar-stacked {
  flex-direction: column;
  align-items: stretch;
  gap: 8px;
}
.toolbar-row {
  display: flex;
  align-items: center;
  gap: 8px;
  flex-wrap: wrap;
}
.toolbar-row .filter-group { min-width: 0; }
.filter-group {
  display: flex;
  align-items: center;
  gap: 5px;
  flex-wrap: wrap;
}
.filter-btn, .triage-btn {
  border: 1px solid var(--border);
  background: var(--surface);
  color: var(--ink-2);
  border-radius: var(--radius-sm);
  padding: 4px 9px;
  font-size: 0.79rem;
  font-weight: 500;
  cursor: pointer;
}
.filter-btn:hover, .triage-btn:hover {
  border-color: var(--border-strong);
  color: var(--ink);
}
.filter-btn.active, .triage-btn.active {
  background: var(--accent);
  color: var(--on-accent);
  border-color: var(--accent);
}
.toggle-chip {
  display: inline-flex;
  align-items: center;
  gap: 7px;
  font-size: 0.79rem;
  color: var(--ink-2);
  padding: 3px 9px 3px 7px;
  border: 1px solid var(--border);
  border-radius: var(--radius-sm);
  background: var(--surface);
  cursor: pointer;
  user-select: none;
}
.toggle-chip:hover { border-color: var(--border-strong); color: var(--ink); }
.sw-wrap {
  position: relative;
  display: inline-flex;
  align-items: center;
  flex-shrink: 0;
}
.sw-input {
  position: absolute;
  opacity: 0;
  width: 28px;
  height: 16px;
  margin: 0;
  cursor: pointer;
}
.sw-track {
  width: 28px;
  height: 16px;
  border-radius: 999px;
  background: var(--switch-off);
  border: 1px solid var(--border-strong);
  position: relative;
  transition: background 0.14s ease, border-color 0.14s ease;
}
.sw-thumb {
  position: absolute;
  top: 1px;
  left: 1px;
  width: 12px;
  height: 12px;
  border-radius: 50%;
  background: var(--switch-thumb);
  transition: transform 0.14s cubic-bezier(0.2, 0.8, 0.2, 1);
}
.sw-input:checked + .sw-track {
  background: var(--accent);
  border-color: var(--accent);
}
.sw-input:checked + .sw-track .sw-thumb {
  transform: translateX(12px);
}
.sw-input:focus-visible + .sw-track {
  outline: 2px solid var(--accent);
  outline-offset: 2px;
}
.select-wrap {
  position: relative;
  display: inline-flex;
  align-items: center;
}
.select-chevron {
  position: absolute;
  right: 8px;
  width: 12px;
  height: 12px;
  color: var(--ink-3);
  pointer-events: none;
}
.doc-select, .rate-select, .track-select {
  appearance: none;
  -webkit-appearance: none;
  border: 1px solid var(--border-strong);
  background: var(--surface-2);
  color: var(--ink);
  border-radius: var(--radius-sm);
  padding: 4px 26px 4px 9px;
  font-size: 0.79rem;
  cursor: pointer;
  transition: border-color 0.12s ease, background 0.12s ease;
}
.doc-select:hover, .rate-select:hover, .track-select:hover {
  background: var(--surface-subtle);
}
.search {
  margin-left: auto;
  flex: 0 1 240px;
  border: 1px solid var(--border-strong);
  background: var(--surface-2);
  color: var(--ink);
  border-radius: var(--radius-sm);
  padding: 5px 10px;
  min-width: 180px;
  font-size: 0.81rem;
}
.search:focus, .issue-note:focus {
  outline: 2px solid var(--accent);
  outline-offset: -1px;
}
.issue-list {
  border: 1px solid var(--border);
  border-radius: var(--radius);
  background: var(--surface-2);
  box-shadow: var(--shadow-sm);
  overflow: hidden;
}
.issue {
  display: grid;
  grid-template-columns: 146px minmax(0, 1fr) auto;
  gap: 12px;
  align-items: start;
  padding: 12px 15px;
  border-bottom: 1px solid var(--border);
  border-left: 3px solid var(--border-strong);
  scroll-margin-top: 112px;
  transition: opacity 0.12s ease, background 0.12s ease;
}
.issue:last-child { border-bottom: 0; }
.issue:hover:not(.selected):not([data-triage="pickup"]) { background: var(--surface-subtle); }
.issue[data-kind="omission"], .issue[data-kind="unaligned"] { border-left-color: var(--crimson); }
.issue[data-kind="insertion"] { border-left-color: var(--forest); }
.issue[data-kind="substitution"], .issue[data-kind="drift"], .issue[data-kind="low_confidence"] {
  border-left-color: var(--ochre);
}
.issue[data-kind="interpolated"] { border-left-color: var(--steel); }
.issue[data-kind="long_pause"] { border-left-color: var(--pause); }
.issue.selected {
  background: var(--surface-subtle);
  outline: 1px solid var(--accent);
  outline-offset: -1px;
}
.issue[data-triage="pickup"] {
  background: var(--accent-soft);
}
.issue[data-triage="dismissed"] {
  opacity: 0.5;
}
.issue-left {
  display: flex;
  flex-direction: column;
  gap: 5px;
}
.seek-btn {
  border: 1px solid var(--border);
  background: var(--surface);
  color: var(--accent-ink);
  border-radius: var(--radius-sm);
  padding: 3px 8px;
  font-family: var(--font-mono);
  font-variant-numeric: tabular-nums;
  font-size: 0.77rem;
  font-weight: 600;
  cursor: pointer;
  text-align: left;
  white-space: nowrap;
}
.seek-btn:hover { background: var(--accent-soft); border-color: var(--accent); }
.issue-id-row {
  display: flex;
  align-items: center;
  gap: 6px;
  flex-wrap: wrap;
}
.issue-id {
  font-family: var(--font-mono);
  font-variant-numeric: tabular-nums;
  font-size: 0.73rem;
  color: var(--ink-3);
}
.micro-kind {
  font-family: var(--font-mono);
  font-variant-numeric: tabular-nums;
  font-size: 0.67rem;
  font-weight: 700;
  letter-spacing: 0.05em;
  text-transform: uppercase;
  padding: 1px 5px;
  border-radius: var(--radius-sm);
}
.micro-omission, .micro-unaligned { background: var(--crimson-soft); color: var(--crimson-ink); }
.micro-insertion { background: var(--forest-soft); color: var(--forest-ink); }
.micro-substitution, .micro-drift, .micro-low_confidence {
  background: var(--ochre-soft);
  color: var(--ochre-ink);
}
.micro-interpolated { background: var(--steel-soft); color: var(--steel-ink); }
.micro-long_pause { background: var(--pause-soft); color: var(--pause-ink); }
.issue-center { min-width: 0; }
.issue-prose {
  font: 16px/1.65 var(--font-prose);
  font-kerning: normal;
  max-width: 68ch;
  color: var(--ink);
  word-wrap: break-word;
}
.prose-ctx { color: var(--ink-2); }
.diff-del {
  background: var(--crimson-soft);
  color: var(--crimson-ink);
  text-decoration: line-through;
  padding: 1px 4px;
  border-radius: 3px;
}
.diff-ins {
  background: var(--forest-soft);
  color: var(--forest-ink);
  text-decoration: none;
  padding: 1px 4px;
  border-radius: 3px;
  border-bottom: 1.5px solid var(--forest);
}
.pause-chip {
  display: inline-block;
  font-family: var(--font-mono);
  font-variant-numeric: tabular-nums;
  font-size: 0.75rem;
  font-weight: 600;
  background: var(--pause-soft);
  color: var(--pause-ink);
  border: 1px solid var(--border-strong);
  padding: 1px 6px;
  border-radius: var(--radius-sm);
  vertical-align: middle;
  margin: 0 3px;
}
.issue-meta {
  margin-top: 6px;
  display: flex;
  align-items: center;
  gap: 8px;
  flex-wrap: wrap;
  font-size: 0.76rem;
  color: var(--ink-3);
  font-family: var(--font-mono);
  font-variant-numeric: tabular-nums;
  overflow-wrap: anywhere;
}
.low-asr-tag {
  font-family: var(--font-mono);
  font-size: 0.71rem;
  font-weight: 600;
  background: var(--ochre-soft);
  color: var(--ochre-ink);
  padding: 1px 6px;
  border-radius: var(--radius-sm);
}
.issue-note-wrap { margin-top: 7px; }
.issue-note {
  width: 100%;
  border: 1px solid var(--border-strong);
  background: var(--surface);
  color: var(--ink);
  border-radius: var(--radius-sm);
  padding: 4px 8px;
  font-size: 0.81rem;
}
.issue-actions {
  display: flex;
  align-items: center;
  gap: 5px;
  flex-shrink: 0;
  white-space: nowrap;
}
.act-btn {
  border: 1px solid var(--border);
  background: var(--surface);
  color: var(--ink-2);
  border-radius: var(--radius-sm);
  padding: 4px 8px;
  font-size: 0.75rem;
  font-weight: 600;
  cursor: pointer;
}
.act-btn:hover { border-color: var(--border-strong); color: var(--ink); }
.act-btn.active-pickup {
  background: var(--accent);
  color: var(--on-accent);
  border-color: var(--accent);
}
.act-btn.active-dismiss {
  background: var(--pause);
  color: var(--on-accent);
  border-color: var(--pause);
}
.act-btn.has-note {
  border-color: var(--accent);
  color: var(--accent-ink);
}
.empty {
  text-align: center;
  padding: 36px 20px;
  color: var(--ink-3);
  background: var(--surface-2);
  border: 1px solid var(--border);
  border-radius: var(--radius);
  box-shadow: var(--shadow-sm);
}
.ra-chapters {
  display: flex;
  gap: 5px;
  flex-wrap: wrap;
  flex: 1;
}
.ra-chap-btn {
  border: 1px solid var(--border);
  background: var(--surface-2);
  color: var(--ink-2);
  border-radius: var(--radius-sm);
  padding: 3px 9px;
  font-family: var(--font-mono);
  font-variant-numeric: tabular-nums;
  font-size: 0.76rem;
  cursor: pointer;
  transition: border-color 0.12s ease, color 0.12s ease, background 0.12s ease;
}
.ra-chap-btn:hover {
  border-color: var(--border-strong);
  color: var(--ink);
  background: var(--surface-subtle);
}
.ra-container {
  border: 1px solid var(--border);
  border-radius: var(--radius);
  background: var(--surface-2);
  box-shadow: var(--shadow-sm);
  overflow: hidden;
}
.ra-group-head {
  position: static;
  display: flex;
  justify-content: space-between;
  align-items: center;
  padding: 7px 14px;
  background: var(--surface-subtle);
  border-top: 1px solid var(--border);
  border-bottom: 1px solid var(--border);
  font-family: var(--font-mono);
  font-size: 11px;
  font-weight: 600;
  letter-spacing: 0.06em;
  text-transform: uppercase;
  color: var(--ink-2);
  scroll-margin-top: 112px;
}
.ra-group-head:first-child { border-top: 0; }
.ra-group-meta {
  font-family: var(--font-mono);
  font-variant-numeric: tabular-nums;
  font-size: 0.74rem;
  text-transform: none;
  letter-spacing: normal;
  color: var(--ink-3);
}
.ra-row {
  display: grid;
  grid-template-columns: 108px minmax(0, 1fr) auto;
  gap: 12px;
  align-items: baseline;
  padding: 10px 15px 10px 12px;
  border-bottom: 1px solid var(--border);
  border-left: 3px solid transparent;
  cursor: pointer;
  scroll-margin-top: 112px;
  transition: background 0.12s ease, border-color 0.12s ease;
}
.ra-row:last-child { border-bottom: 0; }
.ra-row:hover { background: var(--surface-subtle); }
.ra-row.active-sentence {
  background: var(--accent-soft);
  border-left-color: var(--accent);
}
.ra-row.has-words.active-sentence {
  background: var(--surface-subtle);
  border-left-color: var(--accent);
}
.ra-time {
  font-family: var(--font-mono);
  font-variant-numeric: tabular-nums;
  font-size: 0.77rem;
  color: var(--ink-3);
}
.ra-text {
  font: 16px/1.65 var(--font-prose);
  font-kerning: normal;
  max-width: 68ch;
  color: var(--ink);
}
.ra-word {
  border-radius: 3px;
  padding: 0 2px;
  cursor: pointer;
  transition: background 0.08s ease, color 0.08s ease;
}
.ra-word:hover {
  background: var(--accent-soft);
  color: var(--accent-ink);
}
.ra-word.active-word {
  background: var(--accent);
  color: var(--on-accent);
}
.ra-sync-badge {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  padding: 3px 8px;
  border-radius: var(--radius-sm);
  border: 1px solid var(--border);
  background: var(--surface-subtle);
  color: var(--ink-2);
  font-family: var(--font-mono);
  font-size: 0.72rem;
  font-weight: 600;
  white-space: nowrap;
}
.ra-sync-badge.is-word {
  background: var(--accent-soft);
  color: var(--accent-ink);
  border-color: var(--accent);
}
.ra-badge {
  font-family: var(--font-mono);
  font-variant-numeric: tabular-nums;
  font-size: 0.71rem;
  font-weight: 600;
  padding: 1px 6px;
  border-radius: var(--radius-sm);
  background: var(--ochre-soft);
  color: var(--ochre-ink);
}
.workbench-footer {
  margin-top: 18px;
  padding-top: 12px;
  border-top: 1px solid var(--border);
  font-family: var(--font-mono);
  font-size: 11px;
  letter-spacing: 0.04em;
  color: var(--ink-3);
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 10px;
  flex-wrap: wrap;
}
.transport-bar {
  position: fixed;
  left: 0;
  right: 0;
  bottom: 0;
  z-index: 40;
  background: var(--surface);
  border-top: 1px solid var(--border-strong);
  box-shadow: var(--shadow-bar);
}
.transport-error {
  background: var(--crimson-soft);
  color: var(--crimson-ink);
  border-bottom: 1px solid var(--crimson);
  padding: 6px 18px;
  font-size: 0.8rem;
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 12px;
}
.transport-inner {
  max-width: 1120px;
  margin: 0 auto;
  padding: 9px 18px;
  display: flex;
  align-items: center;
  gap: 8px;
  flex-wrap: wrap;
}
.tp-btn {
  border: 1px solid var(--border);
  background: var(--surface);
  color: var(--ink);
  border-radius: var(--radius-sm);
  padding: 5px 9px;
  font-size: 0.79rem;
  font-weight: 600;
  cursor: pointer;
  white-space: nowrap;
}
.tp-btn:hover { background: var(--surface-subtle); border-color: var(--border-strong); }
.tp-btn.primary {
  background: var(--accent);
  color: var(--on-accent);
  border-color: var(--accent);
  min-width: 68px;
  box-shadow: var(--shadow-sm);
}
.tp-btn.primary:hover {
  background: var(--accent-hover);
  border-color: var(--accent-hover);
}
.tp-btn.clip-on {
  background: var(--accent-soft);
  color: var(--accent-ink);
  border-color: var(--accent);
}
.scrubber-col {
  flex: 1;
  min-width: 180px;
  display: flex;
  flex-direction: column;
  gap: 8px;
}
.scrubber-meta {
  display: flex;
  justify-content: space-between;
  gap: 10px;
  font-family: var(--font-mono);
  font-variant-numeric: tabular-nums;
  font-size: 0.73rem;
  color: var(--ink-2);
}
.tp-label {
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
  max-width: 360px;
}
.tp-time {
  font-family: var(--font-mono);
  font-variant-numeric: tabular-nums;
  white-space: nowrap;
}
.scrubber {
  position: relative;
  height: 8px;
  border-radius: 999px;
  background: var(--surface-subtle);
  border: 1px solid var(--border-strong);
  cursor: pointer;
  touch-action: none;
}
.scrubber-clip {
  position: absolute;
  top: 0;
  bottom: 0;
  background: var(--accent-soft);
  border-left: 1px solid var(--accent);
  border-right: 1px solid var(--accent);
  pointer-events: none;
}
.scrubber-fill {
  position: absolute;
  top: 0;
  bottom: 0;
  left: 0;
  width: 0;
  background: var(--accent);
  border-radius: 999px;
  pointer-events: none;
}
.scrubber-thumb {
  position: absolute;
  top: 50%;
  left: 0;
  width: 10px;
  height: 14px;
  border-radius: 3px;
  background: var(--accent);
  border: 1.5px solid var(--surface);
  box-shadow: var(--shadow-sm);
  transform: translate(-50%, -50%);
  pointer-events: none;
}
.shortcuts-popover {
  position: fixed;
  right: 18px;
  top: 64px;
  width: 300px;
  background: var(--surface-2);
  border: 1px solid var(--border-strong);
  border-radius: var(--radius);
  box-shadow: var(--shadow-md);
  padding: 12px 14px;
  z-index: 50;
}
.shortcuts-popover h2 {
  margin: 0 0 8px;
  padding-bottom: 7px;
  border-bottom: 1px solid var(--border);
  font-family: var(--font-mono);
  font-size: 11px;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  color: var(--ink-2);
  display: flex;
  justify-content: space-between;
  align-items: center;
}
.shortcut-row {
  display: flex;
  justify-content: space-between;
  padding: 3px 0;
  font-size: 0.8rem;
  color: var(--ink-2);
}
kbd {
  font-family: var(--font-mono);
  font-size: 0.73rem;
  padding: 1px 5px;
  border-radius: var(--radius-sm);
  border: 1px solid var(--border-strong);
  background: var(--surface-subtle);
  color: var(--ink);
}
.hidden { display: none !important; }
html[data-embed="1"] { scroll-padding-top: 86px; }
html[data-embed="1"] .title-group,
html[data-embed="1"] [data-action="toggle-theme"],
html[data-embed="1"] .workbench-footer {
  display: none !important;
}
html[data-embed="1"] .header-inner,
html[data-embed="1"] .workspace,
html[data-embed="1"] .transport-inner {
  max-width: none;
  padding-left: 16px;
  padding-right: 16px;
}
html[data-embed="1"] .header-inner { padding-top: 8px; }
html[data-embed="1"] .header-row { padding-bottom: 8px; }
html[data-embed="1"] .header-controls {
  flex: 1;
  justify-content: space-between;
}
html[data-embed="1"] .header-right-tools {
  display: inline-flex;
  align-items: center;
  gap: 6px;
}
.header-right-tools {
  display: inline-flex;
  align-items: center;
  gap: 6px;
}
@media (max-width: 720px) {
  .issue { grid-template-columns: 1fr; }
  .ra-row { grid-template-columns: 1fr; gap: 4px; }
  .search { margin-left: 0; width: 100%; flex: 1 1 100%; }
}
"""

_JS = """
(function () {
  var PRE_ROLL = 0.6;
  var POST_ROLL = 0.6;
  var MIN_CLIP_SEC = 1.2;

  try {
    if (new URLSearchParams(window.location.search).get("embed") === "1") {
      document.documentElement.dataset.embed = "1";
    }
  } catch (e) {}

  var dataEl = document.getElementById("readalign-data");
  var DATA = { meta: {}, tracks: [], issues: [], sentences: [], kindColors: {} };
  if (dataEl) {
    try { DATA = JSON.parse(dataEl.textContent || "{}"); } catch (e) {}
  }

  var storageKey = (DATA.meta && DATA.meta.storage_key) || "readalign:triage:v1:default";
  var memoryStore = {};
  function readStorage(key, fallback) {
    try {
      var raw = window.localStorage.getItem(key);
      return raw === null ? fallback : raw;
    } catch (e) {
      return Object.prototype.hasOwnProperty.call(memoryStore, key) ? memoryStore[key] : fallback;
    }
  }
  function writeStorage(key, value) {
    memoryStore[key] = value;
    try { window.localStorage.setItem(key, value); } catch (e) {}
  }

  var triage = {};
  try {
    var savedTriage = readStorage(storageKey, "");
    if (savedTriage) { triage = JSON.parse(savedTriage) || {}; }
  } catch (e) { triage = {}; }

  function saveTriage() {
    writeStorage(storageKey, JSON.stringify(triage));
  }

  // Theme toggle (shared booyaka:theme key with legacy readalign:theme fallback)
  var savedTheme = readStorage("booyaka:theme", "") || readStorage("readalign:theme", "");
  if (savedTheme === "light" || savedTheme === "dark") {
    document.documentElement.dataset.theme = savedTheme;
  }
  var themeBtn = document.querySelector('[data-action="toggle-theme"]');
  function syncThemeLabel() {
    if (!themeBtn) { return; }
    var active = document.documentElement.dataset.theme;
    if (!active) {
      active = window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches
        ? "dark" : "light";
    }
    themeBtn.textContent = active === "dark" ? "Light" : "Dark";
    themeBtn.title = active === "dark"
      ? "Switch to Pure Paper (light)"
      : "Switch to Crisp Obsidian (dark)";
  }
  syncThemeLabel();
  if (themeBtn) {
    themeBtn.addEventListener("click", function () {
      var cur = document.documentElement.dataset.theme;
      if (!cur) {
        cur = window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches
          ? "dark" : "light";
      }
      var next = cur === "dark" ? "light" : "dark";
      document.documentElement.dataset.theme = next;
      writeStorage("booyaka:theme", next);
      syncThemeLabel();
    });
  }
  window.addEventListener("message", function (ev) {
    if (ev.origin !== window.location.origin) { return; }
    var msg = ev.data;
    if (!msg || msg.type !== "booyaka:theme") { return; }
    if (msg.theme === "dark" || msg.theme === "light") {
      document.documentElement.dataset.theme = msg.theme;
      syncThemeLabel();
    }
  });

  // Clock formatting (H:MM:SS.mmm)
  function formatClock(seconds) {
    var s = Math.max(0, Number(seconds) || 0);
    var totalMs = Math.round(s * 1000);
    var ms = totalMs % 1000;
    var totalSec = Math.floor(totalMs / 1000);
    var sec = totalSec % 60;
    var totalMin = Math.floor(totalSec / 60);
    var min = totalMin % 60;
    var hr = Math.floor(totalMin / 60);
    return hr + ":" + String(min).padStart(2, "0") + ":" +
      String(sec).padStart(2, "0") + "." + String(ms).padStart(3, "0");
  }

  // DOM references
  var activeTab = (DATA.meta && DATA.meta.default_tab) || "issues";
  var tabButtons = Array.prototype.slice.call(document.querySelectorAll(".seg-tab"));
  var viewIssues = document.getElementById("view-issues");
  var viewReadalong = document.getElementById("view-readalong");
  var issueListEl = document.getElementById("issue-list");
  var filterEmptyEl = document.getElementById("filter-empty");
  var issueCards = Array.prototype.slice.call(document.querySelectorAll(".issue"));
  var filterButtons = Array.prototype.slice.call(document.querySelectorAll(".filter-btn"));
  var triageButtons = Array.prototype.slice.call(document.querySelectorAll(".triage-btn"));
  var docFilter = document.getElementById("doc-filter");
  var hideLowAsrEl = document.getElementById("hide-low-asr");
  var hideLowAsr = Boolean(hideLowAsrEl && hideLowAsrEl.checked);
  var searchInput = document.getElementById("search-input");
  var exportToggle = document.querySelector('[data-action="toggle-export"]');
  var exportMenu = document.getElementById("export-menu");
  var exportBadge = document.getElementById("export-pickup-badge");
  var exportItems = Array.prototype.slice.call(document.querySelectorAll(".export-item"));
  var shortcutsBtn = document.querySelector('[data-action="toggle-shortcuts"]');
  var shortcutsPop = document.getElementById("shortcuts-popover");
  var shortcutsClose = document.getElementById("shortcuts-close");
  var pickupCountEl = document.getElementById("triage-pickup-count");
  var dismissedCountEl = document.getElementById("triage-dismissed-count");
  var openCountEl = document.getElementById("triage-open-count");

  var issueById = {};
  (DATA.issues || []).forEach(function (item) { issueById[item.id] = item; });

  function setTab(tab) {
    activeTab = tab;
    tabButtons.forEach(function (btn) {
      var on = btn.dataset.tab === tab;
      btn.classList.toggle("active", on);
      btn.setAttribute("aria-selected", on ? "true" : "false");
    });
    if (viewIssues) { viewIssues.classList.toggle("hidden", tab !== "issues"); }
    if (viewReadalong) { viewReadalong.classList.toggle("hidden", tab !== "readalong"); }
  }
  tabButtons.forEach(function (btn) {
    btn.addEventListener("click", function () { setTab(btn.dataset.tab || "issues"); });
  });

  // Issue filtering and triage state
  var activeKind = "all";
  var activeTriageFilter = "all";
  var selectedIssueId = issueCards.length ? (issueCards[0].dataset.issueId || "") : "";

  function getTriageEntry(id) {
    return triage[id] || { status: "open", note: "" };
  }

  function updateTriageUI() {
    var pickups = 0;
    var dismissed = 0;
    var total = issueCards.length;
    issueCards.forEach(function (card) {
      var id = card.dataset.issueId || "";
      var entry = getTriageEntry(id);
      var status = entry.status || "open";
      if (status === "pickup") { pickups += 1; }
      else if (status === "dismissed") { dismissed += 1; }
      card.dataset.triage = status;
      var pBtn = card.querySelector('[data-action="pickup"]');
      var dBtn = card.querySelector('[data-action="dismiss"]');
      var nBtn = card.querySelector('[data-action="note"]');
      var noteWrap = card.querySelector(".issue-note-wrap");
      var noteInput = card.querySelector(".issue-note");
      if (pBtn) { pBtn.classList.toggle("active-pickup", status === "pickup"); }
      if (dBtn) { dBtn.classList.toggle("active-dismiss", status === "dismissed"); }
      if (noteInput && noteInput.value !== (entry.note || "")) {
        noteInput.value = entry.note || "";
      }
      var hasNote = Boolean(entry.note && entry.note.trim());
      if (nBtn) { nBtn.classList.toggle("has-note", hasNote); }
      if (noteWrap && hasNote) { noteWrap.classList.remove("hidden"); }
    });
    var open = Math.max(0, total - pickups - dismissed);
    if (pickupCountEl) { pickupCountEl.textContent = String(pickups); }
    if (dismissedCountEl) { dismissedCountEl.textContent = String(dismissed); }
    if (openCountEl) { openCountEl.textContent = String(open); }
    if (exportBadge) { exportBadge.textContent = String(pickups); }
    exportItems.forEach(function (item) {
      item.disabled = pickups === 0;
      item.title = pickups === 0 ? "Mark at least one issue as Pickup to export" : "";
    });
  }

  function applyFilters() {
    var query = (searchInput ? searchInput.value : "").trim().toLowerCase();
    var docVal = docFilter ? docFilter.value : "all";
    var hideLow = hideLowAsrEl ? Boolean(hideLowAsrEl.checked) : hideLowAsr;
    hideLowAsr = hideLow;
    var visibleCount = 0;
    var hiddenOnlyByLowAsr = 0;
    var firstVisible = null;
    var selectedStillVisible = false;
    issueCards.forEach(function (card) {
      var flags = (card.dataset.flags || "").split(" ");
      var status = card.dataset.triage || "open";
      var matchKind = activeKind === "all" || flags.indexOf(activeKind) !== -1;
      var matchTriage = activeTriageFilter === "all" || status === activeTriageFilter;
      var matchDoc = docVal === "all" || (card.dataset.doc || "") === docVal;
      var matchText = !query || (card.textContent || "").toLowerCase().indexOf(query) !== -1;
      var matchesOther = matchKind && matchTriage && matchDoc && matchText;
      var matchConf = !hideLow || card.dataset.lowAsr !== "true";
      var visible = matchesOther && matchConf;
      card.classList.toggle("hidden", !visible);
      if (visible) {
        visibleCount += 1;
        if (!firstVisible) { firstVisible = card; }
        if ((card.dataset.issueId || "") === selectedIssueId) {
          selectedStillVisible = true;
        }
      } else if (matchesOther && hideLow && card.dataset.lowAsr === "true") {
        hiddenOnlyByLowAsr += 1;
      }
    });
    if (issueListEl) {
      issueListEl.classList.toggle("hidden", visibleCount === 0);
    }
    if (filterEmptyEl) {
      filterEmptyEl.classList.toggle("hidden", visibleCount > 0);
      if (visibleCount === 0) {
        if (hideLow && hiddenOnlyByLowAsr > 0 && hiddenOnlyByLowAsr === issueCards.length) {
          var noun = hiddenOnlyByLowAsr === 1
            ? "item is a low-confidence ASR guess"
            : "items are low-confidence ASR guesses";
          filterEmptyEl.textContent = "All " + hiddenOnlyByLowAsr + " flagged " + noun +
            " (likely transcriber noise). Uncheck 'Hide low-ASR noise' above to inspect them, " +
            "or re-run with a larger Whisper model.";
        } else if (hideLow && hiddenOnlyByLowAsr > 0) {
          var subNoun = hiddenOnlyByLowAsr === 1
            ? "matching item is a low-confidence ASR guess"
            : "matching items are low-confidence ASR guesses";
          filterEmptyEl.textContent = "All " + hiddenOnlyByLowAsr + " " + subNoun +
            " (likely transcriber noise). Uncheck 'Hide low-ASR noise' above to inspect them, " +
            "or re-run with a larger Whisper model.";
        } else {
          filterEmptyEl.textContent = "No issues match the active filters.";
        }
      }
    }
    if (!selectedStillVisible) {
      if (firstVisible) {
        selectIssueCard(firstVisible, false);
      } else {
        selectedIssueId = "";
        issueCards.forEach(function (el) { el.classList.remove("selected"); });
      }
    }
  }

  function selectIssueCard(card, scrollIntoView) {
    if (!card) { return; }
    selectedIssueId = card.dataset.issueId || "";
    issueCards.forEach(function (el) {
      el.classList.toggle("selected", el === card);
    });
    if (scrollIntoView) {
      try { card.scrollIntoView({ block: "nearest", behavior: "smooth" }); } catch (e) {}
    }
  }

  function visibleIssueCards() {
    return issueCards.filter(function (c) { return !c.classList.contains("hidden"); });
  }

  function toggleStatus(issueId, targetStatus) {
    if (!issueId) { return; }
    var cur = getTriageEntry(issueId);
    var nextStatus = cur.status === targetStatus ? "open" : targetStatus;
    triage[issueId] = { status: nextStatus, note: cur.note || "" };
    saveTriage();
    updateTriageUI();
    applyFilters();
  }

  filterButtons.forEach(function (btn) {
    btn.addEventListener("click", function () {
      activeKind = btn.dataset.filter || "all";
      filterButtons.forEach(function (b) { b.classList.toggle("active", b === btn); });
      applyFilters();
    });
  });
  triageButtons.forEach(function (btn) {
    btn.addEventListener("click", function () {
      activeTriageFilter = btn.dataset.triageFilter || "all";
      triageButtons.forEach(function (b) { b.classList.toggle("active", b === btn); });
      applyFilters();
    });
  });
  if (docFilter) { docFilter.addEventListener("change", applyFilters); }
  if (hideLowAsrEl) { hideLowAsrEl.addEventListener("change", applyFilters); }
  if (searchInput) { searchInput.addEventListener("input", applyFilters); }

  issueCards.forEach(function (card) {
    var id = card.dataset.issueId || "";
    card.addEventListener("click", function (ev) {
      if (ev.target && ev.target.closest("button, input")) { return; }
      selectIssueCard(card, false);
    });
    var pBtn = card.querySelector('[data-action="pickup"]');
    if (pBtn) {
      pBtn.addEventListener("click", function () {
        selectIssueCard(card, false);
        toggleStatus(id, "pickup");
      });
    }
    var dBtn = card.querySelector('[data-action="dismiss"]');
    if (dBtn) {
      dBtn.addEventListener("click", function () {
        selectIssueCard(card, false);
        toggleStatus(id, "dismissed");
      });
    }
    var nBtn = card.querySelector('[data-action="note"]');
    var noteWrap = card.querySelector(".issue-note-wrap");
    var noteInput = card.querySelector(".issue-note");
    if (nBtn && noteWrap && noteInput) {
      nBtn.addEventListener("click", function () {
        selectIssueCard(card, false);
        noteWrap.classList.toggle("hidden");
        if (!noteWrap.classList.contains("hidden")) { noteInput.focus(); }
      });
    }
    if (noteInput) {
      noteInput.addEventListener("input", function () {
        var cur = getTriageEntry(id);
        triage[id] = { status: cur.status || "open", note: noteInput.value };
        saveTriage();
        if (nBtn) { nBtn.classList.toggle("has-note", Boolean(noteInput.value.trim())); }
      });
    }
  });

  // Confirmed pickups client-side export
  function confirmedPickups() {
    return (DATA.issues || []).filter(function (item) {
      return getTriageEntry(item.id).status === "pickup";
    });
  }
  function csvCell(val) {
    var s = String(val === undefined || val === null ? "" : val);
    if (/[",\\r\\n]/.test(s)) { return '"' + s.replace(/"/g, '""') + '"'; }
    return s;
  }
  function mdCell(val) {
    var s = String(val === undefined || val === null ? "" : val);
    return s.replace(/\\s+/g, " ").trim().replace(/\\|/g, "\\\\|");
  }
  function buildPickupsMarkdown(items) {
    var lines = [
      "# Confirmed Audiobook Pickups",
      "",
      "- Confirmed pickups: **" + items.length + "**",
      "",
      "| ID | Kind | Audio | Track Time | Book Time | Duration | Location | " +
        "Book | Spoken | ASR Conf | Note |",
      "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ];
    items.forEach(function (it) {
      var note = (getTriageEntry(it.id).note || "").trim();
      var loc = (it.document || "") + (it.sentence_id ? "#" + it.sentence_id : "");
      var lowTag = it.low_asr_confidence ? " (Low ASR conf.)" : "";
      var asrConf = it.asr_confidence !== null && it.asr_confidence !== undefined
        ? Math.round(Number(it.asr_confidence) * 100) + "%" + lowTag
        : (it.low_asr_confidence ? "Low ASR conf." : "");
      lines.push(
        "| " + [
          mdCell(it.id), mdCell(it.kind), mdCell(it.audio_file),
          formatClock(it.track_time), formatClock(it.book_time),
          Number(it.duration || 0).toFixed(2) + "s", mdCell(loc),
          mdCell(it.book_text), mdCell(it.spoken_text), mdCell(asrConf), mdCell(note)
        ].join(" | ") + " |"
      );
    });
    return lines.join("\\n") + "\\n";
  }
  function buildPickupsCsv(items) {
    var headers = [
      "id", "kind", "document", "sentence_id", "track_index", "audio_file",
      "book_time", "track_time", "duration", "book_text", "spoken_text",
      "context", "asr_confidence", "low_asr_confidence", "note"
    ];
    var rows = [headers.join(",")];
    items.forEach(function (it) {
      var note = (getTriageEntry(it.id).note || "").trim();
      var asrVal = it.asr_confidence === null || it.asr_confidence === undefined
        ? "" : Number(it.asr_confidence).toFixed(4);
      var vals = [
        it.id, it.kind, it.document, it.sentence_id, it.track_index, it.audio_file,
        it.book_time, it.track_time, it.duration, it.book_text, it.spoken_text,
        it.context, asrVal, it.low_asr_confidence ? "Low ASR conf." : "", note
      ];
      rows.push(vals.map(csvCell).join(","));
    });
    return rows.join("\\n") + "\\n";
  }
  function buildReaperCsv(items) {
    var colors = DATA.kindColors || {};
    var rows = ["#,Name,Start,End,Length,Color"];
    items.forEach(function (it, idx) {
      var start = Number(it.book_time || 0);
      var dur = Math.max(0, Number(it.duration || 0));
      var prefix = dur > 0 ? "R" : "M";
      var note = (getTriageEntry(it.id).note || "").trim();
      var snippet = it.book_text || it.spoken_text || it.context || "";
      if (snippet.length > 48) { snippet = snippet.slice(0, 45).trim() + "..."; }
      var name = (it.id || "") + " " + (it.kind || "issue") + (snippet ? ": " + snippet : "");
      if (note) { name += " [" + note + "]"; }
      var color = colors[it.kind] || "64748B";
      rows.push([
        prefix + (idx + 1), name, formatClock(start),
        formatClock(start + dur), formatClock(dur), color
      ].map(csvCell).join(","));
    });
    return rows.join("\\n") + "\\n";
  }
  function downloadText(filename, content, mime) {
    var blob = new Blob([content], { type: mime });
    var url = URL.createObjectURL(blob);
    var a = document.createElement("a");
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    setTimeout(function () { URL.revokeObjectURL(url); }, 1000);
  }

  if (exportToggle && exportMenu) {
    exportToggle.addEventListener("click", function () {
      exportMenu.classList.toggle("hidden");
    });
    document.addEventListener("click", function (ev) {
      if (!exportMenu.classList.contains("hidden") && !ev.target.closest(".export-wrap")) {
        exportMenu.classList.add("hidden");
      }
    });
  }
  exportItems.forEach(function (item) {
    item.addEventListener("click", function () {
      var picks = confirmedPickups();
      if (!picks.length) { return; }
      var fmt = item.dataset.export || "";
      if (fmt === "md") {
        downloadText(
          "pickups-confirmed.md", buildPickupsMarkdown(picks), "text/markdown;charset=utf-8"
        );
      } else if (fmt === "csv") {
        downloadText(
          "pickups-confirmed.csv", buildPickupsCsv(picks), "text/csv;charset=utf-8"
        );
      } else if (fmt === "reaper") {
        downloadText(
          "markers-reaper.csv", buildReaperCsv(picks), "text/csv;charset=utf-8"
        );
      }
      if (exportMenu) { exportMenu.classList.add("hidden"); }
    });
  });

  // Shortcuts popover
  function toggleShortcuts(force) {
    if (!shortcutsPop) { return; }
    var isHidden = shortcutsPop.classList.contains("hidden");
    var nextHidden = typeof force === "boolean" ? !force : !isHidden;
    shortcutsPop.classList.toggle("hidden", nextHidden);
  }
  if (shortcutsBtn) {
    shortcutsBtn.addEventListener("click", function () { toggleShortcuts(); });
  }
  if (shortcutsClose) {
    shortcutsClose.addEventListener("click", function () { toggleShortcuts(false); });
  }

  // Audio transport & clip mode
  var players = {};
  var trackOrder = [];
  document.querySelectorAll(".audio-pool audio[data-track]").forEach(function (el) {
    var tid = String(el.dataset.track || "");
    players[tid] = el;
    trackOrder.push(tid);
  });

  var tpPlay = document.getElementById("tp-play");
  var tpReplay = document.getElementById("tp-replay");
  var tpBack = document.getElementById("tp-back");
  var tpFwd = document.getElementById("tp-fwd");
  var tpMode = document.getElementById("tp-mode");
  var tpScrubber = document.getElementById("tp-scrubber");
  var tpClipBand = document.getElementById("tp-clip-band");
  var tpFill = document.getElementById("tp-fill");
  var tpThumb = document.getElementById("tp-thumb");
  var tpTime = document.getElementById("tp-time");
  var tpLabel = document.getElementById("tp-label");
  var tpRate = document.getElementById("tp-rate");
  var tpTrack = document.getElementById("tp-track");
  var tpError = document.getElementById("transport-error");
  var tpErrorMsg = document.getElementById("transport-error-msg");
  var tpErrorDismiss = document.getElementById("transport-error-dismiss");

  var activeTrackId = trackOrder.length ? trackOrder[0] : "";
  var clipMode = true;
  var clipStart = null;
  var clipEnd = null;
  var pendingSeeks = {};
  var playbackRate = parseFloat(readStorage("readalign:rate", "1")) || 1;
  if (tpRate) {
    tpRate.value = String(playbackRate);
  }

  function activePlayer() {
    return players[activeTrackId] || null;
  }

  function showAudioError(uri) {
    if (!tpError || !tpErrorMsg) { return; }
    tpErrorMsg.textContent = "Cannot load or play audio (" + (uri || "no audio source") +
      "). Verify the audio path exists, or serve this folder with: python -m http.server";
    tpError.classList.remove("hidden");
  }
  function clearAudioError() {
    if (tpError) { tpError.classList.add("hidden"); }
  }
  if (tpErrorDismiss) { tpErrorDismiss.addEventListener("click", clearAudioError); }

  function pauseAllExcept(keepTrack) {
    Object.keys(players).forEach(function (tid) {
      if (tid !== keepTrack) {
        try { players[tid].pause(); } catch (e) {}
      }
    });
  }

  function updateModeButton() {
    if (!tpMode) { return; }
    tpMode.textContent = clipMode ? "Clip" : "Continuous";
    tpMode.classList.toggle("clip-on", clipMode);
    tpMode.setAttribute("aria-pressed", clipMode ? "true" : "false");
  }
  updateModeButton();

  function updateTransportReadout() {
    var player = activePlayer();
    var cur = player && isFinite(player.currentTime) ? player.currentTime : 0;
    var dur = player && isFinite(player.duration) && player.duration > 0 ? player.duration : 0;
    if (tpTime) {
      tpTime.textContent = formatClock(cur) + " / " + (dur > 0 ? formatClock(dur) : "0:00:00.000");
    }
    var pct = dur > 0 ? Math.min(100, Math.max(0, (cur / dur) * 100)) : 0;
    if (tpFill) { tpFill.style.width = pct + "%"; }
    if (tpThumb) { tpThumb.style.left = pct + "%"; }
    if (tpScrubber) {
      tpScrubber.setAttribute("aria-valuenow", String(Math.round(cur * 100) / 100));
      tpScrubber.setAttribute("aria-valuemax", String(Math.round(dur * 100) / 100));
    }
    if (tpClipBand) {
      if (clipStart !== null && clipEnd !== null && dur > 0) {
        var cStart = Math.min(dur, Math.max(0, clipStart));
        var cEnd = Math.min(dur, Math.max(cStart, clipEnd));
        tpClipBand.style.left = ((cStart / dur) * 100) + "%";
        tpClipBand.style.width = (((cEnd - cStart) / dur) * 100) + "%";
        tpClipBand.classList.remove("hidden");
      } else {
        tpClipBand.classList.add("hidden");
      }
    }
    if (tpPlay) {
      tpPlay.textContent = player && !player.paused ? "Pause" : "Play";
    }
    if (tpTrack && activeTrackId) {
      tpTrack.value = activeTrackId;
    }
  }

  function seekAndPlay(player, time, autoplay) {
    try {
      player.playbackRate = playbackRate;
      var clamped = isFinite(player.duration) && player.duration > 0
        ? Math.min(Math.max(0, time), Math.max(0, player.duration - 0.01))
        : Math.max(0, time);
      player.currentTime = clamped;
      if (autoplay) {
        var p = player.play();
        if (p && typeof p.catch === "function") {
          p.catch(function () { showAudioError(player.getAttribute("src") || ""); });
        }
      }
      updateTransportReadout();
      highlightActiveSentence(activeTrackId, clamped);
    } catch (e) {
      showAudioError(player.getAttribute("src") || "");
    }
  }

  function seekTrack(trackId, time, autoplay) {
    var tid = String(trackId || "");
    var player = players[tid];
    if (!player || isNaN(time)) {
      showAudioError("track " + tid);
      return;
    }
    clearAudioError();
    activeTrackId = tid;
    pauseAllExcept(tid);
    if (pendingSeeks[tid]) {
      player.removeEventListener("loadedmetadata", pendingSeeks[tid]);
      delete pendingSeeks[tid];
    }
    if (player.readyState >= 1) {
      seekAndPlay(player, time, autoplay);
      return;
    }
    var onLoaded = function () {
      delete pendingSeeks[tid];
      seekAndPlay(player, time, autoplay);
    };
    pendingSeeks[tid] = onLoaded;
    player.addEventListener("loadedmetadata", onLoaded, { once: true });
    try { player.load(); } catch (e) { showAudioError(player.getAttribute("src") || ""); }
  }

  function playIssue(issueId, autoplay) {
    var card = issueCards.find(function (c) { return c.dataset.issueId === issueId; });
    if (!card) { return; }
    selectIssueCard(card, false);
    var track = card.dataset.track || "";
    var time = parseFloat(card.dataset.time || "0");
    var dur = parseFloat(card.dataset.duration || "0");
    if (clipMode) {
      clipStart = Math.max(0, time - PRE_ROLL);
      clipEnd = Math.max(clipStart + MIN_CLIP_SEC, time + Math.max(dur, 0.3) + POST_ROLL);
    } else {
      clipStart = null;
      clipEnd = null;
    }
    if (tpLabel) {
      var meta = issueById[issueId];
      var sid = meta && meta.sentence_id ? "#" + meta.sentence_id : "";
      var loc = meta && meta.document ? meta.document + sid : "";
      tpLabel.textContent = issueId + (loc ? " | " + loc : "");
    }
    var target = clipMode && clipStart !== null ? clipStart : time;
    seekTrack(track, target, autoplay);
  }

  document.querySelectorAll(".seek-btn").forEach(function (btn) {
    btn.addEventListener("click", function () {
      var id = btn.dataset.issueId || "";
      if (id) {
        playIssue(id, true);
      } else {
        var track = btn.dataset.track || "";
        var time = parseFloat(btn.dataset.time || "0");
        clipStart = null;
        clipEnd = null;
        seekTrack(track, time, true);
      }
    });
  });

  if (tpPlay) {
    tpPlay.addEventListener("click", function () {
      var player = activePlayer();
      if (!player) { showAudioError(""); return; }
      if (player.paused) {
        var atClipEnd = clipMode && clipStart !== null && clipEnd !== null &&
          player.currentTime >= clipEnd - 0.05;
        if (atClipEnd) {
          seekTrack(activeTrackId, clipStart, true);
        } else {
          player.playbackRate = playbackRate;
          var p = player.play();
          if (p && typeof p.catch === "function") {
            p.catch(function () { showAudioError(player.getAttribute("src") || ""); });
          }
        }
      } else {
        player.pause();
      }
      updateTransportReadout();
    });
  }
  if (tpReplay) {
    tpReplay.addEventListener("click", function () {
      if (clipStart !== null && activeTrackId) {
        seekTrack(activeTrackId, clipStart, true);
      } else if (selectedIssueId) {
        playIssue(selectedIssueId, true);
      }
    });
  }
  function nudge(delta) {
    var player = activePlayer();
    if (!player) { return; }
    var target = Math.max(0, (player.currentTime || 0) + delta);
    if (isFinite(player.duration) && player.duration > 0) {
      target = Math.min(player.duration, target);
    }
    seekTrack(activeTrackId, target, !player.paused);
  }
  if (tpBack) { tpBack.addEventListener("click", function () { nudge(-2); }); }
  if (tpFwd) { tpFwd.addEventListener("click", function () { nudge(2); }); }
  if (tpMode) {
    tpMode.addEventListener("click", function () {
      clipMode = !clipMode;
      if (!clipMode) { clipEnd = null; }
      updateModeButton();
      updateTransportReadout();
    });
  }
  if (tpRate) {
    tpRate.addEventListener("change", function () {
      playbackRate = parseFloat(tpRate.value) || 1;
      writeStorage("readalign:rate", String(playbackRate));
      var player = activePlayer();
      if (player) { player.playbackRate = playbackRate; }
    });
  }
  if (tpTrack) {
    tpTrack.addEventListener("change", function () {
      clipStart = null;
      clipEnd = null;
      seekTrack(tpTrack.value, 0, false);
    });
  }

  // Scrubber pointer drag and keyboard seek
  function seekFromScrubberEvent(ev) {
    var player = activePlayer();
    if (!player || !tpScrubber || !isFinite(player.duration) || player.duration <= 0) { return; }
    var rect = tpScrubber.getBoundingClientRect();
    var ratio = Math.min(1, Math.max(0, (ev.clientX - rect.left) / Math.max(1, rect.width)));
    seekTrack(activeTrackId, ratio * player.duration, !player.paused);
  }
  if (tpScrubber) {
    var dragging = false;
    tpScrubber.addEventListener("pointerdown", function (ev) {
      dragging = true;
      try { tpScrubber.setPointerCapture(ev.pointerId); } catch (e) {}
      seekFromScrubberEvent(ev);
    });
    tpScrubber.addEventListener("pointermove", function (ev) {
      if (dragging) { seekFromScrubberEvent(ev); }
    });
    tpScrubber.addEventListener("pointerup", function () { dragging = false; });
    tpScrubber.addEventListener("keydown", function (ev) {
      if (ev.key === "ArrowLeft") { ev.preventDefault(); nudge(-2); }
      else if (ev.key === "ArrowRight") { ev.preventDefault(); nudge(2); }
    });
  }

  // Read-Along Preview rendering & live active sentence / word tracking
  var raList = document.getElementById("readalong-list");
  var raChapters = document.getElementById("ra-chapters");
  var raAutoscroll = document.getElementById("ra-autoscroll");
  var raByTrack = {};
  var activeRaRow = null;
  var activeRaWord = null;

  function renderReadAlong() {
    if (!raList) { return; }
    var sentences = DATA.sentences || [];
    if (!sentences.length) {
      var empty = document.createElement("div");
      empty.className = "empty";
      empty.textContent = "Sentence timings are not included in this report.";
      raList.appendChild(empty);
      return;
    }
    var issueCounts = {};
    (DATA.issues || []).forEach(function (it) {
      var key = (it.document || "") + "#" + (it.sentence_id || "");
      issueCounts[key] = (issueCounts[key] || 0) + 1;
    });
    var container = document.createElement("div");
    container.className = "ra-container";
    var groups = [];
    var groupMap = {};
    sentences.forEach(function (s) {
      var doc = s.document || "Document";
      if (!groupMap[doc]) {
        groupMap[doc] = { doc: doc, items: [] };
        groups.push(groupMap[doc]);
      }
      groupMap[doc].items.push(s);
    });
    groups.forEach(function (grp, gIdx) {
      var anchorId = "ra-doc-" + gIdx;
      if (raChapters) {
        var chapBtn = document.createElement("button");
        chapBtn.type = "button";
        chapBtn.className = "ra-chap-btn";
        chapBtn.textContent = grp.doc + " (" + grp.items.length + ")";
        chapBtn.addEventListener("click", function () {
          var target = document.getElementById(anchorId);
          if (target) {
            try { target.scrollIntoView({ behavior: "smooth", block: "start" }); } catch (e) {}
          }
        });
        raChapters.appendChild(chapBtn);
      }
      var head = document.createElement("div");
      head.className = "ra-group-head";
      head.id = anchorId;
      var headName = document.createElement("span");
      headName.textContent = grp.doc;
      var headMeta = document.createElement("span");
      headMeta.className = "ra-group-meta";
      var firstClock = formatClock(grp.items[0].seek_time);
      headMeta.textContent = grp.items.length + " sentences | starts " + firstClock;
      head.appendChild(headName);
      head.appendChild(headMeta);
      container.appendChild(head);

      grp.items.forEach(function (s) {
        var row = document.createElement("div");
        row.className = "ra-row";
        row.dataset.track = String(s.track_index);
        row.dataset.time = String(s.seek_time);
        var tEl = document.createElement("span");
        tEl.className = "ra-time";
        tEl.textContent = formatClock(s.seek_time);
        var txtEl = document.createElement("span");
        txtEl.className = "ra-text";
        var wordEntries = null;
        if (Array.isArray(s.w) && s.w.length) {
          row.classList.add("has-words");
          wordEntries = [];
          s.w.forEach(function (tw, wIdx) {
            if (wIdx > 0) {
              txtEl.appendChild(document.createTextNode(" "));
            }
            var wText = String(tw[0] || "");
            var wStart = Number(tw[1] || 0);
            var wEnd = Number(tw[2] || wStart);
            var wSpan = document.createElement("span");
            wSpan.className = "ra-word";
            wSpan.textContent = wText;
            wSpan.addEventListener("click", function (ev) {
              ev.stopPropagation();
              clipStart = null;
              clipEnd = null;
              if (tpLabel) { tpLabel.textContent = (s.document || "") + "#" + (s.id || ""); }
              highlightActiveSentence(String(s.track_index), wStart);
              seekTrack(String(s.track_index), wStart, true);
            });
            txtEl.appendChild(wSpan);
            wordEntries.push({ start: wStart, end: wEnd, el: wSpan });
          });
        } else {
          txtEl.textContent = s.text || "";
        }
        row.appendChild(tEl);
        row.appendChild(txtEl);
        var cnt = issueCounts[(s.document || "") + "#" + (s.id || "")] || 0;
        if (cnt > 0) {
          var badge = document.createElement("span");
          badge.className = "ra-badge";
          badge.textContent = cnt + (cnt === 1 ? " issue" : " issues");
          row.appendChild(badge);
        }
        row.addEventListener("click", function () {
          clipStart = null;
          clipEnd = null;
          if (tpLabel) { tpLabel.textContent = (s.document || "") + "#" + (s.id || ""); }
          seekTrack(String(s.track_index), Number(s.seek_time || 0), true);
        });
        container.appendChild(row);
        var tid = String(s.track_index);
        if (!raByTrack[tid]) { raByTrack[tid] = []; }
        raByTrack[tid].push({
          start: Number(s.seek_time || 0),
          end: Number(s.seek_time || 0) + Math.max(0.05, Number(s.duration || 0)),
          row: row,
          words: wordEntries,
          label: (s.document || "") + (s.id ? "#" + s.id : "")
        });
      });
    });
    Object.keys(raByTrack).forEach(function (tid) {
      raByTrack[tid].sort(function (a, b) { return a.start - b.start; });
    });
    raList.appendChild(container);
  }
  renderReadAlong();

  function highlightActiveSentence(trackId, currentTime) {
    var list = raByTrack[trackId];
    if (!list || !list.length) { return; }
    var lo = 0;
    var hi = list.length - 1;
    var found = -1;
    while (lo <= hi) {
      var mid = (lo + hi) >> 1;
      if (list[mid].start <= currentTime) {
        found = mid;
        lo = mid + 1;
      } else {
        hi = mid - 1;
      }
    }
    var entry = found >= 0 && currentTime <= list[found].end + 0.25 ? list[found] : null;
    var nextRow = entry ? entry.row : null;
    if (nextRow !== activeRaRow) {
      if (activeRaRow) { activeRaRow.classList.remove("active-sentence"); }
      activeRaRow = nextRow;
      if (activeRaRow) {
        activeRaRow.classList.add("active-sentence");
        if (tpLabel && (activeTab === "readalong" || clipStart === null) && entry.label) {
          tpLabel.textContent = entry.label;
        }
        if (activeTab === "readalong" && raAutoscroll && raAutoscroll.checked) {
          var headerEl = document.querySelector(".studio-header");
          var transportEl = document.querySelector(".transport-bar");
          var headerBottom = headerEl ? headerEl.getBoundingClientRect().bottom : 0;
          var transportTop = transportEl
            ? transportEl.getBoundingClientRect().top : window.innerHeight;
          var rowRect = activeRaRow.getBoundingClientRect();
          if (rowRect.top < headerBottom + 12 || rowRect.bottom > transportTop - 12) {
            try {
              activeRaRow.scrollIntoView({ block: "nearest", behavior: "smooth" });
            } catch (e) {}
          }
        }
      }
    }
    var nextWord = null;
    if (entry && entry.words && entry.words.length) {
      var wList = entry.words;
      var wLo = 0;
      var wHi = wList.length - 1;
      var wFound = -1;
      while (wLo <= wHi) {
        var wMid = (wLo + wHi) >> 1;
        if (wList[wMid].start <= currentTime) {
          wFound = wMid;
          wLo = wMid + 1;
        } else {
          wHi = wMid - 1;
        }
      }
      if (wFound >= 0 && currentTime <= wList[wFound].end + 0.06) {
        nextWord = wList[wFound].el;
      }
    }
    if (nextWord !== activeRaWord) {
      if (activeRaWord) { activeRaWord.classList.remove("active-word"); }
      activeRaWord = nextWord;
      if (activeRaWord) { activeRaWord.classList.add("active-word"); }
    }
  }

  function handlePlaybackTick(player, tid) {
    if (tid !== activeTrackId) { return; }
    if (clipMode && clipEnd !== null && !player.paused) {
      var effectiveEnd = isFinite(player.duration) && player.duration > 0
        ? Math.min(clipEnd, player.duration) : clipEnd;
      if (player.currentTime >= effectiveEnd) {
        player.pause();
      }
    }
    updateTransportReadout();
    highlightActiveSentence(tid, player.currentTime || 0);
  }

  var rafId = null;
  function stopRaf() {
    if (rafId !== null && typeof window.cancelAnimationFrame === "function") {
      window.cancelAnimationFrame(rafId);
    }
    rafId = null;
  }
  function rafTick() {
    var player = activePlayer();
    if (!player || player.paused || player.ended) {
      rafId = null;
      return;
    }
    handlePlaybackTick(player, activeTrackId);
    rafId = window.requestAnimationFrame(rafTick);
  }
  function startRaf() {
    if (rafId !== null || typeof window.requestAnimationFrame !== "function") {
      return;
    }
    rafId = window.requestAnimationFrame(rafTick);
  }

  Object.keys(players).forEach(function (tid) {
    var player = players[tid];
    player.addEventListener("timeupdate", function () { handlePlaybackTick(player, tid); });
    player.addEventListener("loadedmetadata", updateTransportReadout);
    player.addEventListener("play", function () {
      updateTransportReadout();
      startRaf();
    });
    player.addEventListener("pause", function () {
      stopRaf();
      updateTransportReadout();
      handlePlaybackTick(player, tid);
    });
    player.addEventListener("ended", function () {
      stopRaf();
      updateTransportReadout();
      handlePlaybackTick(player, tid);
    });
    player.addEventListener("error", function () {
      stopRaf();
      showAudioError(player.getAttribute("src") || "");
    });
  });

  // Keyboard shortcuts
  function isEditableTarget(target) {
    if (!target) { return false; }
    var tag = (target.tagName || "").toLowerCase();
    return tag === "input" || tag === "textarea" || tag === "select" || target.isContentEditable;
  }

  document.addEventListener("keydown", function (ev) {
    if (ev.key === "Escape") {
      if (isEditableTarget(ev.target)) { ev.target.blur(); }
      toggleShortcuts(false);
      if (exportMenu) { exportMenu.classList.add("hidden"); }
      return;
    }
    if (isEditableTarget(ev.target) || ev.ctrlKey || ev.metaKey || ev.altKey) { return; }
    if (ev.key === "?") {
      ev.preventDefault();
      toggleShortcuts();
      return;
    }
    if (ev.key === "/") {
      if (searchInput) {
        ev.preventDefault();
        setTab("issues");
        searchInput.focus();
      }
      return;
    }
    if (ev.key === "1") { setTab("issues"); return; }
    if (ev.key === "2") { setTab("readalong"); return; }
    if (ev.key === "[") { ev.preventDefault(); nudge(-2); return; }
    if (ev.key === "]") { ev.preventDefault(); nudge(2); return; }
    if (ev.key === " ") {
      ev.preventDefault();
      if (tpPlay) { tpPlay.click(); }
      return;
    }
    if (activeTab !== "issues") { return; }
    var vis = visibleIssueCards();
    var idx = vis.findIndex(function (c) { return c.dataset.issueId === selectedIssueId; });
    if (ev.key === "j" || ev.key === "J" || ev.key === "ArrowDown") {
      ev.preventDefault();
      if (!vis.length) { return; }
      var nextCard = vis[Math.min(vis.length - 1, idx + 1)];
      selectIssueCard(nextCard, true);
      playIssue(nextCard.dataset.issueId || "", false);
    } else if (ev.key === "k" || ev.key === "K" || ev.key === "ArrowUp") {
      ev.preventDefault();
      if (!vis.length) { return; }
      var prevCard = vis[Math.max(0, idx <= 0 ? 0 : idx - 1)];
      selectIssueCard(prevCard, true);
      playIssue(prevCard.dataset.issueId || "", false);
    } else if (ev.key === "Enter" || ev.key === "r" || ev.key === "R") {
      if (selectedIssueId) {
        ev.preventDefault();
        playIssue(selectedIssueId, true);
      }
    } else if (ev.key === "p" || ev.key === "P") {
      if (selectedIssueId) {
        ev.preventDefault();
        toggleStatus(selectedIssueId, "pickup");
      }
    } else if (ev.key === "d" || ev.key === "D") {
      if (selectedIssueId) {
        ev.preventDefault();
        toggleStatus(selectedIssueId, "dismissed");
      }
    } else if (ev.key === "n" || ev.key === "N") {
      var curCard = vis[idx];
      if (curCard) {
        ev.preventDefault();
        var wrap = curCard.querySelector(".issue-note-wrap");
        var inp = curCard.querySelector(".issue-note");
        if (wrap) { wrap.classList.remove("hidden"); }
        if (inp) { inp.focus(); }
      }
    }
  });

  updateTriageUI();
  applyFilters();
  var initialVisible = visibleIssueCards();
  if (initialVisible.length) { selectIssueCard(initialVisible[0], false); }
  updateTransportReadout();
})();
"""


def _render_audio_pool(safe_sources: dict[int, str]) -> str:
    if not safe_sources:
        return ""
    tags = [
        f'<audio preload="metadata" data-track="{index}" '
        f'src="{html.escape(uri, quote=True)}"></audio>'
        for index, uri in sorted(safe_sources.items())
    ]
    return '<div class="audio-pool" hidden>' + "".join(tags) + "</div>"


def _render_issue_prose_html(issue: dict) -> str:
    """Render full sentence context with inline diff highlights or a pause chip."""
    kind = str(issue.get("kind", "") or "")
    book_text = str(issue.get("book_text", "") or "")
    spoken_text = str(issue.get("spoken_text", "") or "")
    context = str(issue.get("context", "") or "")

    if kind == "long_pause":
        dur = float(issue.get("duration", 0.0) or 0.0)
        chip = f'<span class="pause-chip">{dur:.2f}s pause</span>'
        if "context_before" in issue or "context_after" in issue:
            before = str(issue.get("context_before", "") or "")
            after = str(issue.get("context_after", "") or "")
            parts = []
            if before:
                parts.append(f'<span class="prose-ctx">{html.escape(before)}</span>')
            parts.append(chip)
            if after:
                parts.append(f'<span class="prose-ctx">{html.escape(after)}</span>')
            return " ".join(parts)
        if context:
            split_parts = _PAUSE_MARKER_RE.split(context, maxsplit=1)
            if len(split_parts) == 2:
                left = split_parts[0].strip()
                right = split_parts[1].strip()
                parts = []
                if left:
                    parts.append(f'<span class="prose-ctx">{html.escape(left)}</span>')
                parts.append(chip)
                if right:
                    parts.append(f'<span class="prose-ctx">{html.escape(right)}</span>')
                return " ".join(parts)
            return f'<span class="prose-ctx">{html.escape(context)}</span> {chip}'
        return chip

    if "context_before" in issue or "context_after" in issue:
        before = str(issue.get("context_before", "") or "")
        after = str(issue.get("context_after", "") or "")
        if kind == "omission" and book_text:
            diff_core = f'<del class="diff-del">{html.escape(book_text)}</del>'
        elif kind == "insertion" and spoken_text:
            diff_core = f'<ins class="diff-ins">{html.escape(spoken_text)}</ins>'
        else:
            diff_core = _word_diff_html(book_text, spoken_text)
        parts = []
        if before:
            parts.append(f'<span class="prose-ctx">{html.escape(before)}</span>')
        if diff_core:
            parts.append(diff_core)
        if after:
            parts.append(f'<span class="prose-ctx">{html.escape(after)}</span>')
        return " ".join(parts) if parts else html.escape(context)

    if book_text and context and book_text in context and len(book_text) < len(context):
        pos = context.index(book_text)
        before = context[:pos].strip()
        after = context[pos + len(book_text) :].strip()
        diff_core = _word_diff_html(book_text, spoken_text)
        parts = []
        if before:
            parts.append(f'<span class="prose-ctx">{html.escape(before)}</span>')
        if diff_core:
            parts.append(diff_core)
        if after:
            parts.append(f'<span class="prose-ctx">{html.escape(after)}</span>')
        return " ".join(parts)

    if not book_text and spoken_text and context:
        cleaned = _EXTRA_BEFORE_RE.sub("", context).strip()
        ins_html = f'<ins class="diff-ins">{html.escape(spoken_text)}</ins>'
        if cleaned and cleaned != spoken_text:
            return f'{ins_html} <span class="prose-ctx">{html.escape(cleaned)}</span>'
        return ins_html

    diff_html = _word_diff_html(book_text, spoken_text)
    if diff_html:
        return diff_html
    return html.escape(context) if context else ""


def _triage_storage_key(title: str, generated: str, issues: list[dict]) -> str:
    digest = hashlib.sha256()
    digest.update(title.encode("utf-8"))
    digest.update(b"|")
    digest.update(generated.encode("utf-8"))
    for issue in issues:
        digest.update(b"|")
        digest.update(str(issue.get("id", "")).encode("utf-8"))
        digest.update(b":")
        digest.update(str(issue.get("book_time", 0.0)).encode("utf-8"))
    return f"readalign:triage:v1:{digest.hexdigest()[:12]}"


def build_proof_html(
    report: dict,
    issues: list[dict],
    *,
    title: str | None = None,
    audio_sources: dict[int, str] | None = None,
    track_time_offsets: dict[int, float] | None = None,
    trusted_file_uris: set[str] | None = None,
    sentences: list[dict] | None = None,
    granularity: str | None = None,
) -> str:
    """Build a self-contained, XSS-safe Booyaka Instrument v3 HTML proofing workbench."""
    metrics = report_metrics(report)
    page_title = title or report.get("input", {}).get("title") or "readalign Proofing Report"
    generated = str(report.get("generated", "") or "")
    resolved_granularity = (
        str(granularity or report.get("granularity") or "sentence").strip().lower()
    )
    if resolved_granularity not in {"sentence", "word"}:
        resolved_granularity = "sentence"
    sentence_list = list(sentences or [])

    safe_sources: dict[int, str] = {}
    for index, uri in (audio_sources or {}).items():
        checked = _safe_audio_uri(uri, trusted_file_uris=trusted_file_uris)
        if checked is not None:
            safe_sources[int(index)] = checked

    track_names: dict[int, str] = {}
    for item in (*issues, *sentence_list):
        idx = item.get("track_index")
        name = item.get("audio_file")
        if idx is not None and name and int(idx) not in track_names:
            track_names[int(idx)] = str(name)

    offsets = track_time_offsets or {}
    flag_counts: Counter[str] = Counter()
    unique_docs: list[str] = []
    low_asr_total = 0
    for issue in issues:
        flags = issue.get("flags") or [issue.get("kind", "issue")]
        for flag in dict.fromkeys(str(value) for value in flags if value):
            flag_counts[flag] += 1
        doc = str(issue.get("document", "") or "")
        if doc and doc not in unique_docs:
            unique_docs.append(doc)
        if issue.get("low_asr_confidence"):
            low_asr_total += 1

    filter_buttons = [
        f'<button type="button" class="filter-btn active" data-filter="all">'
        f"All ({len(issues)})</button>"
    ]
    for flag, count in sorted(flag_counts.items()):
        label = _KIND_LABELS.get(flag, flag)
        filter_buttons.append(
            f'<button type="button" class="filter-btn" '
            f'data-filter="{html.escape(flag, quote=True)}">'
            f"{html.escape(label)} ({count})</button>"
        )

    chevron_svg = (
        '<svg class="select-chevron" viewBox="0 0 16 16" fill="none" aria-hidden="true">'
        '<path d="M4.25 6.25L8 10l3.75-3.75" stroke="currentColor" stroke-width="1.4" '
        'stroke-linecap="round" stroke-linejoin="round"/>'
        "</svg>"
    )
    doc_select_html = ""
    if len(unique_docs) > 1:
        doc_opts = ['<option value="all">All documents</option>'] + [
            f'<option value="{html.escape(doc, quote=True)}">{html.escape(doc)}</option>'
            for doc in unique_docs
        ]
        doc_select_html = (
            '<span class="select-wrap">'
            '<select id="doc-filter" class="doc-select" aria-label="Filter by document">'
            + "".join(doc_opts)
            + "</select>"
            + chevron_svg
            + "</span>"
        )

    low_asr_hidden = "" if low_asr_total > 0 else " hidden"
    low_asr_checked = " checked" if low_asr_total > 0 else ""
    low_asr_toggle_html = (
        f'<label class="toggle-chip{low_asr_hidden}">'
        '<span class="sw-wrap">'
        f'<input type="checkbox" class="sw-input" id="hide-low-asr"{low_asr_checked}>'
        '<span class="sw-track" aria-hidden="true"><span class="sw-thumb"></span></span>'
        "</span>"
        f"<span>Hide low-ASR noise ({low_asr_total})</span></label>"
    )

    multi_track = len(safe_sources) > 1 or len(track_names) > 1
    rows_html: list[str] = []
    client_issues: list[dict] = []
    for idx, issue in enumerate(issues):
        issue_id = str(issue.get("id") or f"I-{idx + 1:04d}")
        kind = str(issue.get("kind") or "issue")
        flags = [str(value) for value in (issue.get("flags") or [kind])]
        flag_attr = html.escape(" ".join(dict.fromkeys(flags)), quote=True)
        doc = str(issue.get("document", "") or "")
        sent_id = str(issue.get("sentence_id", "") or "")
        location = "#".join(part for part in (doc, sent_id) if part)
        track_idx = int(issue.get("track_index", 0) or 0)
        track_time = max(0.0, float(issue.get("track_time", 0.0) or 0.0))
        seek_time = max(0.0, track_time + float(offsets.get(track_idx, 0.0)))
        duration = max(0.0, float(issue.get("duration", 0.0) or 0.0))
        audio_file = str(issue.get("audio_file", "") or "")
        low_asr = bool(issue.get("low_asr_confidence"))

        micro_label = _KIND_MICRO_LABELS.get(kind, kind.upper())
        if kind == "long_pause":
            micro_label = f"PAUSE {duration:.2f}s"

        meta_parts: list[str] = []
        if location:
            meta_parts.append(f"<span>{html.escape(location)}</span>")
        if "drift" in issue:
            meta_parts.append(f'<span>drift {float(issue["drift"]):.2f}s</span>')
        if "confidence" in issue:
            meta_parts.append(f'<span>conf {float(issue["confidence"]):.0%}</span>')
        if issue.get("asr_confidence") is not None:
            meta_parts.append(f'<span>asr {float(issue["asr_confidence"]):.0%}</span>')
        if low_asr:
            meta_parts.append(
                '<span class="low-asr-tag" title="ASR word probability below threshold">'
                "Low ASR conf.</span>"
            )
        if multi_track and audio_file:
            meta_parts.append(f"<span>{html.escape(audio_file)}</span>")

        prose_html = _render_issue_prose_html(issue)
        esc_id = html.escape(issue_id, quote=True)
        esc_kind = html.escape(kind, quote=True)
        esc_doc = html.escape(doc, quote=True)
        seek_btn = (
            f'<button type="button" class="seek-btn" data-track="{track_idx}" '
            f'data-time="{seek_time:.3f}" data-duration="{duration:.3f}" '
            f'data-issue-id="{esc_id}">&#9654; {html.escape(format_clock(seek_time))}</button>'
        )
        rows_html.append(
            f'<article class="issue" data-issue-id="{esc_id}" data-kind="{esc_kind}" '
            f'data-flags="{flag_attr}" data-doc="{esc_doc}" '
            f'data-low-asr="{"true" if low_asr else "false"}" '
            f'data-track="{track_idx}" data-time="{seek_time:.3f}" '
            f'data-duration="{duration:.3f}" data-triage="open">'
            f'<div class="issue-left">{seek_btn}'
            f'<div class="issue-id-row">'
            f'<span class="issue-id">{html.escape(issue_id)}</span>'
            f'<span class="micro-kind micro-{esc_kind}">{html.escape(micro_label)}</span>'
            "</div></div>"
            f'<div class="issue-center">'
            f'<div class="issue-prose">{prose_html}</div>'
            f'<div class="issue-meta">{"".join(meta_parts)}</div>'
            f'<div class="issue-note-wrap hidden">'
            f'<input type="text" class="issue-note" data-issue-id="{esc_id}" '
            'placeholder="Add pickup note..." aria-label="Pickup note">'
            "</div></div>"
            '<div class="issue-actions">'
            f'<button type="button" class="act-btn" data-action="pickup" '
            f'data-issue-id="{esc_id}" title="Mark as pickup (P)">Pickup</button>'
            f'<button type="button" class="act-btn" data-action="dismiss" '
            f'data-issue-id="{esc_id}" title="Dismiss issue (D)">Dismiss</button>'
            f'<button type="button" class="act-btn" data-action="note" '
            f'data-issue-id="{esc_id}" title="Toggle note (N)">Note</button>'
            "</div>"
            "</article>"
        )
        client_issues.append(
            {
                "id": issue_id,
                "kind": kind,
                "document": doc,
                "sentence_id": sent_id,
                "track_index": track_idx,
                "audio_file": audio_file,
                "book_time": round(float(issue.get("book_time", 0.0) or 0.0), 3),
                "track_time": round(track_time, 3),
                "seek_time": round(seek_time, 3),
                "duration": round(duration, 3),
                "book_text": str(issue.get("book_text", "") or ""),
                "spoken_text": str(issue.get("spoken_text", "") or ""),
                "context": str(issue.get("context", "") or ""),
                "asr_confidence": issue.get("asr_confidence"),
                "low_asr_confidence": low_asr,
            }
        )

    client_sentences: list[dict] = []
    for sent in sentence_list:
        t_idx = int(sent.get("track_index", 0) or 0)
        t_time = max(0.0, float(sent.get("track_time", 0.0) or 0.0))
        t_offset = float(offsets.get(t_idx, 0.0))
        s_seek = max(0.0, t_time + t_offset)
        sent_item: dict = {
            "id": str(sent.get("id", "")),
            "document": str(sent.get("document", "")),
            "doc_index": int(sent.get("doc_index", 0) or 0),
            "text": str(sent.get("text", "")),
            "track_index": t_idx,
            "audio_file": str(sent.get("audio_file", "")),
            "book_time": round(float(sent.get("book_time", 0.0) or 0.0), 3),
            "track_time": round(t_time, 3),
            "seek_time": round(s_seek, 3),
            "duration": round(max(0.0, float(sent.get("duration", 0.0) or 0.0)), 3),
        }
        raw_words = sent.get("w")
        if isinstance(raw_words, list) and raw_words:
            words_out: list[list] = []
            for tw in raw_words:
                if isinstance(tw, (list, tuple)) and len(tw) >= 3:
                    w_start = max(0.0, float(tw[1]) + t_offset)
                    w_end = max(w_start, float(tw[2]) + t_offset)
                    words_out.append([str(tw[0]), round(w_start, 3), round(w_end, 3)])
            if words_out:
                sent_item["w"] = words_out
        client_sentences.append(sent_item)

    is_word_sync = resolved_granularity == "word" or any(bool(s.get("w")) for s in client_sentences)
    ra_sync_cls = "ra-sync-badge is-word" if is_word_sync else "ra-sync-badge"
    ra_sync_label = "Word-by-word sync" if is_word_sync else "Sentence sync"

    default_tab = "readalong" if (not issues and client_sentences) else "issues"
    issues_tab_cls = "seg-tab active" if default_tab == "issues" else "seg-tab"
    ra_tab_cls = "seg-tab active" if default_tab == "readalong" else "seg-tab"
    issues_view_cls = "" if default_tab == "issues" else " hidden"
    ra_view_cls = "" if default_tab == "readalong" else " hidden"

    track_options = [
        f'<option value="{idx}">{html.escape(track_names.get(idx) or f"Track {idx}")}</option>'
        for idx in sorted(safe_sources)
    ]
    track_select_html = (
        '<span class="select-wrap">'
        '<select id="tp-track" class="track-select" aria-label="Audio track">'
        + "".join(track_options)
        + "</select>"
        + chevron_svg
        + "</span>"
        if len(safe_sources) > 1
        else ""
    )

    if rows_html:
        all_low_asr_hidden = low_asr_total == len(issues)
        if all_low_asr_hidden:
            noun = (
                "item is a low-confidence ASR guess"
                if low_asr_total == 1
                else "items are low-confidence ASR guesses"
            )
            empty_filter_msg = (
                f"All {low_asr_total} flagged {noun} (likely transcriber noise). "
                "Uncheck 'Hide low-ASR noise' above to inspect them, "
                "or re-run with a larger Whisper model."
            )
        else:
            empty_filter_msg = "No issues match the active filters."
        issue_list_cls = "issue-list hidden" if all_low_asr_hidden else "issue-list"
        empty_filter_cls = "empty" if all_low_asr_hidden else "empty hidden"
        body_list = (
            f'<div class="{issue_list_cls}" id="issue-list">'
            + "".join(rows_html)
            + "</div>"
            + f'<div class="{empty_filter_cls}" id="filter-empty">'
            + html.escape(empty_filter_msg, quote=False)
            + "</div>"
        )
    else:
        body_list = '<div class="empty">No flagged issues found.</div>'
    drift_cls = "metric-ok" if metrics["within_threshold"] else "metric-warn"
    drift_status = "within" if metrics["within_threshold"] else "over"
    sync_pill_cls = "pill pill-ok" if metrics["within_threshold"] else "pill pill-warn"
    sync_pill_label = "Sync ok" if metrics["within_threshold"] else "Drift over"
    generated_html = (
        f'<div class="generated-meta">Generated {html.escape(generated)}</div>'
        if generated
        else ""
    )

    state_payload = {
        "granularity": resolved_granularity,
        "meta": {
            "title": page_title,
            "generated": generated,
            "default_tab": default_tab,
            "storage_key": _triage_storage_key(page_title, generated, client_issues),
        },
        "tracks": [
            {"index": idx, "label": track_names.get(idx) or f"Track {idx}", "uri": uri}
            for idx, uri in sorted(safe_sources.items())
        ],
        "issues": client_issues,
        "sentences": client_sentences,
        "kindColors": _KIND_COLORS,
    }

    cov_pct = max(0.0, min(100.0, float(metrics["coverage_rate"]) * 100.0))
    cov_fill_cls = "mini-meter-fill" if cov_pct >= 90.0 else "mini-meter-fill is-warn"
    return (
        "<!doctype html>\n"
        '<html lang="en">\n'
        "<head>\n"
        '<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
        f"<title>{html.escape(page_title)}</title>\n"
        f"<style>{_CSS}</style>\n"
        "</head>\n"
        "<body>\n"
        '<header class="studio-header">\n'
        '<div class="header-inner">\n'
        '<div class="header-row">\n'
        '<div class="title-group">'
        '<div class="brand-row">'
        f"{_BOOYAKA_EMBLEM_SVG}"
        f"<h1>{html.escape(page_title)}</h1>"
        f'<span class="brand-ver">v{html.escape(__version__)}</span>'
        f'<span class="{sync_pill_cls}">'
        f'<span class="pill-dot"></span>{html.escape(sync_pill_label)}</span>'
        f"</div>{generated_html}</div>\n"
        '<div class="header-controls">\n'
        '<div class="seg-tabs" role="tablist" aria-label="Workbench view">'
        f'<button type="button" class="{issues_tab_cls}" role="tab" '
        f'aria-selected="{"true" if default_tab == "issues" else "false"}" '
        f'data-tab="issues">Issues ({len(issues)})</button>'
        f'<button type="button" class="{ra_tab_cls}" role="tab" '
        f'aria-selected="{"true" if default_tab == "readalong" else "false"}" '
        f'data-tab="readalong">Read-Along ({len(client_sentences)})</button>'
        "</div>\n"
        '<div class="header-right-tools">\n'
        '<div class="export-wrap">'
        '<button type="button" class="hdr-btn" data-action="toggle-export">'
        'Export Pickups <span class="count-pill" id="export-pickup-badge">0</span></button>'
        '<div class="export-menu hidden" id="export-menu" role="menu">'
        '<button type="button" class="export-item" data-export="md">'
        '<span>Confirmed Pickups</span><span class="export-ext">.md</span></button>'
        '<button type="button" class="export-item" data-export="csv">'
        '<span>Confirmed Pickups</span><span class="export-ext">.csv</span></button>'
        '<button type="button" class="export-item" data-export="reaper">'
        '<span>Reaper Markers</span><span class="export-ext">.csv</span></button>'
        "</div></div>\n"
        '<button type="button" class="hdr-btn" data-action="toggle-shortcuts" '
        'title="Keyboard shortcuts (?)">?</button>\n'
        '<button type="button" class="hdr-btn" data-action="toggle-theme" '
        'title="Switch light/dark theme">Dark</button>\n'
        "</div>\n"
        "</div>\n"
        "</div>\n"
        '<div class="metric-bar" aria-label="Summary metrics">\n'
        '<span class="metric-seg"><span class="metric-k">COVERAGE</span>'
        f'<span class="metric-v">{metrics["coverage_rate"]:.1%}</span>'
        f'<span class="mini-meter" aria-hidden="true">'
        f'<span class="{cov_fill_cls}" style="width:{cov_pct:.1f}%"></span></span>'
        f'<span class="metric-sub">({metrics["aligned"]}/{metrics["sentences"]})</span></span>\n'
        '<span class="metric-seg"><span class="metric-k">TOKEN MATCH</span>'
        f'<span class="metric-v">{metrics["token_match_rate"]:.1%}</span>'
        f'<span class="metric-sub">({metrics["interpolated"]} interp.)</span></span>\n'
        '<span class="metric-seg"><span class="metric-k">DRIFT</span>'
        f'<span class="metric-v {drift_cls}">{metrics["max_drift"]:.2f}s / '
        f'{metrics["p95_drift"]:.2f}s</span>'
        f'<span class="metric-sub">({drift_status} {metrics["drift_threshold"]:.2f}s)</span>'
        "</span>\n"
        '<span class="metric-seg"><span class="metric-k">ISSUES</span>'
        f'<span class="metric-v">{len(issues)}</span>'
        '<span class="metric-sub">(<span id="triage-pickup-count">0</span> pickup / '
        '<span id="triage-dismissed-count">0</span> dismissed / '
        f'<span id="triage-open-count">{len(issues)}</span> open)</span></span>\n'
        "</div>\n"
        "</div>\n"
        "</header>\n"
        '<main class="workspace">\n'
        f'<section id="view-issues" class="{issues_view_cls.strip()}">\n'
        '<div class="toolbar toolbar-stacked">\n'
        '<div class="toolbar-row">\n'
        f'<div class="filter-group">{"".join(filter_buttons)}</div>\n'
        '<input id="search-input" class="search" type="search" placeholder="Search... (/)">\n'
        "</div>\n"
        '<div class="toolbar-row">\n'
        '<div class="filter-group">'
        '<button type="button" class="triage-btn active" data-triage-filter="all">All</button>'
        '<button type="button" class="triage-btn" data-triage-filter="open">Open</button>'
        '<button type="button" class="triage-btn" data-triage-filter="pickup">Pickup</button>'
        '<button type="button" class="triage-btn" data-triage-filter="dismissed">'
        "Dismissed</button>"
        "</div>\n"
        f"{low_asr_toggle_html}\n"
        f"{doc_select_html}\n"
        "</div>\n"
        "</div>\n"
        f'<section id="issues">{body_list}</section>\n'
        "</section>\n"
        f'<section id="view-readalong" class="{ra_view_cls.strip()}">\n'
        '<div class="toolbar">'
        '<div id="ra-chapters" class="ra-chapters"></div>'
        f'<span class="{ra_sync_cls}" id="ra-sync-badge">{ra_sync_label}</span>'
        '<label class="toggle-chip">'
        '<span class="sw-wrap">'
        '<input type="checkbox" class="sw-input" id="ra-autoscroll" checked>'
        '<span class="sw-track" aria-hidden="true"><span class="sw-thumb"></span></span>'
        "</span>"
        "<span>Auto-scroll</span></label>"
        "</div>\n"
        '<div id="readalong-list"></div>\n'
        "</section>\n"
        '<div class="workbench-footer">'
        "<span>Booyaka101 \u00b7 Local-first proofing workbench \u00b7 Press ? for shortcuts</span>"
        f"<span>readalign v{html.escape(__version__)}</span>"
        "</div>\n"
        "</main>\n"
        f"{_render_audio_pool(safe_sources)}\n"
        '<div class="shortcuts-popover hidden" id="shortcuts-popover" role="dialog" '
        'aria-label="Keyboard shortcuts">\n'
        '<h2><span>Keyboard Shortcuts</span>'
        '<button type="button" class="act-btn" id="shortcuts-close">Close</button></h2>\n'
        '<div class="shortcut-row"><span>Play / Pause</span><kbd>Space</kbd></div>\n'
        '<div class="shortcut-row"><span>Next / Prev issue</span><span><kbd>J</kbd> / '
        "<kbd>K</kbd></span></div>\n"
        '<div class="shortcut-row"><span>Replay clip</span><kbd>R</kbd></div>\n'
        '<div class="shortcut-row"><span>Toggle Pickup / Dismiss</span><span><kbd>P</kbd> / '
        "<kbd>D</kbd></span></div>\n"
        '<div class="shortcut-row"><span>Edit note</span><kbd>N</kbd></div>\n'
        '<div class="shortcut-row"><span>Nudge -2s / +2s</span><span><kbd>[</kbd> / '
        "<kbd>]</kbd></span></div>\n"
        '<div class="shortcut-row"><span>Search issues</span><kbd>/</kbd></div>\n'
        '<div class="shortcut-row"><span>Switch tabs</span><span><kbd>1</kbd> / '
        "<kbd>2</kbd></span></div>\n"
        '<div class="shortcut-row"><span>Close menu / popover</span><kbd>Esc</kbd></div>\n'
        "</div>\n"
        '<footer class="transport-bar" aria-label="Audio transport">\n'
        '<div class="transport-error hidden" id="transport-error" role="alert">'
        '<span id="transport-error-msg"></span>'
        '<button type="button" class="act-btn" id="transport-error-dismiss">Dismiss</button>'
        "</div>\n"
        '<div class="transport-inner">\n'
        '<button type="button" class="tp-btn primary" id="tp-play">Play</button>\n'
        '<button type="button" class="tp-btn" id="tp-replay" title="Replay clip (R)">'
        "Replay</button>\n"
        '<button type="button" class="tp-btn" id="tp-back" title="Back 2s ([)">-2s</button>\n'
        '<button type="button" class="tp-btn" id="tp-fwd" title="Forward 2s (])">+2s</button>\n'
        '<button type="button" class="tp-btn clip-on" id="tp-mode" '
        'title="Auto-pause after clip window">Clip</button>\n'
        '<div class="scrubber-col">'
        '<div class="scrubber-meta">'
        '<span class="tp-label" id="tp-label">Ready</span>'
        '<span class="tp-time" id="tp-time">0:00:00.000 / 0:00:00.000</span>'
        "</div>"
        '<div class="scrubber" id="tp-scrubber" role="slider" tabindex="0" '
        'aria-label="Audio position" aria-valuemin="0" aria-valuenow="0" aria-valuemax="0">'
        '<div class="scrubber-clip hidden" id="tp-clip-band"></div>'
        '<div class="scrubber-fill" id="tp-fill"></div>'
        '<div class="scrubber-thumb" id="tp-thumb"></div>'
        "</div></div>\n"
        '<span class="select-wrap">'
        '<select id="tp-rate" class="rate-select" aria-label="Playback speed">'
        '<option value="0.75">0.75x</option>'
        '<option value="1" selected>1x</option>'
        '<option value="1.25">1.25x</option>'
        '<option value="1.5">1.5x</option>'
        '<option value="2">2x</option>'
        "</select>"
        f"{chevron_svg}"
        "</span>\n"
        f"{track_select_html}\n"
        "</div>\n"
        "</footer>\n"
        '<script id="readalign-data" type="application/json">'
        f"{_json_for_script(state_payload)}</script>\n"
        f"<script>{_JS}</script>\n"
        "</body>\n"
        "</html>\n"
    )


def write_proof_report(
    path: str,
    *,
    package: EpubPackage,
    result: AlignmentResult,
    tracks: list[AudioTrack],
    asr_words: list[Word],
    report: dict,
    drift_threshold: float = 2.5,
    audio_sources: dict[int, str] | None = None,
) -> str:
    """Write the interactive HTML proofing report for an alignment result atomically."""
    doc_hrefs = {idx: doc.href for idx, doc in enumerate(package.docs)}
    granularity = str(report.get("granularity") or "sentence").strip().lower()
    issues = _collect_report_issues(
        package, result, tracks, asr_words, report, drift_threshold=drift_threshold
    )
    sentences = _collect_readalong_sentences(
        result, tracks, doc_hrefs, granularity=granularity
    )

    resolved_audio: dict[int, str]
    track_time_offsets: dict[int, float] | None = None
    trusted_file_uris: set[str] | None = None
    if audio_sources is None:
        base_dir = os.path.dirname(os.path.abspath(path))
        resolved_audio = {}
        trusted_file_uris = set()
        for track in tracks:
            uri = local_audio_uri(track.source, base_dir)
            resolved_audio[track.index] = uri
            if uri.lower().startswith("file:"):
                trusted_file_uris.add(uri)
    else:
        resolved_audio = audio_sources
        # Explicit audio sources target split segment files (0-based), while issue and
        # sentence track_time already include track.source_offset.
        neg_offsets = {
            track.index: -float(track.source_offset)
            for track in tracks
            if float(track.source_offset) > 0
        }
        if neg_offsets:
            track_time_offsets = neg_offsets

    page = build_proof_html(
        report,
        issues,
        title=package.title(),
        audio_sources=resolved_audio,
        track_time_offsets=track_time_offsets,
        trusted_file_uris=trusted_file_uris,
        sentences=sentences,
        granularity=granularity,
    )
    ensure_directory(os.path.dirname(os.path.abspath(path)), "proof report directory")
    write_text(path, page)
    return path


def _fallback_report(analysis: dict) -> dict:
    summary = analysis.get("summary", {})
    checked = int(summary.get("sentences_checked", 0) or 0)
    skipped = int(summary.get("skipped_sentences", 0) or 0)
    total = checked + skipped
    return {
        "input": {"title": "readalign Proofing Report"},
        "coverage": {
            "sentences": total,
            "aligned": checked,
            "unaligned": skipped,
            "interpolated": 0,
            "low_confidence": 0,
            "token_match_rate": 0.0,
        },
        "drift": {
            "threshold": float(summary.get("long_pause_seconds", 2.5) or 2.5),
            "max": 0.0,
            "p95": 0.0,
            "within_threshold": True,
        },
        "unaligned_regions": [],
    }


def _needs_legacy_source_offset(analysis: dict, track: dict, src_offset: float) -> bool:
    """Detect legacy analysis dicts whose track_time omitted track.source_offset."""
    idx = int(track["index"])
    t_offset = float(track.get("offset", 0.0) or 0.0)
    track_issues = [
        item for item in analysis.get("issues", []) if int(item.get("track_index", -1)) == idx
    ]
    if not track_issues:
        return False
    for item in track_issues:
        if "source_offset" in item:
            return False
        b_time = float(item.get("book_time", 0.0) or 0.0)
        t_time = float(item.get("track_time", 0.0) or 0.0)
        seg_time = max(0.0, b_time - t_offset)
        if abs(t_time - (seg_time + src_offset)) < 0.05:
            return False
    return True


def write_proof_bundle(
    out_dir: str,
    analysis: dict,
    *,
    report: dict | None = None,
    daw: str = "reaper",
    audio_sources: dict[int, str] | None = None,
    sentences: list[dict] | None = None,
    include_low_confidence: bool = False,
) -> dict[str, str]:
    """Atomically write JSON, Markdown, CSV, DAW marker, and HTML proofing artifacts."""
    daw_key = _normalize_daw(daw)
    marker_ext = "txt" if daw_key == "protools" else "csv"
    ensure_directory(out_dir, "proof bundle directory")

    json_path = os.path.join(out_dir, "proof-report.json")
    md_path = os.path.join(out_dir, "pickups.md")
    csv_path = os.path.join(out_dir, "pickups.csv")
    markers_path = os.path.join(out_dir, f"markers-{daw_key}.{marker_ext}")
    html_path = os.path.join(out_dir, "proof.html")

    payload = {
        "analysis": analysis,
        **({"report": report} if report is not None else {}),
    }
    resolved_audio: dict[int, str]
    track_time_offsets: dict[int, float] | None = None
    trusted_file_uris: set[str] | None = None
    if audio_sources is None:
        resolved_audio = {}
        track_time_offsets = {}
        trusted_file_uris = set()
        for track in analysis.get("tracks", []):
            if "index" not in track:
                continue
            idx = int(track["index"])
            source = track.get("source")
            if source:
                uri = local_audio_uri(str(source), out_dir)
                resolved_audio[idx] = uri
                if uri.lower().startswith("file:"):
                    trusted_file_uris.add(uri)
                src_offset = float(track.get("source_offset", 0.0) or 0.0)
                if src_offset > 0 and _needs_legacy_source_offset(analysis, track, src_offset):
                    track_time_offsets[idx] = src_offset
            elif track.get("href"):
                resolved_audio[idx] = str(track["href"])
    else:
        resolved_audio = audio_sources

    resolved_sentences = sentences if sentences is not None else analysis.get("sentences")
    inferred_granularity = analysis.get("granularity")
    if (
        not inferred_granularity
        and resolved_sentences
        and any(s.get("w") for s in resolved_sentences)
    ):
        inferred_granularity = "word"
    write_text(json_path, json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    write_text(
        md_path,
        export_pickups_markdown(analysis, include_low_confidence=include_low_confidence),
    )
    write_text(
        csv_path,
        export_pickups_csv(analysis, include_low_confidence=include_low_confidence),
    )
    write_text(
        markers_path,
        export_daw_markers(
            analysis, daw=daw_key, include_low_confidence=include_low_confidence
        ),
    )
    write_text(
        html_path,
        build_proof_html(
            report if report is not None else _fallback_report(analysis),
            analysis.get("issues", []),
            audio_sources=resolved_audio,
            track_time_offsets=track_time_offsets or None,
            trusted_file_uris=trusted_file_uris,
            sentences=resolved_sentences,
            granularity=inferred_granularity,
        ),
    )

    return {
        "json": json_path,
        "markdown": md_path,
        "csv": csv_path,
        "markers": markers_path,
        "html": html_path,
    }
