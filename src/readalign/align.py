"""Match the ebook's words to the narration's words and time every sentence.

The book and the transcript are both reduced to normalised tokens, then aligned with a two-stage
scheme: unique shared n-grams pin the two streams together at thousands of anchor points, and
only the small regions between anchors go through a real diff. That is what keeps a 20-hour book
inside a few hundred megabytes; a single global dynamic-programming matrix over 200k x 200k
tokens is what makes the older tools in this space fall over.
"""

from __future__ import annotations

import bisect
import difflib
import fnmatch
import json
import math
import os
import posixpath
from collections import defaultdict
from dataclasses import dataclass, field
from urllib.parse import unquote

from .asr import Word
from .audio import AudioTrack
from .epub import Sentence
from .errors import AlignmentError, InputError
from .textnorm import tokenize_words

#: n-gram lengths tried when pinning two regions together, longest (most reliable) first.
ANCHOR_SIZES = (10, 7, 5, 4, 3)

#: Regions at or below this size go straight to the diff instead of being anchored further.
SMALL_REGION = 3000

#: Above this many cells a diff is refused; the region is reported as unaligned instead.
MAX_DIFF_CELLS = 40_000_000

#: Minimum share of a sentence's tokens that must match for it to count as confidently timed.
CONFIDENT = 0.5


@dataclass
class TimedWord:
    """One timed word inside a sentence, in absolute book time."""

    word_index: int
    text: str
    start: float
    end: float
    track_index: int
    interpolated: bool = False
    fragment_id: str = ""


@dataclass
class TimedSentence:
    sentence: Sentence
    start: float
    end: float
    confidence: float
    track_index: int
    interpolated: bool = False
    #: Seconds the start could be out by: the width of the gap an unmatched sentence was
    #: placed inside, or how far a start had to be pushed to keep the order. A sentence
    #: anchored on its own narrated words has a drift of zero.
    drift: float = 0.0
    clamped: bool = False
    word_timings: list[TimedWord] = field(default_factory=list)


@dataclass
class AlignmentResult:
    timed: list[TimedSentence] = field(default_factory=list)
    skipped: list[Sentence] = field(default_factory=list)
    trimmed_head: int = 0
    trimmed_tail: int = 0
    unaligned_regions: list[dict] = field(default_factory=list)
    matched_tokens: int = 0
    book_tokens: int = 0
    asr_tokens: int = 0
    warnings: list[str] = field(default_factory=list)
    token_pairs: list[tuple[int, int]] = field(default_factory=list)


def _unique_ngram_anchors(
    book: list[str], asr: list[str], region: tuple[int, int, int, int], size: int
) -> list[tuple[int, int]]:
    """Positions where one n-gram occurs exactly once on each side of the region."""
    book_start, book_end, asr_start, asr_end = region
    if book_end - book_start < size or asr_end - asr_start < size:
        return []
    book_index: dict[tuple[str, ...], list[int]] = defaultdict(list)
    for position in range(book_start, book_end - size + 1):
        book_index[tuple(book[position: position + size])].append(position)
    asr_index: dict[tuple[str, ...], list[int]] = defaultdict(list)
    for position in range(asr_start, asr_end - size + 1):
        asr_index[tuple(asr[position: position + size])].append(position)
    pairs = [
        (positions[0], asr_index[key][0])
        for key, positions in book_index.items()
        if len(positions) == 1 and len(asr_index.get(key, ())) == 1
    ]
    pairs.sort()
    return pairs


def _longest_increasing(pairs: list[tuple[int, int]], size: int) -> list[tuple[int, int]]:
    """Longest chain of anchors that is strictly increasing and non-overlapping on both sides."""
    tails: list[int] = []
    chain_index: list[int] = []
    parents: list[int] = [-1] * len(pairs)
    for position, (_, asr_position) in enumerate(pairs):
        slot = bisect.bisect_left(tails, asr_position)
        if slot == len(tails):
            tails.append(asr_position)
            chain_index.append(position)
        else:
            tails[slot] = asr_position
            chain_index[slot] = position
        parents[position] = chain_index[slot - 1] if slot else -1
    chain: list[tuple[int, int]] = []
    cursor = chain_index[-1] if chain_index else -1
    while cursor >= 0:
        chain.append(pairs[cursor])
        cursor = parents[cursor]
    chain.reverse()
    kept: list[tuple[int, int]] = []
    for book_position, asr_position in chain:
        if kept and (book_position < kept[-1][0] + size or asr_position < kept[-1][1] + size):
            continue
        kept.append((book_position, asr_position))
    return kept


def _diff_pairs(
    book: list[str], asr: list[str], region: tuple[int, int, int, int]
) -> list[tuple[int, int]]:
    book_start, book_end, asr_start, asr_end = region
    matcher = difflib.SequenceMatcher(
        None, book[book_start:book_end], asr[asr_start:asr_end], autojunk=False
    )
    pairs: list[tuple[int, int]] = []
    for book_offset, asr_offset, length in matcher.get_matching_blocks():
        pairs.extend(
            (book_start + book_offset + step, asr_start + asr_offset + step)
            for step in range(length)
        )
    return pairs


def align_tokens(
    book: list[str], asr: list[str]
) -> tuple[list[tuple[int, int]], list[tuple[int, int, int, int]]]:
    """Align two token streams, returning matched pairs and the regions left unaligned."""
    pairs: list[tuple[int, int]] = []
    unaligned: list[tuple[int, int, int, int]] = []
    stack = [(0, len(book), 0, len(asr))]
    while stack:
        region = stack.pop()
        book_start, book_end, asr_start, asr_end = region
        book_size, asr_size = book_end - book_start, asr_end - asr_start
        if book_size <= 0 or asr_size <= 0:
            continue
        if book_size <= SMALL_REGION and asr_size <= SMALL_REGION:
            pairs.extend(_diff_pairs(book, asr, region))
            continue
        chain: list[tuple[int, int]] = []
        used_size = 0
        for size in ANCHOR_SIZES:
            candidates = _unique_ngram_anchors(book, asr, region, size)
            chain = _longest_increasing(candidates, size)
            if chain:
                used_size = size
                break
        if not chain:
            if book_size * asr_size <= MAX_DIFF_CELLS:
                pairs.extend(_diff_pairs(book, asr, region))
            else:
                unaligned.append(region)
            continue
        cursor_book, cursor_asr = book_start, asr_start
        for anchor_book, anchor_asr in chain:
            stack.append((cursor_book, anchor_book, cursor_asr, anchor_asr))
            pairs.extend(
                (anchor_book + step, anchor_asr + step) for step in range(used_size)
            )
            cursor_book, cursor_asr = anchor_book + used_size, anchor_asr + used_size
        stack.append((cursor_book, book_end, cursor_asr, asr_end))
    pairs.sort()
    return pairs, unaligned


def _track_for(tracks: list[AudioTrack], moment: float) -> AudioTrack:
    for track in tracks:
        if moment < track.end:
            return track
    return tracks[-1]


def _excerpt(raw: list[str], start: int, end: int, limit: int = 12) -> str:
    """A short human-readable preview of one unaligned stretch, for the report."""
    words = raw[max(0, start): max(0, start, end)]
    if len(words) <= limit:
        return " ".join(words)
    return " ".join(words[:limit]) + " ..."


def _is_finite_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def load_chapter_map(path: str) -> list[dict]:
    """Load and validate a JSON chapter map pinning documents to audio tracks or windows."""
    if not os.path.exists(path):
        raise InputError(f"chapter map not found: {path}")
    if os.path.isdir(path):
        raise InputError(f"chapter map points at a directory: {path}")
    try:
        with open(path, encoding="utf-8") as handle:
            raw = json.load(handle)
    except OSError as exc:
        raise InputError(f"cannot read chapter map {path}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise InputError(f"chapter map {path} is not valid JSON: {exc}") from exc

    if isinstance(raw, list):
        entries = raw
    elif isinstance(raw, dict) and isinstance(raw.get("chapters"), list):
        entries = raw["chapters"]
    else:
        raise InputError(
            f"chapter map {path} must be a JSON list or an object with a 'chapters' list"
        )

    normalized: list[dict] = []
    for index, entry in enumerate(entries):
        if not isinstance(entry, dict):
            raise InputError(f"chapter map entry {index} must be a JSON object")
        rule: dict = {}

        has_doc = "document" in entry
        has_doc_index = "doc_index" in entry
        if not has_doc and not has_doc_index:
            raise InputError(
                f"chapter map entry {index} must specify 'document' or 'doc_index'"
            )
        if has_doc:
            doc = entry["document"]
            if not isinstance(doc, str) or not doc.strip():
                raise InputError(
                    f"chapter map entry {index}: 'document' must be a non-empty string"
                )
            rule["document"] = doc.strip()
        if has_doc_index:
            doc_index = entry["doc_index"]
            if isinstance(doc_index, bool) or not isinstance(doc_index, int) or doc_index < 0:
                raise InputError(
                    f"chapter map entry {index}: 'doc_index' must be a non-negative integer"
                )
            rule["doc_index"] = doc_index

        skip = entry.get("skip", False)
        if not isinstance(skip, bool):
            raise InputError(f"chapter map entry {index}: 'skip' must be a boolean")
        rule["skip"] = skip

        has_audio = "audio" in entry and entry["audio"] is not None
        has_track = "track" in entry and entry["track"] is not None
        if has_audio:
            audio = entry["audio"]
            if isinstance(audio, bool) or not isinstance(audio, (str, int)):
                raise InputError(
                    f"chapter map entry {index}: 'audio' must be a filename string or track index"
                )
            if isinstance(audio, str):
                if not audio.strip():
                    raise InputError(
                        f"chapter map entry {index}: 'audio' must not be empty"
                    )
                rule["audio"] = audio.strip()
            else:
                if audio < 1:
                    raise InputError(
                        f"chapter map entry {index}: 'audio' track index must be >= 1"
                    )
                rule["audio"] = audio
        if has_track:
            track = entry["track"]
            if isinstance(track, bool) or not isinstance(track, int) or track < 1:
                raise InputError(
                    f"chapter map entry {index}: 'track' must be a positive integer"
                )
            rule["track"] = track

        has_start = "start" in entry and entry["start"] is not None
        has_end = "end" in entry and entry["end"] is not None
        if has_start:
            start = entry["start"]
            if not _is_finite_number(start) or start < 0:
                raise InputError(
                    f"chapter map entry {index}: 'start' must be a finite non-negative number"
                )
            rule["start"] = float(start)
        if has_end:
            end = entry["end"]
            if not _is_finite_number(end) or end <= 0:
                raise InputError(
                    f"chapter map entry {index}: 'end' must be a finite positive number"
                )
            rule["end"] = float(end)
        if "start" in rule and "end" in rule and rule["end"] <= rule["start"]:
            raise InputError(
                f"chapter map entry {index}: 'end' ({rule['end']}) must be greater than "
                f"'start' ({rule['start']})"
            )

        if not skip and not (has_audio or has_track or has_start or has_end):
            raise InputError(
                f"chapter map entry {index} must set 'skip: true' or pin 'audio', 'track', "
                "or a 'start'/'end' window"
            )
        normalized.append(rule)
    return normalized


def _match_chapter_rule(
    doc_index: int, doc_hrefs: dict[int, str] | None, chapter_map: list[dict]
) -> tuple[int, dict] | None:
    href = doc_hrefs.get(doc_index) if doc_hrefs else None
    candidates: tuple[str, ...] = ()
    if href:
        norm = href.replace("\\", "/")
        decoded = unquote(norm)
        candidates = (
            norm.casefold(),
            decoded.casefold(),
            posixpath.basename(decoded).casefold(),
        )
    for rule_index, rule in enumerate(chapter_map):
        if "doc_index" in rule and rule["doc_index"] == doc_index:
            return rule_index, rule
        if "document" in rule and candidates:
            pattern = rule["document"].replace("\\", "/").casefold()
            if any(fnmatch.fnmatchcase(candidate, pattern) for candidate in candidates):
                return rule_index, rule
    return None


def _resolve_track_window(
    rule: dict, tracks: list[AudioTrack]
) -> tuple[float, float, list[AudioTrack]]:
    pinned_track: AudioTrack | None = None
    selector = rule.get("track")
    if selector is None and isinstance(rule.get("audio"), int):
        selector = rule["audio"]
    if selector is not None:
        pinned_track = next((track for track in tracks if track.index == selector), None)
        if pinned_track is None:
            raise AlignmentError(f"chapter map references missing audio track index {selector}")
    elif isinstance(rule.get("audio"), str):
        pattern = rule["audio"].replace("\\", "/").casefold()
        for track in tracks:
            names = (
                os.path.basename(track.source).casefold(),
                track.source.replace("\\", "/").casefold(),
                track.href.replace("\\", "/").casefold(),
                posixpath.basename(track.href).casefold(),
            )
            if pattern in names or any(fnmatch.fnmatchcase(name, pattern) for name in names):
                pinned_track = track
                break
        if pinned_track is None:
            raise AlignmentError(
                f"chapter map references missing audio file '{rule['audio']}'"
            )

    if pinned_track is not None:
        win_start = pinned_track.offset + rule.get("start", 0.0)
        win_end = (
            pinned_track.offset + rule["end"] if "end" in rule else pinned_track.end
        )
        win_start = max(pinned_track.offset, win_start)
        win_end = min(pinned_track.end, win_end)
        window_tracks = [pinned_track]
    else:
        total_end = tracks[-1].end
        win_start = max(0.0, rule.get("start", 0.0))
        win_end = min(total_end, rule.get("end", total_end))
        window_tracks = [
            track for track in tracks if track.end > win_start and track.offset < win_end
        ] or tracks
    if win_end <= win_start:
        raise AlignmentError(
            f"chapter map window [{win_start:.2f}, {win_end:.2f}] is empty for available audio"
        )
    return win_start, win_end, window_tracks


def _align_subset(
    sentences: list[Sentence],
    words: list[Word],
    tracks: list[AudioTrack],
    *,
    language: str | None = None,
    log=print,
) -> tuple[list[TimedSentence | None], list[dict], int, int, int, int, int, list[tuple[int, int]]]:
    book_tokens: list[str] = []
    book_raw: list[str] = []
    sentence_spans: list[tuple[int, int]] = []
    sentence_origins: list[list[int]] = []
    for sentence in sentences:
        tokens, origins = tokenize_words(sentence.words, language=language)
        sentence_spans.append((len(book_tokens), len(book_tokens) + len(tokens)))
        sentence_origins.append(origins)
        book_tokens.extend(tokens)
        # The raw word behind every token, so the report can quote the book's own spelling.
        book_raw.extend(sentence.words[origin] for origin in origins)

    asr_tokens, asr_origin = tokenize_words([word.text for word in words], language=language)
    if not book_tokens:
        raise AlignmentError("the ebook contains no words to align")

    log(f"  aligning {len(book_tokens)} book tokens against {len(asr_tokens)} spoken tokens")
    pairs, unaligned = align_tokens(book_tokens, asr_tokens)
    if not pairs:
        return [None] * len(sentences), [], 0, len(book_tokens), len(asr_tokens), 0, -1, []

    mapping = [-1] * len(book_tokens)
    for book_position, asr_position in pairs:
        mapping[book_position] = asr_position

    first_match = pairs[0][0]
    last_match = pairs[-1][0]
    unaligned_regions = [
        {
            "book_tokens": [region[0], region[1]],
            "excerpt": _excerpt(book_raw, region[0], region[1]),
            "audio_seconds": [
                round(words[asr_origin[min(region[2], len(asr_origin) - 1)]].start, 2),
                round(words[asr_origin[min(region[3] - 1, len(asr_origin) - 1)]].end, 2),
            ] if asr_origin else [0.0, 0.0],
        }
        for region in unaligned
    ]

    timed: list[TimedSentence | None] = [None] * len(sentences)
    for index, sentence in enumerate(sentences):
        start_token, end_token = sentence_spans[index]
        if end_token <= start_token or end_token <= first_match or start_token > last_match:
            continue
        matched = [
            mapping[position]
            for position in range(start_token, end_token)
            if mapping[position] >= 0
        ]
        if not matched:
            continue
        first_word = words[asr_origin[matched[0]]]
        last_word = words[asr_origin[matched[-1]]]
        confidence = len(matched) / (end_token - start_token)
        track = _track_for(tracks, first_word.start)
        sent_start = first_word.start
        sent_end = max(last_word.end, first_word.start + 0.05)
        word_anchors: dict[int, tuple[float, float]] = {}
        origins = sentence_origins[index]
        for offset, position in enumerate(range(start_token, end_token)):
            asr_pos = mapping[position]
            if asr_pos < 0:
                continue
            spoken = words[asr_origin[asr_pos]]
            word_idx = origins[offset]
            if word_idx in word_anchors:
                prev_s, prev_e = word_anchors[word_idx]
                word_anchors[word_idx] = (min(prev_s, spoken.start), max(prev_e, spoken.end))
            else:
                word_anchors[word_idx] = (spoken.start, spoken.end)
        word_timings = _build_sentence_word_timings(
            sentence, sent_start, sent_end, word_anchors, tracks
        )
        timed[index] = TimedSentence(
            sentence=sentence,
            start=sent_start,
            end=sent_end,
            confidence=round(min(1.0, confidence), 4),
            track_index=track.index,
            word_timings=word_timings,
        )

    _interpolate_gaps(sentences, sentence_spans, timed, tracks, first_match, last_match)
    trimmed_head = sum(
        1 for index, _ in enumerate(sentences) if sentence_spans[index][1] <= first_match
    )
    trimmed_tail = sum(
        1 for index, _ in enumerate(sentences) if sentence_spans[index][0] > last_match
    )
    return (
        timed,
        unaligned_regions,
        len(pairs),
        len(book_tokens),
        len(asr_tokens),
        trimmed_head,
        trimmed_tail,
        pairs,
    )


def _align_with_chapter_map(
    sentences: list[Sentence],
    words: list[Word],
    tracks: list[AudioTrack],
    chapter_map: list[dict],
    doc_hrefs: dict[int, str] | None,
    *,
    language: str | None = None,
    log=print,
) -> AlignmentResult:
    doc_order: list[int] = []
    by_doc: dict[int, list[int]] = defaultdict(list)
    for position, sentence in enumerate(sentences):
        if sentence.doc_index not in by_doc:
            doc_order.append(sentence.doc_index)
        by_doc[sentence.doc_index].append(position)

    pinned_runs: list[tuple[float, float, list[AudioTrack], list[int], list[int]]] = []
    pinned_windows: list[tuple[float, float]] = []
    unmapped_docs: list[int] = []
    matched_rules: set[int] = set()
    warnings: list[str] = []
    prev_win_start: float | None = None

    for doc_index in doc_order:
        label = doc_hrefs.get(doc_index, f"doc {doc_index}") if doc_hrefs else f"doc {doc_index}"
        hit = _match_chapter_rule(doc_index, doc_hrefs, chapter_map)
        if hit is None:
            unmapped_docs.append(doc_index)
            continue
        rule_index, rule = hit
        matched_rules.add(rule_index)
        if rule.get("skip"):
            log(f"  skipping {label} per chapter map")
            continue
        win_start, win_end, win_tracks = _resolve_track_window(rule, tracks)
        if prev_win_start is not None and win_start < prev_win_start - 0.01:
            msg = (
                f"chapter map pins {label} to {win_start:.2f}s, "
                f"earlier than the previous pinned document ({prev_win_start:.2f}s)"
            )
            warnings.append(msg)
            log(f"  warning: {msg}")
        prev_win_start = win_start
        pinned_windows.append((win_start, win_end))
        if (
            pinned_runs
            and abs(pinned_runs[-1][0] - win_start) < 1e-6
            and abs(pinned_runs[-1][1] - win_end) < 1e-6
        ):
            pinned_runs[-1][3].append(doc_index)
            pinned_runs[-1][4].extend(by_doc[doc_index])
        else:
            pinned_runs.append(
                (win_start, win_end, win_tracks, [doc_index], list(by_doc[doc_index]))
            )

    for rule_index, rule in enumerate(chapter_map):
        if rule_index not in matched_rules:
            target = (
                f"document '{rule['document']}'"
                if "document" in rule
                else f"doc_index={rule['doc_index']}"
            )
            msg = f"chapter map rule {rule_index} ({target}) matched no document"
            warnings.append(msg)
            log(f"  warning: {msg}")

    timed: list[TimedSentence | None] = [None] * len(sentences)
    unaligned_regions: list[dict] = []
    matched_total = 0
    book_total = 0
    asr_total = 0

    for win_start, win_end, win_tracks, run_docs, positions in pinned_runs:
        sub_sentences = [sentences[pos] for pos in positions]
        win_words = [word for word in words if win_start <= word.start < win_end]
        labels = ", ".join(
            doc_hrefs.get(idx, f"doc {idx}") if doc_hrefs else f"doc {idx}"
            for idx in run_docs
        )
        if not win_words:
            log(
                f"  warning: no spoken words in pinned window "
                f"[{win_start:.2f}, {win_end:.2f}] for {labels}"
            )
            continue
        sub_timed, sub_unaligned, sub_matched, sub_book, sub_asr, _, _, _ = _align_subset(
            sub_sentences, win_words, win_tracks, language=language, log=log
        )
        book_total += sub_book
        asr_total += sub_asr
        matched_total += sub_matched
        unaligned_regions.extend(sub_unaligned)
        if sub_matched == 0:
            log(f"  warning: pinned document(s) {labels} had no match inside their audio window")
            continue
        for pos, entry in zip(positions, sub_timed, strict=True):
            if entry is not None:
                timed[pos] = entry

    if unmapped_docs:
        remaining_words = [
            word
            for word in words
            if not any(win_start <= word.start < win_end for win_start, win_end in pinned_windows)
        ]
        unmapped_labels = ", ".join(
            doc_hrefs.get(idx, f"doc {idx}") if doc_hrefs else f"doc {idx}"
            for idx in unmapped_docs
        )
        if not remaining_words:
            log(f"  warning: unmapped document(s) {unmapped_labels} have no remaining audio")
        else:
            positions = [pos for idx in unmapped_docs for pos in by_doc[idx]]
            sub_sentences = [sentences[pos] for pos in positions]
            sub_timed, sub_unaligned, sub_matched, sub_book, sub_asr, _, _, _ = _align_subset(
                sub_sentences, remaining_words, tracks, language=language, log=log
            )
            book_total += sub_book
            asr_total += sub_asr
            matched_total += sub_matched
            unaligned_regions.extend(sub_unaligned)
            if sub_matched == 0:
                log(
                    f"  warning: unmapped document(s) {unmapped_labels} "
                    "had no match in remaining audio"
                )
            else:
                for pos, entry in zip(positions, sub_timed, strict=True):
                    if entry is not None:
                        timed[pos] = entry

        # Warn if any unmapped doc aligned out of spine order relative to a pinned neighbor.
        prev_time: float | None = None
        for doc_index in doc_order:
            doc_entries = [timed[pos] for pos in by_doc[doc_index] if timed[pos] is not None]
            if not doc_entries:
                continue
            first_start = doc_entries[0].start
            if (
                doc_index in unmapped_docs
                and prev_time is not None
                and first_start < prev_time - 0.01
            ):
                label = (
                    doc_hrefs.get(doc_index, f"doc {doc_index}")
                    if doc_hrefs
                    else f"doc {doc_index}"
                )
                log(
                    f"  warning: unmapped document {label} aligned at {first_start:.2f}s, "
                    f"before the preceding document ({prev_time:.2f}s)"
                )
            prev_time = doc_entries[-1].end

    if matched_total == 0:
        raise AlignmentError(
            "no part of the narration matched the ebook. Are the audiobook and the ebook the "
            "same work, and is --language correct?"
        )

    out_of_order = False
    prev_doc_start: float | None = None
    for doc_index in doc_order:
        doc_entries = [timed[pos] for pos in by_doc[doc_index] if timed[pos] is not None]
        if not doc_entries:
            continue
        if prev_doc_start is not None and doc_entries[0].start < prev_doc_start - 0.01:
            out_of_order = True
            break
        prev_doc_start = doc_entries[0].start

    if out_of_order:
        for doc_index in doc_order:
            enforce_monotonic([timed[pos] for pos in by_doc[doc_index]], tracks)
    else:
        enforce_monotonic(timed, tracks)
    return AlignmentResult(
        timed=[entry for entry in timed if entry is not None],
        skipped=[sentence for index, sentence in enumerate(sentences) if timed[index] is None],
        unaligned_regions=unaligned_regions,
        matched_tokens=matched_total,
        book_tokens=book_total,
        asr_tokens=asr_total,
        warnings=warnings,
    )


def align(
    sentences: list[Sentence],
    words: list[Word],
    tracks: list[AudioTrack],
    *,
    log=print,
    chapter_map: list[dict] | None = None,
    doc_hrefs: dict[int, str] | None = None,
    language: str | None = None,
) -> AlignmentResult:
    """Time every sentence in the book against the narration."""
    if not sentences:
        raise AlignmentError("the ebook contains no sentences to align")
    if not words:
        raise AlignmentError(
            "the narration produced no words. Check that the audio actually contains speech "
            "and that --language matches it."
        )
    if chapter_map:
        return _align_with_chapter_map(
            sentences, words, tracks, chapter_map, doc_hrefs, language=language, log=log
        )

    (
        timed,
        unaligned_regions,
        matched_tokens,
        book_tokens,
        asr_tokens,
        trimmed_head,
        trimmed_tail,
        token_pairs,
    ) = _align_subset(sentences, words, tracks, language=language, log=log)
    if matched_tokens == 0:
        raise AlignmentError(
            "no part of the narration matched the ebook. Are the audiobook and the ebook the "
            "same work, and is --language correct?"
        )
    enforce_monotonic(timed, tracks)
    return AlignmentResult(
        timed=[entry for entry in timed if entry is not None],
        skipped=[
            sentence for index, sentence in enumerate(sentences) if timed[index] is None
        ],
        trimmed_head=trimmed_head,
        trimmed_tail=trimmed_tail,
        unaligned_regions=unaligned_regions,
        matched_tokens=matched_tokens,
        book_tokens=book_tokens,
        asr_tokens=asr_tokens,
        token_pairs=token_pairs,
    )


def _build_sentence_word_timings(
    sentence: Sentence,
    sent_start: float,
    sent_end: float,
    anchors: dict[int, tuple[float, float]],
    tracks: list[AudioTrack],
) -> list[TimedWord]:
    """Derive monotonic per-word timings inside ``[sent_start, sent_end]`` from anchored words."""
    words = sentence.words
    if not words:
        return []
    count = len(words)
    starts: list[float | None] = [None] * count
    ends: list[float | None] = [None] * count
    interpolated: list[bool] = [True] * count
    for idx, (w_start, w_end) in anchors.items():
        if 0 <= idx < count:
            clamped_s = max(sent_start, min(w_start, sent_end))
            clamped_e = max(clamped_s, min(w_end, sent_end))
            starts[idx] = clamped_s
            ends[idx] = clamped_e
            interpolated[idx] = False

    # Fill gaps between anchored words proportionally by character weight.
    idx = 0
    while idx < count:
        if starts[idx] is not None:
            idx += 1
            continue
        run_start = idx
        while idx < count and starts[idx] is None:
            idx += 1
        run_end = idx
        left_t = (
            ends[run_start - 1]
            if run_start > 0 and ends[run_start - 1] is not None
            else sent_start
        )
        right_t = starts[run_end] if run_end < count and starts[run_end] is not None else sent_end
        if right_t < left_t:
            right_t = left_t
        weights = [max(1, len(words[pos])) for pos in range(run_start, run_end)]
        total_weight = sum(weights)
        cursor = left_t
        for offset, weight in enumerate(weights):
            pos = run_start + offset
            span = (right_t - left_t) * (weight / total_weight)
            starts[pos] = cursor
            ends[pos] = cursor + span
            cursor += span

    result: list[TimedWord] = []
    prev_end = sent_start
    for pos, text in enumerate(words):
        w_start = max(prev_end, starts[pos] if starts[pos] is not None else prev_end)
        w_end = max(w_start, ends[pos] if ends[pos] is not None else w_start)
        w_start = min(w_start, sent_end)
        w_end = min(max(w_end, w_start), sent_end)
        track = _track_for(tracks, w_start)
        result.append(
            TimedWord(
                word_index=pos,
                text=text,
                start=w_start,
                end=w_end,
                track_index=track.index,
                interpolated=interpolated[pos],
            )
        )
        prev_end = w_end
    return result


def _clamp_word_timings(entry: TimedSentence, track: AudioTrack) -> None:
    """Keep per-word timings inside their parent sentence's monotonic track bounds."""
    if not entry.word_timings:
        return
    prev = entry.start
    for word in entry.word_timings:
        word.start = max(entry.start, prev, min(word.start, entry.end))
        word.end = max(word.start, min(word.end, entry.end))
        word.track_index = track.index
        prev = word.end


def _interpolate_gaps(
    sentences: list[Sentence],
    spans: list[tuple[int, int]],
    timed: list[TimedSentence | None],
    tracks: list[AudioTrack],
    first_match: int,
    last_match: int,
) -> None:
    """Give unmatched sentences inside the narrated body a time from their neighbours."""
    anchored = [index for index, entry in enumerate(timed) if entry is not None]
    if not anchored:
        return
    for index, sentence in enumerate(sentences):
        if timed[index] is not None:
            continue
        start_token, end_token = spans[index]
        if end_token <= start_token or end_token <= first_match or start_token > last_match:
            continue
        position = bisect.bisect_left(anchored, index)
        before = anchored[position - 1] if position else None
        after = anchored[position] if position < len(anchored) else None
        if before is None or after is None:
            continue
        previous, following = timed[before], timed[after]
        span_start, span_end = spans[before][1], spans[after][0]
        total = max(1, span_end - span_start)
        window = max(0.0, following.start - previous.end)
        start = previous.end + window * (start_token - span_start) / total
        end = previous.end + window * (end_token - span_start) / total
        track = _track_for(tracks, start)
        sent_end = max(end, start + 0.05)
        timed[index] = TimedSentence(
            sentence=sentence,
            start=start,
            end=sent_end,
            confidence=0.0,
            track_index=track.index,
            interpolated=True,
            drift=round(window, 3),
            word_timings=_build_sentence_word_timings(sentence, start, sent_end, {}, tracks),
        )


def enforce_monotonic(
    timed: list[TimedSentence | None], tracks: list[AudioTrack], *, record_drift: bool = True
) -> None:
    """Keep clips ordered, inside their own file, and never past the file's real duration.

    When ``record_drift`` is true, how far a start has to be pushed is recorded as drift: a
    sentence matched to the wrong occurrence of its own words is what makes the order go
    backwards in the first place.
    """
    by_track = {track.index: track for track in tracks}
    previous_start = 0.0
    previous_end = 0.0
    for entry in timed:
        if entry is None:
            continue
        track = by_track[entry.track_index]
        anchored_start = entry.start
        entry.start = max(entry.start, track.offset, previous_end)
        if record_drift:
            entry.drift = round(max(entry.drift, entry.start - anchored_start), 3)
        if entry.start >= track.end:
            entry.start = max(track.offset, previous_start, track.end - 0.05)
        entry.end = max(entry.end, entry.start + 0.05)
        if entry.end > track.end:
            entry.end = track.end
            if record_drift:
                entry.clamped = True
        if entry.end <= entry.start:
            entry.start = max(track.offset, previous_start, entry.end - 0.05)
        _clamp_word_timings(entry, track)
        previous_start = entry.start
        previous_end = entry.end
