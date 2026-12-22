"""Interactive HTML proofing report, narrator pickup lists, and DAW marker exports.

Everything here is read-only analysis over an existing alignment result and ASR transcript.
Generated HTML is fully self-contained (zero CDN requests), supports light and dark color
schemes, and escapes all untrusted book and transcript text.
"""

from __future__ import annotations

import bisect
import csv
import difflib
import html
import io
import json
import os
from collections import Counter
from itertools import pairwise
from pathlib import Path
from urllib.parse import quote, urlparse

from .align import CONFIDENT, AlignmentResult, TimedSentence, _track_for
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


def _word_diff_html(book_text: str, spoken_text: str) -> str:
    """Render an escaped inline HTML diff using <del> for book words and <ins> for ASR words."""
    book_words = book_text.split()
    spoken_words = spoken_text.split()
    if not book_words and not spoken_words:
        return '<span class="diff-empty">(no text)</span>'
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


def _join_raw_span(raw_words: list[str], origins: list[int], tok_start: int, tok_end: int) -> str:
    if tok_end <= tok_start or not origins:
        return ""
    first_orig = origins[tok_start]
    last_orig = origins[tok_end - 1]
    return " ".join(raw_words[first_orig : last_orig + 1])


def _context_snippet(words: list[str], start: int, end: int, pad: int = 3) -> str:
    if not words:
        return ""
    left = max(0, start - pad)
    right = min(len(words), end + pad)
    prefix = "... " if left > 0 else ""
    suffix = " ..." if right < len(words) else ""
    return prefix + " ".join(words[left:right]) + suffix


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
) -> dict:
    b_time = max(0.0, book_time)
    t_time = max(0.0, b_time - track.offset)
    return {
        "id": "",
        "kind": kind,
        "document": document,
        "sentence_id": sentence_id,
        "track_index": track.index,
        "audio_file": os.path.basename(track.source),
        "book_time": round(b_time, 3),
        "track_time": round(t_time, 3),
        "duration": round(max(0.0, duration), 3),
        "book_text": _single_line(book_text),
        "spoken_text": _single_line(spoken_text),
        "context": _single_line(context),
    }


def _assign_issue_ids(issues: list[dict], prefix: str = "P") -> list[dict]:
    issues.sort(key=lambda item: (item["book_time"], item["track_index"], item["kind"]))
    for index, issue in enumerate(issues, start=1):
        issue["id"] = f"{prefix}-{index:04d}"
    return issues


def _diff_sentence_issues(
    entry: TimedSentence,
    sent_words: list[Word],
    doc_label: str,
    track: AudioTrack,
    *,
    language: str | None = None,
) -> list[dict]:
    book_raw = entry.sentence.words
    book_norm, book_origins = tokenize_words(book_raw, language=language)
    asr_raw = [word.text for word in sent_words]
    asr_norm, asr_origins = tokenize_words(asr_raw, language=language)
    if not book_norm and not asr_norm:
        return []

    span_dur = max(0.0, entry.end - entry.start)
    if entry.interpolated and not sent_words:
        return [
            _make_issue(
                kind="omission",
                document=doc_label,
                sentence_id=entry.sentence.fragment_id,
                track=track,
                book_time=entry.start,
                duration=span_dur,
                book_text=entry.sentence.text,
                spoken_text="",
                context=entry.sentence.text,
            )
        ]

    matcher = difflib.SequenceMatcher(None, book_norm, asr_norm, autojunk=False)
    found: list[dict] = []
    for tag, b1, b2, a1, a2 in matcher.get_opcodes():
        if tag == "equal":
            continue
        book_piece = _join_raw_span(book_raw, book_origins, b1, b2)
        spoken_piece = _join_raw_span(asr_raw, asr_origins, a1, a2)
        if a2 > a1 and asr_origins:
            w_first = sent_words[asr_origins[a1]]
            w_last = sent_words[asr_origins[a2 - 1]]
            issue_time = w_first.start
            issue_dur = max(0.0, w_last.end - w_first.start)
        elif book_norm:
            frac_s = b1 / len(book_norm)
            frac_e = b2 / len(book_norm)
            issue_time = entry.start + span_dur * frac_s
            issue_dur = span_dur * (frac_e - frac_s)
        else:
            issue_time = entry.start
            issue_dur = span_dur

        if b2 > b1 and book_origins:
            ctx = _context_snippet(book_raw, book_origins[b1], book_origins[b2 - 1] + 1)
        else:
            ctx = entry.sentence.text

        kind = {"delete": "omission", "insert": "insertion", "replace": "substitution"}[tag]
        found.append(
            _make_issue(
                kind=kind,
                document=doc_label,
                sentence_id=entry.sentence.fragment_id,
                track=track,
                book_time=issue_time,
                duration=issue_dur,
                book_text=book_piece,
                spoken_text=spoken_piece,
                context=ctx,
            )
        )
    return found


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
) -> dict:
    """Compare aligned sentences and ASR words to classify narration discrepancies.

    Detects omissions, insertions, substitutions, and long pauses inside the narrated span.
    """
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
            "summary": {
                "total_issues": 0,
                "omission": 0,
                "insertion": 0,
                "substitution": 0,
                "long_pause": 0,
                "sentences_checked": 0,
                "skipped_sentences": len(result.skipped),
                "long_pause_seconds": long_pause_seconds,
                "min_confidence": min_confidence,
            },
            "issues": [],
            "tracks": track_payload,
        }

    timed_sorted = sorted(result.timed, key=lambda item: (item.start, item.end))
    narr_start = timed_sorted[0].start
    narr_end = max(item.end for item in timed_sorted)
    sorted_words = sorted(asr_words, key=lambda item: (item.start, item.end))
    word_mids = [(word.start + word.end) * 0.5 for word in sorted_words]

    # Bucket ASR words inside the narrated range to their owning sentence or inter-sentence gap.
    sent_words_map: list[list[Word]] = [[] for _ in timed_sorted]
    gap_words_map: dict[int, list[Word]] = {}
    narrated_words: list[tuple[Word, int]] = []
    sent_starts = [item.start for item in timed_sorted]

    for word, mid in zip(sorted_words, word_mids, strict=True):
        if mid < narr_start - 0.001 or mid > narr_end + 0.001:
            continue
        pos = bisect.bisect_right(sent_starts, mid) - 1
        if pos >= 0 and timed_sorted[pos].start - 0.001 <= mid <= timed_sorted[pos].end + 0.001:
            sent_words_map[pos].append(word)
            narrated_words.append((word, pos))
        else:
            gap_owner = max(0, min(pos + 1, len(timed_sorted) - 1))
            gap_words_map.setdefault(gap_owner, []).append(word)
            narrated_words.append((word, gap_owner))

    def doc_name(sentence: Sentence) -> str:
        if doc_hrefs and sentence.doc_index in doc_hrefs:
            return doc_hrefs[sentence.doc_index]
        return f"doc-{sentence.doc_index}"

    issues: list[dict] = []
    for idx, entry in enumerate(timed_sorted):
        track = track_by_index.get(entry.track_index) or _track_for(
            ordered_tracks, entry.start
        )
        issues.extend(
            _diff_sentence_issues(
                entry, sent_words_map[idx], doc_name(entry.sentence), track, language=language
            )
        )

    for idx, extras in gap_words_map.items():
        if not extras:
            continue
        entry = timed_sorted[idx]
        first_w, last_w = extras[0], extras[-1]
        track = _track_for(ordered_tracks, first_w.start)
        spoken_piece = " ".join(word.text for word in extras)
        issues.append(
            _make_issue(
                kind="insertion",
                document=doc_name(entry.sentence),
                sentence_id=entry.sentence.fragment_id,
                track=track,
                book_time=first_w.start,
                duration=max(0.0, last_w.end - first_w.start),
                book_text="",
                spoken_text=spoken_piece,
                context=f"[extra before] {entry.sentence.text}",
            )
        )

    for (prev_w, prev_idx), (next_w, _) in pairwise(narrated_words):
        gap = next_w.start - prev_w.end
        if gap >= long_pause_seconds:
            owner = timed_sorted[prev_idx]
            track = _track_for(ordered_tracks, prev_w.end)
            issues.append(
                _make_issue(
                    kind="long_pause",
                    document=doc_name(owner.sentence),
                    sentence_id=owner.sentence.fragment_id,
                    track=track,
                    book_time=prev_w.end,
                    duration=gap,
                    book_text="",
                    spoken_text="",
                    context=f"...{prev_w.text} [pause {gap:.2f}s] {next_w.text}...",
                )
            )

    _assign_issue_ids(issues, prefix="P")
    counts = Counter(issue["kind"] for issue in issues)
    return {
        "version": 1,
        "summary": {
            "total_issues": len(issues),
            "omission": counts.get("omission", 0),
            "insertion": counts.get("insertion", 0),
            "substitution": counts.get("substitution", 0),
            "long_pause": counts.get("long_pause", 0),
            "sentences_checked": len(timed_sorted),
            "skipped_sentences": len(result.skipped),
            "long_pause_seconds": long_pause_seconds,
            "min_confidence": min_confidence,
        },
        "issues": issues,
        "tracks": track_payload,
    }


def export_pickups_markdown(analysis: dict) -> str:
    """Format narrator pickup issues as a readable Markdown table."""
    summary = analysis.get("summary", {})
    issues = analysis.get("issues", [])
    lines = [
        "# Audiobook Pickup List",
        "",
        f"- Total issues: **{summary.get('total_issues', len(issues))}**",
        f"- Omissions: {summary.get('omission', 0)}",
        f"- Substitutions: {summary.get('substitution', 0)}",
        f"- Insertions: {summary.get('insertion', 0)}",
        f"- Long pauses: {summary.get('long_pause', 0)}",
        "",
    ]
    if not issues:
        lines.append("No narration discrepancies detected.")
        return "\n".join(lines) + "\n"

    lines.extend(
        [
            "| ID | Kind | Audio | Track Time | Book Time | Duration | Location | Book | Spoken |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
    )
    for issue in issues:
        location = f"{issue.get('document', '')}#{issue.get('sentence_id', '')}"
        lines.append(
            "| {id} | {kind} | {audio} | {tt} | {bt} | {dur:.2f}s | {loc} | {book} | {spoken} |"
            .format(
                id=_single_line(issue.get("id", "")).replace("|", "\\|"),
                kind=_single_line(issue.get("kind", "")).replace("|", "\\|"),
                audio=_single_line(issue.get("audio_file", "")).replace("|", "\\|"),
                tt=format_clock(float(issue.get("track_time", 0.0))),
                bt=format_clock(float(issue.get("book_time", 0.0))),
                dur=float(issue.get("duration", 0.0)),
                loc=_single_line(location).replace("|", "\\|"),
                book=_single_line(issue.get("book_text", "")).replace("|", "\\|"),
                spoken=_single_line(issue.get("spoken_text", "")).replace("|", "\\|"),
            )
        )
    return "\n".join(lines) + "\n"


def export_pickups_csv(analysis: dict) -> str:
    """Format narrator pickup issues as RFC 4180 CSV."""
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
    ]
    writer.writerow(fields)
    for issue in analysis.get("issues", []):
        writer.writerow([issue.get(field, "") for field in fields])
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
    return " | ".join(part for part in parts if part)


def export_daw_markers(analysis: dict, *, daw: str = "reaper") -> str:
    """Export pickup issues as Reaper CSV, Adobe Audition TSV, or Pro Tools marker text."""
    key = _normalize_daw(daw)
    issues = analysis.get("issues", [])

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


_CSS = """
:root {
  --bg: #f8fafc;
  --surface: #ffffff;
  --border: #e2e8f0;
  --text: #0f172a;
  --muted: #475569;
  --accent: #2563eb;
  --del-bg: #fee2e2;
  --del-fg: #991b1b;
  --ins-bg: #dcfce7;
  --ins-fg: #166534;
  --badge-bg: #e2e8f0;
  --badge-fg: #1e293b;
}
@media (prefers-color-scheme: dark) {
  :root {
    --bg: #0f172a;
    --surface: #1e293b;
    --border: #334155;
    --text: #f1f5f9;
    --muted: #94a3b8;
    --accent: #60a5fa;
    --del-bg: #7f1d1d;
    --del-fg: #fecaca;
    --ins-bg: #14532d;
    --ins-fg: #bbf7d0;
    --badge-bg: #334155;
    --badge-fg: #e2e8f0;
  }
}
* { box-sizing: border-box; }
body {
  margin: 0;
  font: 15px/1.5 system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
  background: var(--bg);
  color: var(--text);
}
main { max-width: 1080px; margin: 0 auto; padding: 24px 16px 64px; }
header h1 { margin: 0 0 4px; font-size: 1.5rem; }
.meta { color: var(--muted); font-size: 0.9rem; margin-bottom: 20px; }
.metrics {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
  gap: 12px;
  margin-bottom: 20px;
}
.metric {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 12px 14px;
}
.metric .label { font-size: 0.8rem; color: var(--muted); text-transform: uppercase; }
.metric .value { font-size: 1.35rem; font-weight: 700; margin-top: 2px; }
.metric .sub { font-size: 0.82rem; color: var(--muted); }
.audio-dock {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 12px 14px;
  margin-bottom: 20px;
}
.audio-row { display: flex; align-items: center; gap: 12px; margin: 6px 0; flex-wrap: wrap; }
.audio-row audio { flex: 1; min-width: 240px; height: 34px; }
.audio-label { font-size: 0.85rem; color: var(--muted); min-width: 160px; }
.controls { display: flex; gap: 8px; flex-wrap: wrap; align-items: center; margin-bottom: 16px; }
.filter-btn {
  border: 1px solid var(--border);
  background: var(--surface);
  color: var(--text);
  border-radius: 999px;
  padding: 5px 12px;
  font-size: 0.85rem;
  cursor: pointer;
}
.filter-btn.active { background: var(--accent); color: #ffffff; border-color: var(--accent); }
.search {
  margin-left: auto;
  border: 1px solid var(--border);
  background: var(--surface);
  color: var(--text);
  border-radius: 8px;
  padding: 6px 10px;
  min-width: 220px;
}
.issue {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 14px;
  margin-bottom: 12px;
}
.issue-head { display: flex; gap: 8px; align-items: center; flex-wrap: wrap; margin-bottom: 8px; }
.badge {
  display: inline-block;
  border-radius: 6px;
  padding: 2px 8px;
  font-size: 0.78rem;
  font-weight: 600;
  background: var(--badge-bg);
  color: var(--badge-fg);
}
.seek-btn {
  border: 1px solid var(--border);
  background: transparent;
  color: var(--accent);
  border-radius: 6px;
  padding: 2px 8px;
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  font-size: 0.82rem;
  cursor: pointer;
}
.diff { line-height: 1.7; padding: 8px 10px; border-radius: 6px; border: 1px solid var(--border); }
.diff-del {
  background: var(--del-bg);
  color: var(--del-fg);
  text-decoration: line-through;
  padding: 0 3px;
  border-radius: 3px;
}
.diff-ins {
  background: var(--ins-bg);
  color: var(--ins-fg);
  text-decoration: none;
  padding: 0 3px;
  border-radius: 3px;
}
.diff-empty { color: var(--muted); font-style: italic; }
.ctx { margin-top: 6px; font-size: 0.84rem; color: var(--muted); }
.empty {
  text-align: center;
  padding: 36px;
  color: var(--muted);
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 10px;
}
.hidden { display: none; }
"""

_JS = """
(function () {
  var activeFilter = "all";
  var searchInput = document.getElementById("search-input");
  var cards = Array.prototype.slice.call(document.querySelectorAll(".issue"));
  var buttons = Array.prototype.slice.call(document.querySelectorAll(".filter-btn"));

  function applyFilters() {
    var query = (searchInput ? searchInput.value : "").trim().toLowerCase();
    cards.forEach(function (card) {
      var flags = (card.dataset.flags || "").split(" ");
      var matchKind = activeFilter === "all" || flags.indexOf(activeFilter) !== -1;
      var matchText = !query || (card.textContent || "").toLowerCase().indexOf(query) !== -1;
      card.classList.toggle("hidden", !(matchKind && matchText));
    });
  }

  buttons.forEach(function (btn) {
    btn.addEventListener("click", function () {
      activeFilter = btn.dataset.filter || "all";
      buttons.forEach(function (b) { b.classList.toggle("active", b === btn); });
      applyFilters();
    });
  });

  if (searchInput) {
    searchInput.addEventListener("input", applyFilters);
  }

  var pendingSeeks = {};

  function seekAndPlay(player, time) {
    try {
      player.currentTime = time;
      var p = player.play();
      if (p && typeof p.catch === "function") { p.catch(function () {}); }
    } catch (e) {}
  }

  document.querySelectorAll(".seek-btn").forEach(function (btn) {
    btn.addEventListener("click", function () {
      var track = btn.dataset.track || "";
      var time = parseFloat(btn.dataset.time || "0");
      var player = document.querySelector('audio[data-track="' + track + '"]');
      if (!player || isNaN(time)) { return; }
      if (pendingSeeks[track]) {
        player.removeEventListener("loadedmetadata", pendingSeeks[track]);
        delete pendingSeeks[track];
      }
      if (player.readyState >= 1) {
        seekAndPlay(player, time);
        return;
      }
      var onLoaded = function () {
        delete pendingSeeks[track];
        seekAndPlay(player, time);
      };
      pendingSeeks[track] = onLoaded;
      player.addEventListener("loadedmetadata", onLoaded, { once: true });
      try { player.load(); } catch (e) {}
    });
  });
})();
"""


def _render_audio_dock(safe_sources: dict[int, str], track_names: dict[int, str]) -> str:
    if not safe_sources:
        return ""
    rows = []
    for index, uri in sorted(safe_sources.items()):
        label = track_names.get(index) or f"Track {index}"
        rows.append(
            '<div class="audio-row">'
            f'<span class="audio-label">{html.escape(label)}</span>'
            f'<audio controls preload="metadata" data-track="{index}" '
            f'src="{html.escape(uri, quote=True)}"></audio>'
            "</div>"
        )
    return '<section class="audio-dock" aria-label="Audio players">' + "".join(rows) + "</section>"


def build_proof_html(
    report: dict,
    issues: list[dict],
    *,
    title: str | None = None,
    audio_sources: dict[int, str] | None = None,
    track_time_offsets: dict[int, float] | None = None,
    trusted_file_uris: set[str] | None = None,
) -> str:
    """Build a self-contained, XSS-safe, dark-mode-aware HTML proofing report."""
    metrics = report_metrics(report)
    page_title = title or report.get("input", {}).get("title") or "readalign Proofing Report"
    generated = str(report.get("generated", "") or "")

    safe_sources: dict[int, str] = {}
    for index, uri in (audio_sources or {}).items():
        checked = _safe_audio_uri(uri, trusted_file_uris=trusted_file_uris)
        if checked is not None:
            safe_sources[int(index)] = checked

    track_names: dict[int, str] = {}
    for issue in issues:
        idx = issue.get("track_index")
        name = issue.get("audio_file")
        if idx is not None and name and int(idx) not in track_names:
            track_names[int(idx)] = str(name)

    flag_counts: Counter[str] = Counter()
    for issue in issues:
        flags = issue.get("flags") or [issue.get("kind", "issue")]
        for flag in dict.fromkeys(str(value) for value in flags if value):
            flag_counts[flag] += 1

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

    cards: list[str] = []
    for issue in issues:
        flags = [str(value) for value in (issue.get("flags") or [issue.get("kind", "issue")])]
        flag_attr = html.escape(" ".join(dict.fromkeys(flags)), quote=True)
        badges = [
            f'<span class="badge">{html.escape(_KIND_LABELS.get(flag, flag))}</span>'
            for flag in dict.fromkeys(flags)
        ]
        if issue.get("id"):
            badges.insert(0, f'<span class="badge">{html.escape(str(issue["id"]))}</span>')

        loc_parts = [str(issue.get("document", "")), str(issue.get("sentence_id", ""))]
        location = "#".join(part for part in loc_parts if part)
        if location:
            badges.append(f'<span class="badge">{html.escape(location)}</span>')

        if "drift" in issue:
            badges.append(f'<span class="badge">drift {float(issue["drift"]):.2f}s</span>')
        if "confidence" in issue:
            badges.append(f'<span class="badge">conf {float(issue["confidence"]):.0%}</span>')
        if issue.get("kind") == "long_pause":
            badges.append(f'<span class="badge">{float(issue.get("duration", 0.0)):.2f}s</span>')

        track_idx = int(issue.get("track_index", 0) or 0)
        track_time = max(0.0, float(issue.get("track_time", 0.0) or 0.0))
        seek_time = max(0.0, track_time + float((track_time_offsets or {}).get(track_idx, 0.0)))
        time_label = format_clock(seek_time)
        audio_file = str(issue.get("audio_file", ""))
        seek_label = time_label + (f" ({audio_file})" if audio_file else "")
        seek_btn = (
            f'<button type="button" class="seek-btn" data-track="{track_idx}" '
            f'data-time="{seek_time:.3f}">&#9654; {html.escape(seek_label)}</button>'
        )

        diff_html = _word_diff_html(
            str(issue.get("book_text", "")), str(issue.get("spoken_text", ""))
        )
        context = str(issue.get("context", "") or "")
        ctx_html = (
            f'<div class="ctx">{html.escape(context)}</div>'
            if context and context != str(issue.get("book_text", ""))
            else ""
        )
        cards.append(
            f'<article class="issue" data-flags="{flag_attr}">'
            f'<div class="issue-head">{"".join(badges)}{seek_btn}</div>'
            f'<div class="diff">{diff_html}</div>'
            f"{ctx_html}"
            "</article>"
        )

    body_list = "".join(cards) if cards else '<div class="empty">No flagged issues found.</div>'
    drift_status = "within threshold" if metrics["within_threshold"] else "over threshold"
    meta_html = f'<div class="meta">Generated {html.escape(generated)}</div>' if generated else ""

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
        "<main>\n"
        f"<header><h1>{html.escape(page_title)}</h1>{meta_html}</header>\n"
        '<section class="metrics" aria-label="Summary metrics">'
        '<div class="metric"><div class="label">Coverage</div>'
        f'<div class="value">{metrics["coverage_rate"]:.1%}</div>'
        f'<div class="sub">{metrics["aligned"]}/{metrics["sentences"]} sentences</div></div>'
        '<div class="metric"><div class="label">Token Match</div>'
        f'<div class="value">{metrics["token_match_rate"]:.1%}</div>'
        f'<div class="sub">{metrics["interpolated"]} interpolated</div></div>'
        '<div class="metric"><div class="label">Drift (Max / P95)</div>'
        f'<div class="value">{metrics["max_drift"]:.2f}s / {metrics["p95_drift"]:.2f}s</div>'
        f'<div class="sub">{drift_status} ({metrics["drift_threshold"]:.2f}s)</div></div>'
        '<div class="metric"><div class="label">Flagged Items</div>'
        f'<div class="value">{len(issues)}</div>'
        f'<div class="sub">{metrics["low_confidence"]} low conf, '
        f'{metrics["unaligned_regions"]} unaligned</div></div>'
        "</section>\n"
        f"{_render_audio_dock(safe_sources, track_names)}\n"
        '<div class="controls">'
        f"{''.join(filter_buttons)}"
        '<input id="search-input" class="search" type="search" placeholder="Filter text...">'
        "</div>\n"
        f'<section id="issues">{body_list}</section>\n'
        "</main>\n"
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
    issues = _collect_report_issues(
        package, result, tracks, asr_words, report, drift_threshold=drift_threshold
    )
    resolved_audio: dict[int, str]
    track_time_offsets: dict[int, float] | None = None
    trusted_file_uris: set[str] | None = None
    if audio_sources is None:
        base_dir = os.path.dirname(os.path.abspath(path))
        resolved_audio = {}
        track_time_offsets = {}
        trusted_file_uris = set()
        for track in tracks:
            uri = local_audio_uri(track.source, base_dir)
            resolved_audio[track.index] = uri
            if uri.lower().startswith("file:"):
                trusted_file_uris.add(uri)
            if track.source_offset > 0:
                track_time_offsets[track.index] = track.source_offset
    else:
        resolved_audio = audio_sources
    page = build_proof_html(
        report,
        issues,
        title=package.title(),
        audio_sources=resolved_audio,
        track_time_offsets=track_time_offsets,
        trusted_file_uris=trusted_file_uris,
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


def write_proof_bundle(
    out_dir: str,
    analysis: dict,
    *,
    report: dict | None = None,
    daw: str = "reaper",
    audio_sources: dict[int, str] | None = None,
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
                if src_offset > 0:
                    track_time_offsets[idx] = src_offset
            elif track.get("href"):
                resolved_audio[idx] = str(track["href"])
    else:
        resolved_audio = audio_sources

    write_text(json_path, json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    write_text(md_path, export_pickups_markdown(analysis))
    write_text(csv_path, export_pickups_csv(analysis))
    write_text(markers_path, export_daw_markers(analysis, daw=daw_key))
    write_text(
        html_path,
        build_proof_html(
            report if report is not None else _fallback_report(analysis),
            analysis.get("issues", []),
            audio_sources=resolved_audio,
            track_time_offsets=track_time_offsets,
            trusted_file_uris=trusted_file_uris,
        ),
    )

    return {
        "json": json_path,
        "markdown": md_path,
        "csv": csv_path,
        "markers": markers_path,
        "html": html_path,
    }
