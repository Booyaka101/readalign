"""Write one media overlay document per content document.

Structure follows EPUB 3.3 section 9.2.2: a ``smil`` root at version 3.0, a ``body`` carrying
``par`` elements, and nested ``seq`` wrappers mirroring the structures a reading system may let
the user skip (a footnote, a page number) or escape out of (a table, a list, a figure).

The default granularity is sentence-level (one ``par`` per sentence clip). Opt-in
``granularity="word"`` wraps individual words in nested ``<span id="...">`` elements and emits
a ``<seq epub:textref="...#sentence-id">`` of word-level ``<par>`` nodes using streaming XML
serialization so peak DOM memory stays bounded even on long chapters.
"""

from __future__ import annotations

import io
import math
import posixpath
import re
from dataclasses import replace
from urllib.parse import quote, unquote

from lxml import etree

from .align import TimedSentence
from .audio import AudioTrack
from .clock import format_clock
from .epub import (
    _ATOMIC_TAGS,
    _SKIP_TAGS,
    _fill,
    _is_marker,
    _namespace_of,
    _unique_id,
    local_name,
)
from .errors import InputError
from .textnorm import _CJK_RANGE

SMIL_NS = "http://www.w3.org/ns/SMIL"
EPUB_NS = "http://www.idpf.org/2007/ops"

GRANULARITIES = ("sentence", "word")

_NSMAP = {None: SMIL_NS, "epub": EPUB_NS}
_WORD_OR_SPACE_RE = re.compile(rf"[{_CJK_RANGE}]|[^{_CJK_RANGE}\s]+|\s+")


def is_remote_url(href: str) -> bool:
    """Return True when ``href`` is an absolute HTTP(S) remote resource URL."""
    lowered = href.strip().lower()
    return lowered.startswith("http://") or lowered.startswith("https://")


def resolve_zip_href(base_path: str, href: str) -> str:
    """Resolve an archive-relative href against ``base_path``, dropping any fragment."""
    target = unquote(href.split("#", 1)[0])
    return posixpath.normpath(posixpath.join(posixpath.dirname(base_path), target))


def relative_href(from_path: str, to_path: str) -> str:
    """Path from one archive member to another, as a path-relative-scheme-less-URL string."""
    relative = posixpath.relpath(to_path, posixpath.dirname(from_path))
    return quote(relative.replace("\\", "/"))


def _audio_src(smil_path: str, audio_target: str) -> str:
    """Return a remote audio URL verbatim, or a relative href for an embedded audio member."""
    if is_remote_url(audio_target):
        return audio_target
    return relative_href(smil_path, audio_target)


def continuous_clips(
    entries: list[TimedSentence], tracks: list[AudioTrack]
) -> list[TimedSentence]:
    """Cover inter-sentence audio without changing the alignment or excerpt boundaries."""
    positions = {track.index: index for index, track in enumerate(tracks)}
    for index, track in enumerate(tracks):
        if (not math.isfinite(track.offset) or not math.isfinite(track.duration)
                or track.offset < 0 or track.duration <= 0
                or (index and not math.isclose(track.offset, tracks[index - 1].end,
                                               rel_tol=0, abs_tol=1e-6))):
            raise InputError("audio tracks must form a finite, contiguous playback timeline")
    if len(positions) != len(tracks):
        raise InputError("audio track indices must be unique")
    previous_start = -math.inf
    previous_doc: int | None = None
    has_out_of_order_docs = False
    for entry in entries:
        if entry.track_index not in positions:
            raise InputError(f"alignment references unknown audio track {entry.track_index}")
        track = tracks[positions[entry.track_index]]
        if (
            previous_doc is not None
            and entry.sentence.doc_index != previous_doc
            and entry.start < previous_start
        ):
            # Out-of-order chapter maps place separate spine overlays on earlier tracks.
            previous_start = -math.inf
            has_out_of_order_docs = True
        if (not math.isfinite(entry.start) or not math.isfinite(entry.end)
                or not track.offset <= entry.start < entry.end <= track.end
                or entry.start < previous_start):
            raise InputError("alignment timestamps must be finite, ordered and inside their track")
        previous_start = entry.start
        previous_doc = entry.sentence.doc_index
    clips = []
    for index, entry in enumerate(entries):
        next_entry = entries[index + 1] if index + 1 < len(entries) else None
        if next_entry is not None and (
            not has_out_of_order_docs
            or (
                next_entry.sentence.doc_index == entry.sentence.doc_index
                and next_entry.start >= entry.start
            )
        ):
            end = next_entry.start
        else:
            end = entry.end
        start = entry.start
        position = positions[entry.track_index]
        # A gap can span files, including a file with no matched words. Each SMIL
        # clip must still use that file's local clock and stop at its real end.
        while position < len(tracks) and start < end:
            track = tracks[position]
            stop = min(end, track.end)
            clip = replace(entry, start=start, end=stop, track_index=track.index)
            begin_ms, end_ms = _clip_milliseconds(clip, track)
            if end_ms > begin_ms:
                clips.append(clip)
            start = stop
            position += 1
    if entries and not clips:
        raise InputError("the aligned audio range is too short for millisecond SMIL clips")
    return clips


def _clip_milliseconds(entry: TimedSentence, track: AudioTrack) -> tuple[int, int]:
    """Use the same file-local rounding for clip serialization and metadata."""
    return round((entry.start - track.offset) * 1000), round((entry.end - track.offset) * 1000)


def _wrap_text_tokens(
    text: str,
    base_id: str,
    namespace: str,
    taken: set[str],
    word_ids: list[str],
) -> list[str | etree._Element]:
    pieces: list[str | etree._Element] = []
    for match in _WORD_OR_SPACE_RE.finditer(text):
        token = match.group(0)
        if token.isspace():
            pieces.append(token)
        else:
            word_id = _unique_id(f"{base_id}-w{len(word_ids) + 1}", taken)
            span = etree.Element(f"{namespace}span")
            span.set("id", word_id)
            span.text = token
            word_ids.append(word_id)
            pieces.append(span)
    return pieces


def _wrap_words_in_element(
    element: etree._Element,
    base_id: str,
    namespace: str,
    taken: set[str],
    word_ids: list[str],
) -> None:
    """Wrap every readable word inside ``element`` in a nested ``<span id="...">``."""
    pieces: list[str | etree._Element] = []
    if element.text:
        pieces.extend(_wrap_text_tokens(element.text, base_id, namespace, taken, word_ids))
    children = list(element)
    for child in children:
        tail = child.tail
        child.tail = None
        if isinstance(child.tag, str):
            tag = local_name(child.tag)
            if tag not in _SKIP_TAGS and tag not in _ATOMIC_TAGS and not _is_marker(child):
                _wrap_words_in_element(child, base_id, namespace, taken, word_ids)
        pieces.append(child)
        if tail:
            pieces.extend(_wrap_text_tokens(tail, base_id, namespace, taken, word_ids))
    _fill(element, pieces)


def annotate_word_spans(
    tree: etree._ElementTree,
    entries: list[TimedSentence],
) -> dict[str, list[str]]:
    """Inject nested word-level ``<span id="...">`` elements into ``tree`` for ``entries``.

    Builds the id index once in O(N) time so long chapters stay linear in time and memory.
    Returns a mapping from sentence ``fragment_id`` to its ordered list of word span ids.
    """
    root = tree.getroot()
    id_map: dict[str, etree._Element] = {}
    for element in root.iter():
        if isinstance(element.tag, str):
            ident = element.get("id")
            if ident and ident not in id_map:
                id_map[ident] = element
    taken = set(id_map)
    word_ids_by_sentence: dict[str, list[str]] = {}
    for entry in entries:
        sentence_id = entry.sentence.fragment_id
        if sentence_id in word_ids_by_sentence:
            continue
        container = id_map.get(sentence_id)
        if container is None:
            continue
        namespace = _namespace_of(container)
        word_ids: list[str] = []
        _wrap_words_in_element(container, sentence_id, namespace, taken, word_ids)
        word_ids_by_sentence[sentence_id] = word_ids
    return word_ids_by_sentence


def _word_clips_ms(
    entry: TimedSentence,
    track: AudioTrack,
    begin_ms: int,
    end_ms: int,
    word_ids: list[str],
) -> list[tuple[str, int, int]]:
    """Partition ``[begin_ms, end_ms]`` contiguously across ``word_ids`` with >=1 ms clips."""
    total_ms = end_ms - begin_ms
    if total_ms <= 0:
        return []
    if not word_ids:
        return [(entry.sentence.fragment_id, begin_ms, end_ms)]
    count = len(word_ids)
    if count == 1 or total_ms == 1:
        return [(word_ids[0], begin_ms, end_ms)]

    # Build raw target end boundaries (in file-local ms) for words 0..count-1.
    raw_ends: list[int] = []
    timings = entry.word_timings
    if timings and len(timings) == count:
        for idx, word in enumerate(timings):
            if idx == count - 1:
                raw_ends.append(end_ms)
            else:
                local_end = round((word.end - track.offset) * 1000)
                raw_ends.append(max(begin_ms, min(end_ms, local_end)))
    else:
        weights = (
            [max(1, len(w)) for w in entry.sentence.words]
            if len(entry.sentence.words) == count
            else [1] * count
        )
        total_weight = sum(weights)
        acc = 0
        for idx, weight in enumerate(weights):
            acc += weight
            if idx == count - 1:
                raw_ends.append(end_ms)
            else:
                raw_ends.append(begin_ms + round(total_ms * acc / total_weight))

    # Enforce strict positive millisecond spans while keeping the total equal to end_ms - begin_ms.
    clips: list[tuple[str, int, int]] = []
    cursor = begin_ms
    for idx, word_id in enumerate(word_ids):
        remaining_words = count - idx - 1
        max_end = end_ms - remaining_words if total_ms >= count else end_ms
        if idx == count - 1:
            stop = end_ms
        else:
            target = raw_ends[idx]
            if total_ms >= count:
                stop = max(cursor + 1, min(target, max_end))
            else:
                stop = max(cursor, min(target, end_ms))
        if stop > cursor:
            clips.append((word_id, cursor, stop))
            cursor = stop
    if not clips:
        return [(word_ids[0], begin_ms, end_ms)]
    if clips[-1][2] < end_ms:
        last_id, last_begin, _ = clips[-1]
        clips[-1] = (last_id, last_begin, end_ms)
    return clips


def _build_smil_word_streaming(
    smil_path: str,
    doc_path: str,
    entries: list[TimedSentence],
    tracks: dict[int, AudioTrack],
    audio_paths: dict[int, str],
    word_ids_by_sentence: dict[str, list[str]] | None,
) -> bytes:
    """Stream word-level SMIL directly to bytes so DOM peak memory stays O(depth)."""
    text_href = relative_href(smil_path, doc_path)
    buffer = io.BytesIO()
    seen_sentences: set[str] = set()

    with etree.xmlfile(buffer, encoding="utf-8") as xf:
        xf.write_declaration()
        with (
            xf.element(f"{{{SMIL_NS}}}smil", {"version": "3.0"}, nsmap=_NSMAP),
            xf.element(f"{{{SMIL_NS}}}body", {f"{{{EPUB_NS}}}textref": text_href}),
        ):
            open_seqs: list[tuple[str, object]] = []
            try:
                for entry in entries:
                    track = tracks[entry.track_index]
                    begin_ms, end_ms = _clip_milliseconds(entry, track)
                    if end_ms <= begin_ms:
                        continue
                    chain = entry.sentence.structure
                    shared = 0
                    while (
                        shared < len(open_seqs)
                        and shared < len(chain)
                        and open_seqs[shared][0] == chain[shared].container_id
                    ):
                        shared += 1
                    while len(open_seqs) > shared:
                        _, cm = open_seqs.pop()
                        cm.__exit__(None, None, None)
                    for level in chain[shared:]:
                        cm = xf.element(
                            f"{{{SMIL_NS}}}seq",
                            {
                                f"{{{EPUB_NS}}}textref": (
                                    f"{text_href}#{quote(level.container_id, safe='')}"
                                ),
                                f"{{{EPUB_NS}}}type": level.epub_type,
                            },
                        )
                        cm.__enter__()
                        open_seqs.append((level.container_id, cm))

                    sentence_id = entry.sentence.fragment_id
                    audio_href = _audio_src(smil_path, audio_paths[entry.track_index])
                    if word_ids_by_sentence is not None:
                        annotated_ids = word_ids_by_sentence.get(sentence_id)
                        # Fall back to the real sentence container id when no word spans exist
                        # (for example, an atomic-only <svg>/<math> or marker-only container).
                        word_ids = annotated_ids if annotated_ids else [sentence_id]
                    else:
                        derived = [w.fragment_id for w in entry.word_timings if w.fragment_id]
                        word_ids = derived or [
                            f"{sentence_id}-w{idx + 1}"
                            for idx in range(max(1, len(entry.sentence.words)))
                        ]

                    if sentence_id in seen_sentences:
                        # Continuation clip across a track boundary: keep final word active.
                        clips = [(word_ids[-1], begin_ms, end_ms)]
                    else:
                        seen_sentences.add(sentence_id)
                        clips = _word_clips_ms(entry, track, begin_ms, end_ms, word_ids)

                    with xf.element(
                        f"{{{SMIL_NS}}}seq",
                        {f"{{{EPUB_NS}}}textref": f"{text_href}#{quote(sentence_id, safe='')}"},
                    ):
                        for frag_id, w_begin_ms, w_end_ms in clips:
                            with xf.element(f"{{{SMIL_NS}}}par"):
                                with xf.element(
                                    f"{{{SMIL_NS}}}text",
                                    {"src": f"{text_href}#{quote(frag_id, safe='')}"},
                                ):
                                    pass
                                with xf.element(
                                    f"{{{SMIL_NS}}}audio",
                                    {
                                        "src": audio_href,
                                        "clipBegin": format_clock(w_begin_ms / 1000),
                                        "clipEnd": format_clock(w_end_ms / 1000),
                                    },
                                ):
                                    pass
            finally:
                while open_seqs:
                    _, cm = open_seqs.pop()
                    cm.__exit__(None, None, None)

    return buffer.getvalue()


def build_smil(
    smil_path: str,
    doc_path: str,
    entries: list[TimedSentence],
    tracks: dict[int, AudioTrack],
    audio_paths: dict[int, str],
    *,
    granularity: str = "sentence",
    word_ids_by_sentence: dict[str, list[str]] | None = None,
) -> bytes:
    """Serialise the overlay for one content document."""
    if granularity not in GRANULARITIES:
        raise InputError(
            f"unknown SMIL granularity '{granularity}': expected one of {', '.join(GRANULARITIES)}"
        )
    if granularity == "word":
        return _build_smil_word_streaming(
            smil_path,
            doc_path,
            entries,
            tracks,
            audio_paths,
            word_ids_by_sentence,
        )

    text_href = relative_href(smil_path, doc_path)
    root = etree.Element(f"{{{SMIL_NS}}}smil", nsmap=_NSMAP)
    root.set("version", "3.0")
    body = etree.SubElement(root, f"{{{SMIL_NS}}}body")
    body.set(f"{{{EPUB_NS}}}textref", text_href)

    # Open seqs, innermost last. Nesting has to mirror the document for escapability to work,
    # and entries arrive in document order, so a structure is left as soon as its ids stop matching.
    open_seqs: list[tuple[str, etree._Element]] = []
    for entry in entries:
        track = tracks[entry.track_index]
        begin_ms, end_ms = _clip_milliseconds(entry, track)
        if end_ms <= begin_ms:
            continue
        chain = entry.sentence.structure
        shared = 0
        while (
            shared < len(open_seqs)
            and shared < len(chain)
            and open_seqs[shared][0] == chain[shared].container_id
        ):
            shared += 1
        del open_seqs[shared:]
        for level in chain[shared:]:
            parent = open_seqs[-1][1] if open_seqs else body
            seq = etree.SubElement(parent, f"{{{SMIL_NS}}}seq")
            seq.set(f"{{{EPUB_NS}}}textref", f"{text_href}#{quote(level.container_id, safe='')}")
            seq.set(f"{{{EPUB_NS}}}type", level.epub_type)
            open_seqs.append((level.container_id, seq))
        container = open_seqs[-1][1] if open_seqs else body
        par = etree.SubElement(container, f"{{{SMIL_NS}}}par")
        text = etree.SubElement(par, f"{{{SMIL_NS}}}text")
        text.set("src", f"{text_href}#{quote(entry.sentence.fragment_id, safe='')}")
        audio = etree.SubElement(par, f"{{{SMIL_NS}}}audio")
        audio.set("src", _audio_src(smil_path, audio_paths[entry.track_index]))
        audio.set("clipBegin", format_clock(begin_ms / 1000))
        audio.set("clipEnd", format_clock(end_ms / 1000))
    return etree.tostring(root, xml_declaration=True, encoding="utf-8", pretty_print=True)


def overlay_duration(entries: list[TimedSentence], tracks: dict[int, AudioTrack]) -> float:
    """Playing time of an overlay: the sum of its clips, which is what media:duration means."""
    return sum(max(0, end - begin) for begin, end in (
        _clip_milliseconds(entry, tracks[entry.track_index]) for entry in entries
    )) / 1000
