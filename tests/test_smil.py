import random
import tracemalloc

import pytest
from lxml import etree

from conftest import STRUCTURED, build_epub, make_tracks, speak
from readalign.align import TimedSentence, align
from readalign.clock import parse_clock
from readalign.epub import element_ids, load_epub
from readalign.errors import InputError
from readalign.smil import (
    EPUB_NS,
    SMIL_NS,
    annotate_word_spans,
    build_smil,
    continuous_clips,
    overlay_duration,
)


def test_continuous_clips_preserve_adjacent_clips_and_outer_boundaries(tmp_path):
    package = load_epub(build_epub(str(tmp_path / "input.epub")))
    sentences = package.docs[0].sentences
    tracks = make_tracks([20])
    entries = [TimedSentence(sentences[0], 2, 4, 1.0, 1),
               TimedSentence(sentences[1], 4, 7, 1.0, 1)]
    assert continuous_clips(entries, tracks) == entries
    assert continuous_clips([], tracks) == []
    assert continuous_clips(entries[:1], tracks) == entries[:1]


def test_gap_ending_at_track_boundary_does_not_add_zero_length_clip(tmp_path):
    package = load_epub(build_epub(str(tmp_path / "input.epub")))
    sentences = package.docs[0].sentences
    tracks = make_tracks([10, 10])
    entries = [TimedSentence(sentences[0], 2, 4, 1.0, 1),
               TimedSentence(sentences[1], 10, 12, 1.0, 2)]
    clips = continuous_clips(entries, tracks)
    assert [(entry.start, entry.end, entry.track_index) for entry in clips] == [
        (2, 10, 1), (10, 12, 2)]


def test_playback_does_not_repeat_overlapping_alignment_audio(tmp_path):
    package = load_epub(build_epub(str(tmp_path / "input.epub")))
    sentences = package.docs[0].sentences
    tracks = make_tracks([20])
    entries = [TimedSentence(sentences[0], 2, 6, 1.0, 1),
               TimedSentence(sentences[1], 4, 7, 1.0, 1)]
    clips = continuous_clips(entries, tracks)
    assert [(entry.start, entry.end) for entry in clips] == [(2, 4), (4, 7)]
    assert entries[0].end == 6


def test_submillisecond_boundary_never_serializes_an_empty_clip(tmp_path):
    package = load_epub(build_epub(str(tmp_path / "input.epub")))
    sentences = package.docs[0].sentences
    tracks = make_tracks([10, 10])
    entries = [TimedSentence(sentences[0], 2, 4, 1.0, 1),
               TimedSentence(sentences[1], 10.0001, 12, 1.0, 2)]
    clips = continuous_clips(entries, tracks)
    xml = build_smil("EPUB/test.smil", "EPUB/chapter1.xhtml", clips,
                     {track.index: track for track in tracks},
                     {track.index: track.href for track in tracks})
    audio = list(etree.fromstring(xml).iter(f"{{{SMIL_NS}}}audio"))
    assert len(audio) == 2
    assert all(parse_clock(item.get("clipEnd")) > parse_clock(item.get("clipBegin"))
               for item in audio)


@pytest.mark.parametrize("bad_start", [1, float("nan"), float("inf")])
def test_invalid_playback_order_or_timestamps_fail_clearly(tmp_path, bad_start):
    package = load_epub(build_epub(str(tmp_path / "input.epub")))
    sentences = package.docs[0].sentences
    tracks = make_tracks([20])
    entries = [TimedSentence(sentences[0], 2, 4, 1.0, 1),
               TimedSentence(sentences[1], bad_start, 7, 1.0, 1)]
    with pytest.raises(InputError):
        continuous_clips(entries, tracks)


def test_overlay_duration_matches_serialized_file_local_clocks(tmp_path):
    package = load_epub(build_epub(str(tmp_path / "input.epub")))
    tracks = make_tracks([10])
    entries = [TimedSentence(package.docs[0].sentences[0], 1.0004, 1.0006, 1.0, 1)]
    by_index = {1: tracks[0]}
    xml = build_smil("EPUB/test.smil", "EPUB/chapter1.xhtml", entries,
                     by_index, {1: tracks[0].href})
    audio = etree.fromstring(xml).find(f".//{{{SMIL_NS}}}audio")
    serialized = parse_clock(audio.get("clipEnd")) - parse_clock(audio.get("clipBegin"))
    assert overlay_duration(entries, by_index) == pytest.approx(serialized)


def test_duplicate_starts_do_not_replay_audio_or_emit_empty_highlights(tmp_path):
    package = load_epub(build_epub(str(tmp_path / "input.epub")))
    sentences = package.docs[0].sentences
    tracks = make_tracks([10])
    entries = [TimedSentence(sentences[0], 2, 4, 1.0, 1),
               TimedSentence(sentences[1], 2, 5, 1.0, 1)]
    assert continuous_clips(entries, tracks) == entries[1:]


@pytest.mark.parametrize("fault", ["unknown", "duplicate", "gap", "nonfinite", "outside"])
def test_invalid_track_timeline_fails_instead_of_silently_dropping_audio(tmp_path, fault):
    package = load_epub(build_epub(str(tmp_path / "input.epub")))
    tracks = make_tracks([10, 10])
    entry = TimedSentence(package.docs[0].sentences[0], 2, 4, 1.0, 1)
    if fault == "unknown":
        entry.track_index = 99
    elif fault == "duplicate":
        tracks[1].index = 1
    elif fault == "gap":
        tracks[1].offset += 1
    elif fault == "nonfinite":
        tracks[1].duration = float("inf")
    else:
        entry.end = 11
    with pytest.raises(InputError):
        continuous_clips([entry], tracks)


def test_randomized_file_local_clocks_are_contiguous_and_match_metadata(tmp_path):
    package = load_epub(build_epub(str(tmp_path / "input.epub")))
    sentence = package.docs[0].sentences[0]
    rng = random.Random(3)
    for _ in range(100):
        tracks = make_tracks([rng.uniform(5, 30) for _ in range(3)])
        by_index = {track.index: track for track in tracks}
        starts = sorted(rng.uniform(0.1, tracks[-1].end - 0.1) for _ in range(30))
        entries = []
        for start in starts:
            track = next(track for track in tracks if start < track.end)
            entries.append(TimedSentence(sentence, start, min(start + 0.05, track.end),
                                         1.0, track.index))
        clips = continuous_clips(entries, tracks)
        xml = build_smil("EPUB/test.smil", "EPUB/chapter1.xhtml", clips, by_index,
                         {track.index: track.href for track in tracks})
        previous = None
        milliseconds = 0
        for audio, clip in zip(etree.fromstring(xml).iter(f"{{{SMIL_NS}}}audio"),
                               clips, strict=True):
            begin = round(parse_clock(audio.get("clipBegin")) * 1000)
            end = round(parse_clock(audio.get("clipEnd")) * 1000)
            track = by_index[clip.track_index]
            assert 0 <= begin < end <= round(track.duration * 1000)
            if previous is not None:
                last_track, last_end = previous
                if last_track == track.index:
                    assert begin == last_end
                else:
                    assert last_end == round(by_index[last_track].duration * 1000)
                    assert begin == 0
            previous = track.index, end
            milliseconds += end - begin
        assert overlay_duration(clips, by_index) == milliseconds / 1000


def test_word_granularity_emits_nested_spans_and_contiguous_smil(tmp_path):
    chapters = [
        (
            "Inline",
            "<p>The <em>cold</em> wind blew hard.<a epub:type=\"noteref\" href=\"#fn1\">1</a> "
            "Nobody on the <strong>quay</strong> waved goodbye.</p>"
            "<aside epub:type=\"footnote\" id=\"fn1\"><p>Harbour note here.</p></aside>",
        )
    ]
    package = load_epub(build_epub(str(tmp_path / "inline.epub"), chapters=chapters))
    doc = package.docs[0]
    original_text = "".join(doc.tree.getroot().itertext())
    sentences = doc.sentences
    words = speak(sentences)
    tracks = make_tracks([words[-1].end + 2.0])
    result = align(sentences, words, tracks, log=lambda *_: None)
    clips = continuous_clips(result.timed, tracks)

    word_ids_by_sentence = annotate_word_spans(doc.tree, clips)
    # Wrapping words in nested spans must not drop or alter a single character of document text.
    assert "".join(doc.tree.getroot().itertext()) == original_text

    doc_ids = element_ids(doc.tree)
    for sentence in sentences:
        ids = word_ids_by_sentence[sentence.fragment_id]
        assert len(ids) == len(sentence.words)
        assert all(wid in doc_ids for wid in ids)

    by_index = {track.index: track for track in tracks}
    xml = build_smil(
        "EPUB/media-overlays/chapter1.smil",
        doc.zip_path,
        clips,
        by_index,
        {track.index: f"EPUB/{track.href}" for track in tracks},
        granularity="word",
        word_ids_by_sentence=word_ids_by_sentence,
    )
    root = etree.fromstring(xml)
    assert root.tag == f"{{{SMIL_NS}}}smil"
    assert root.get("version") == "3.0"

    # Skippable footnote seq is preserved, and each sentence has its own nested seq of word pars.
    footnote_seqs = [
        seq for seq in root.iter(f"{{{SMIL_NS}}}seq")
        if seq.get(f"{{{EPUB_NS}}}type") == "footnote"
    ]
    assert len(footnote_seqs) == 1

    pars = list(root.iter(f"{{{SMIL_NS}}}par"))
    total_words = sum(len(s.words) for s in sentences)
    assert len(pars) == total_words

    prev_end_ms = None
    total_ms = 0
    for par in pars:
        text = par.find(f"{{{SMIL_NS}}}text")
        audio = par.find(f"{{{SMIL_NS}}}audio")
        frag = text.get("src").rsplit("#", 1)[1]
        assert frag in doc_ids
        begin_ms = round(parse_clock(audio.get("clipBegin")) * 1000)
        end_ms = round(parse_clock(audio.get("clipEnd")) * 1000)
        assert end_ms > begin_ms
        if prev_end_ms is not None:
            assert begin_ms == prev_end_ms
        prev_end_ms = end_ms
        total_ms += end_ms - begin_ms

    assert overlay_duration(clips, by_index) == pytest.approx(total_ms / 1000)


def test_word_granularity_handles_track_boundary_continuation_and_rejects_unknown(tmp_path):
    package = load_epub(build_epub(str(tmp_path / "split.epub"), chapters=[("One", STRUCTURED)]))
    doc = package.docs[0]
    tracks = make_tracks([10, 10])
    entries = [
        TimedSentence(doc.sentences[0], 2.0, 4.0, 1.0, 1),
        TimedSentence(doc.sentences[1], 12.0, 14.0, 1.0, 2),
    ]
    clips = continuous_clips(entries, tracks)
    word_ids = annotate_word_spans(doc.tree, clips)
    by_index = {track.index: track for track in tracks}
    xml = build_smil(
        "EPUB/media-overlays/chapter1.smil",
        doc.zip_path,
        clips,
        by_index,
        {track.index: f"EPUB/{track.href}" for track in tracks},
        granularity="word",
        word_ids_by_sentence=word_ids,
    )
    root = etree.fromstring(xml)
    audio_nodes = list(root.iter(f"{{{SMIL_NS}}}audio"))
    # First sentence has 7 words + 1 continuation clip on track 2; second sentence has 6 words.
    assert len(audio_nodes) == len(doc.sentences[0].words) + 1 + len(doc.sentences[1].words)
    total_ms = sum(
        round(parse_clock(a.get("clipEnd")) * 1000) - round(parse_clock(a.get("clipBegin")) * 1000)
        for a in audio_nodes
    )
    assert overlay_duration(clips, by_index) == pytest.approx(total_ms / 1000)

    with pytest.raises(InputError, match="granularity"):
        build_smil(
            "EPUB/media-overlays/chapter1.smil",
            doc.zip_path,
            clips,
            by_index,
            {track.index: f"EPUB/{track.href}" for track in tracks},
            granularity="phoneme",
        )


def test_word_granularity_long_chapter_dom_memory_stays_bounded(tmp_path):
    # 600 sentences x 10 words = 6,000 word spans and 6,000 SMIL <par> nodes.
    long_body = "".join(
        f"<p>Voyage log entry number {idx} records calm wind across deep water.</p>"
        for idx in range(600)
    )
    epub_path = build_epub(str(tmp_path / "long_word.epub"), chapters=[("Long", long_body)])
    package = load_epub(epub_path)
    doc = package.docs[0]
    tracks = make_tracks([3600.0])
    by_index = {1: tracks[0]}
    entries = [
        TimedSentence(sentence, 1.0 + i * 3.0, 1.0 + i * 3.0 + 2.5, 1.0, 1)
        for i, sentence in enumerate(doc.sentences)
    ]
    clips = continuous_clips(entries, tracks)

    tracemalloc.start()
    try:
        word_ids = annotate_word_spans(doc.tree, clips)
        smil_bytes = build_smil(
            "EPUB/media-overlays/chapter1.smil",
            doc.zip_path,
            clips,
            by_index,
            {1: "EPUB/audio/part001.mp3"},
            granularity="word",
            word_ids_by_sentence=word_ids,
        )
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    # Streaming SMIL + linear id indexing keeps peak Python allocations well under 32 MiB.
    assert peak_bytes < 32 * 1024 * 1024
    root = etree.fromstring(smil_bytes)
    pars = list(root.iter(f"{{{SMIL_NS}}}par"))
    assert len(pars) == sum(len(s.words) for s in doc.sentences)
    doc_ids = element_ids(doc.tree)
    assert all(
        par.find(f"{{{SMIL_NS}}}text").get("src").rsplit("#", 1)[1] in doc_ids
        for par in pars[::50]
    )


def test_word_granularity_atomic_only_container_falls_back_to_sentence_id(tmp_path):
    chapters = [
        (
            "Atomic",
            '<p id="s-svg"><svg xmlns="http://www.w3.org/2000/svg"><text>Map</text></svg></p>'
            "<p>Normal narrated sentence.</p>",
        )
    ]
    package = load_epub(build_epub(str(tmp_path / "atomic.epub"), chapters=chapters))
    doc = package.docs[0]
    tracks = make_tracks([20.0])
    by_index = {1: tracks[0]}
    from readalign.epub import Sentence

    svg_sentence = Sentence(
        doc_index=0,
        index=0,
        fragment_id="s-svg",
        text="Map",
        words=["Map"],
    )
    entries = [
        TimedSentence(svg_sentence, 1.0, 2.5, 1.0, 1),
        TimedSentence(doc.sentences[0], 3.0, 5.0, 1.0, 1),
    ]
    clips = continuous_clips(entries, tracks)
    word_ids = annotate_word_spans(doc.tree, clips)
    assert word_ids["s-svg"] == []

    smil_bytes = build_smil(
        "EPUB/media-overlays/chapter1.smil",
        doc.zip_path,
        clips,
        by_index,
        {1: "EPUB/audio/part001.mp3"},
        granularity="word",
        word_ids_by_sentence=word_ids,
    )
    root = etree.fromstring(smil_bytes)
    doc_ids = element_ids(doc.tree)
    srcs = [text.get("src").rsplit("#", 1)[1] for text in root.iter(f"{{{SMIL_NS}}}text")]
    assert srcs[0] == "s-svg"
    assert all(frag in doc_ids for frag in srcs)
