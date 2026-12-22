"""Alignment behaviour on transcripts that are deliberately wrong in realistic ways."""

import pytest

from conftest import build_epub, make_tracks, speak
from readalign.align import align, align_tokens
from readalign.epub import load_epub
from readalign.errors import AlignmentError


def book(tmp_path, name="align.epub", chapters=None):
    path = build_epub(str(tmp_path / name), **({"chapters": chapters} if chapters else {}))
    package = load_epub(path)
    return package, [sentence for doc in package.docs for sentence in doc.sentences]


def test_perfect_transcript_times_everything(tmp_path):
    _, sentences = book(tmp_path)
    words = speak(sentences)
    result = align(sentences, words, make_tracks([600.0]), log=lambda *_: None)
    assert len(result.timed) == len(sentences)
    assert max(entry.drift for entry in result.timed) < 0.5
    assert all(entry.confidence == 1.0 for entry in result.timed)


def test_timings_are_monotonic(tmp_path):
    _, sentences = book(tmp_path)
    result = align(sentences, speak(sentences), make_tracks([600.0]), log=lambda *_: None)
    moments = [(entry.start, entry.end) for entry in result.timed]
    assert moments == sorted(moments)
    assert all(end > start for start, end in moments)


def test_narrator_front_matter_shifts_the_book(tmp_path):
    """A LibriVox intro has no counterpart in the ebook and must not drag timings backwards."""
    _, sentences = book(tmp_path)
    intro = ["This is a LibriVox recording all LibriVox recordings are in the public domain"]
    result = align(sentences, speak(sentences, lead_in=intro), make_tracks([600.0]),
                   log=lambda *_: None)
    assert len(result.timed) == len(sentences)
    assert result.timed[0].start > 3.0


def test_book_front_matter_with_no_narration_is_trimmed(tmp_path):
    _, sentences = book(tmp_path)
    narrated = sentences[3:]
    result = align(sentences, speak(narrated), make_tracks([600.0]), log=lambda *_: None)
    assert result.trimmed_head == 3
    assert {entry.sentence.fragment_id for entry in result.timed} == {
        sentence.fragment_id for sentence in narrated
    }


def test_a_skipped_passage_is_interpolated_not_dropped(tmp_path):
    _, sentences = book(tmp_path)
    spoken = sentences[:2] + sentences[4:]
    result = align(sentences, speak(spoken), make_tracks([600.0]), log=lambda *_: None)
    timed = {entry.sentence.fragment_id: entry for entry in result.timed}
    assert sentences[2].fragment_id in timed
    assert timed[sentences[2].fragment_id].interpolated


def test_clip_end_is_clamped_to_the_track(tmp_path):
    _, sentences = book(tmp_path)
    words = speak(sentences)
    tracks = make_tracks([words[-1].end - 1.0])
    result = align(sentences, words, tracks, log=lambda *_: None)
    assert result.timed[-1].end <= tracks[-1].end
    assert any(entry.clamped for entry in result.timed)


def test_sentences_are_assigned_to_the_right_track(tmp_path):
    _, sentences = book(tmp_path)
    words = speak(sentences)
    half = words[len(words) // 2].start
    result = align(sentences, words, make_tracks([half, 600.0]), log=lambda *_: None)
    assert {entry.track_index for entry in result.timed} == {1, 2}
    for entry in result.timed:
        assert entry.track_index == (1 if entry.start < half else 2)


def test_no_sentences_is_a_clear_error():
    with pytest.raises(AlignmentError, match="no sentences"):
        align([], [], make_tracks([10.0]), log=lambda *_: None)


def test_silent_audio_is_a_clear_error(tmp_path):
    _, sentences = book(tmp_path)
    with pytest.raises(AlignmentError, match="no words"):
        align(sentences, [], make_tracks([10.0]), log=lambda *_: None)


def test_a_different_book_is_refused(tmp_path):
    _, sentences = book(tmp_path)
    from readalign.asr import Word

    spoken = ["alpha", "bravo", "charlie", "delta", "echo", "foxtrot"] * 40
    noise = [Word(token, i * 0.3, i * 0.3 + 0.3, 0.9) for i, token in enumerate(spoken)]
    with pytest.raises(AlignmentError, match="matched the ebook"):
        align(sentences, noise, make_tracks([600.0]), log=lambda *_: None)


def test_align_tokens_finds_the_long_common_run():
    book_tokens = [f"w{i}" for i in range(500)]
    asr_tokens = ["junk", "junk", *book_tokens[10:490], "junk"]
    pairs, unaligned = align_tokens(book_tokens, asr_tokens)
    assert len(pairs) >= 470
    assert all(book_tokens[b] == asr_tokens[a] for b, a in pairs)
    assert pairs == sorted(pairs)
    assert all(region[1] > region[0] or region[3] > region[2] for region in unaligned)


def test_unaligned_regions_carry_an_excerpt_of_the_book(tmp_path, monkeypatch):
    """The report quotes the book's own words for a stretch the narration never matched."""
    import readalign.align as align_module
    from readalign.asr import Word
    from readalign.textnorm import tokenize_words

    monkeypatch.setattr(align_module, "SMALL_REGION", 5)
    monkeypatch.setattr(align_module, "MAX_DIFF_CELLS", 100)
    _, sentences = book(tmp_path)

    noise = [
        Word(f"static{i}", i * 0.3, i * 0.3 + 0.25, 0.9) for i in range(20)
    ]
    result = align(
        sentences, noise + speak(sentences[2:4], start=8.0), make_tracks([600.0]),
        log=lambda *_: None,
    )
    assert result.unaligned_regions

    # The first region is the whole of the unmatched front matter: sentences zero and one,
    # whose raw spelling the excerpt must quote exactly.
    expected: list[str] = []
    for sentence in sentences[:2]:
        _, origins = tokenize_words(sentence.words)
        expected.extend(sentence.words[origin] for origin in origins)
    assert result.unaligned_regions[0]["excerpt"] == " ".join(expected)


def test_consecutive_sentences_near_track_end_stay_ordered_for_smil(tmp_path):
    """Sentences clustered within 50ms of track end must never step backwards."""
    from readalign.align import TimedSentence, enforce_monotonic
    from readalign.smil import continuous_clips

    _, sentences = book(tmp_path)
    tracks = make_tracks([10.0])
    timed = [
        TimedSentence(sentences[0], 9.97, 10.0, 1.0, 1),
        TimedSentence(sentences[1], 9.98, 10.0, 1.0, 1),
    ]
    enforce_monotonic(timed, tracks)
    assert timed[0].start <= timed[1].start < timed[1].end <= tracks[0].end
    clips = continuous_clips(timed, tracks)
    assert clips
    assert all(0.0 <= clip.start < clip.end <= 10.0 for clip in clips)


def test_enforce_monotonic_without_drift_repairs_refined_bounds(tmp_path):
    from readalign.align import TimedSentence, enforce_monotonic
    from readalign.smil import continuous_clips

    _, sentences = book(tmp_path)
    tracks = make_tracks([10.0, 10.0])
    timed = [
        TimedSentence(sentences[0], -0.2, 0.1, 1.0, 1),
        TimedSentence(sentences[1], 10.0, 10.2, 1.0, 1),
        TimedSentence(sentences[2], 9.9, 10.5, 1.0, 2),
    ]
    enforce_monotonic(timed, tracks, record_drift=False)
    assert all(entry.drift == 0.0 and not entry.clamped for entry in timed)
    clips = continuous_clips(timed, tracks)
    assert len(clips) == 3


def test_load_chapter_map_validates_entries(tmp_path):
    import json

    from readalign.align import load_chapter_map
    from readalign.errors import InputError

    valid_list = tmp_path / "map.json"
    valid_list.write_text(
        json.dumps([
            {"document": "chapter1.xhtml", "audio": "part001.mp3"},
            {"document": "chapter2.xhtml", "track": 2, "start": 5, "end": 45.5},
            {"document": "front*.xhtml", "skip": True},
        ]),
        encoding="utf-8",
    )
    rules = load_chapter_map(str(valid_list))
    assert len(rules) == 3
    assert rules[1]["start"] == 5.0
    assert rules[1]["end"] == 45.5
    assert rules[2]["skip"] is True

    wrapped = tmp_path / "wrapped.json"
    wrapped.write_text(
        json.dumps({"chapters": [{"doc_index": 0, "audio": 1}]}), encoding="utf-8"
    )
    assert load_chapter_map(str(wrapped)) == [{"doc_index": 0, "skip": False, "audio": 1}]

    bad_cases = [
        {"document": "ch1.xhtml", "audio": "a.mp3", "start": 10, "end": 5},
        {"document": "ch1.xhtml", "audio": "a.mp3", "start": -1},
        {"document": "ch1.xhtml", "audio": "a.mp3", "end": 0},
        {"document": "ch1.xhtml"},
        {"audio": "a.mp3"},
        {"document": "ch1.xhtml", "track": True},
        {"document": "ch1.xhtml", "skip": "yes"},
    ]
    for idx, bad in enumerate(bad_cases):
        bad_file = tmp_path / f"bad-{idx}.json"
        bad_file.write_text(json.dumps([bad]), encoding="utf-8")
        with pytest.raises(InputError):
            load_chapter_map(str(bad_file))

    with pytest.raises(InputError):
        load_chapter_map(str(tmp_path / "missing.json"))


def test_align_with_chapter_map_pins_tracks_and_skips_docs(tmp_path):
    chapters = [
        ("Front", "<p>Unnarrated copyright notice page.</p>"),
        ("One", "<p>The ship left the harbour at dawn. Nobody on the quay waved.</p>"),
        ("Two", "<p>The ship left the harbour at dawn. Ice formed along the deck.</p>"),
    ]
    package, sentences = book(tmp_path, "mapped.epub", chapters=chapters)
    doc_hrefs = {index: doc.href for index, doc in enumerate(package.docs)}
    doc1 = [s for s in sentences if s.doc_index == 1]
    doc2 = [s for s in sentences if s.doc_index == 2]

    # Put doc1 audio in track 1 (0..30s) and doc2 audio in track 2 (30..60s).
    words = speak(doc1, start=1.0) + speak(doc2, start=31.0)
    tracks = make_tracks([30.0, 30.0])
    chapter_map = [
        {"document": "chapter1.xhtml", "skip": True},
        {"document": "chapter2.xhtml", "audio": "part001.mp3"},
        {"document": "chapter3.xhtml", "track": 2},
    ]
    result = align(
        sentences, words, tracks, chapter_map=chapter_map, doc_hrefs=doc_hrefs, log=lambda *_: None
    )
    assert all(s.doc_index == 0 for s in result.skipped)
    for entry in result.timed:
        if entry.sentence.doc_index == 1:
            assert entry.track_index == 1
        elif entry.sentence.doc_index == 2:
            assert entry.track_index == 2


def test_align_with_chapter_map_window_and_unmapped_remaining(tmp_path):
    chapters = [
        ("One", "<p>Alpha one alpha two alpha three.</p>"),
        ("Two", "<p>Beta one beta two beta three.</p>"),
    ]
    package, sentences = book(tmp_path, "window.epub", chapters=chapters)
    doc_hrefs = {index: doc.href for index, doc in enumerate(package.docs)}
    doc0 = [s for s in sentences if s.doc_index == 0]
    doc1 = [s for s in sentences if s.doc_index == 1]
    # Duplicate doc0 text inside 0..10s, real doc0 in 10..20s, unmapped doc1 in 20..30s.
    words = speak(doc0, start=0.5) + speak(doc0, start=10.5) + speak(doc1, start=20.5)
    tracks = make_tracks([40.0])
    chapter_map = [{"document": "chapter1.xhtml", "track": 1, "start": 10.0, "end": 20.0}]
    logs = []
    result = align(
        sentences, words, tracks, chapter_map=chapter_map, doc_hrefs=doc_hrefs, log=logs.append
    )
    by_doc = {entry.sentence.doc_index: entry for entry in result.timed}
    assert by_doc[0].start >= 10.0
    assert by_doc[1].start >= 20.0


def test_align_with_chapter_map_warns_when_out_of_order(tmp_path):
    from readalign.smil import continuous_clips

    chapters = [
        ("One", "<p>First chapter spoken early here. Another sentence follows now.</p>"),
        ("Two", "<p>Second chapter spoken later here. Final sentence wraps up.</p>"),
    ]
    package, sentences = book(tmp_path, "ooo.epub", chapters=chapters)
    doc_hrefs = {index: doc.href for index, doc in enumerate(package.docs)}
    doc0 = [s for s in sentences if s.doc_index == 0]
    doc1 = [s for s in sentences if s.doc_index == 1]
    words = speak(doc1, start=1.0) + speak(doc0, start=21.0)
    tracks = make_tracks([20.0, 20.0])
    chapter_map = [
        {"document": "chapter1.xhtml", "track": 2},
        {"document": "chapter2.xhtml", "track": 1},
    ]
    logs = []
    result = align(
        sentences, words, tracks, chapter_map=chapter_map, doc_hrefs=doc_hrefs, log=logs.append
    )
    assert any("warning:" in line and "earlier than" in line for line in logs)
    assert any("earlier than" in line for line in result.warnings)
    assert result.timed
    for entry in result.timed:
        track = tracks[entry.track_index - 1]
        assert track.offset <= entry.start < entry.end <= track.end
    clips = continuous_clips(result.timed, tracks)
    assert len(clips) == len(result.timed)
    assert all(
        tracks[clip.track_index - 1].offset <= clip.start < clip.end
        <= tracks[clip.track_index - 1].end
        for clip in clips
    )


def test_align_with_chapter_map_warns_on_unmatched_rules(tmp_path):
    chapters = [("One", "<p>The ship left the harbour at dawn.</p>")]
    package, sentences = book(tmp_path, "unmatched_rule.epub", chapters=chapters)
    doc_hrefs = {index: doc.href for index, doc in enumerate(package.docs)}
    logs = []
    result = align(
        sentences,
        speak(sentences, start=1.0),
        make_tracks([30.0]),
        chapter_map=[
            {"document": "chapter1.xhtml", "track": 1},
            {"document": "chaptr2_typo.xhtml", "track": 1},
            {"doc_index": 99, "track": 1},
        ],
        doc_hrefs=doc_hrefs,
        log=logs.append,
    )
    assert any("chaptr2_typo.xhtml" in w for w in result.warnings)
    assert any("doc_index=99" in w for w in result.warnings)
    assert sum("matched no document" in line for line in logs) == 2


def test_align_records_token_pairs(tmp_path):
    _, sentences = book(tmp_path, "pairs.epub")
    result = align(sentences, speak(sentences), make_tracks([600.0]), log=lambda *_: None)
    assert len(result.token_pairs) == result.matched_tokens
    assert result.token_pairs == sorted(result.token_pairs)


def test_align_with_chapter_map_missing_audio_raises(tmp_path):
    package, sentences = book(tmp_path, "missing_audio.epub")
    doc_hrefs = {index: doc.href for index, doc in enumerate(package.docs)}
    with pytest.raises(AlignmentError, match="missing audio"):
        align(
            sentences,
            speak(sentences),
            make_tracks([60.0]),
            chapter_map=[{"document": "chapter1.xhtml", "audio": "nope.mp3"}],
            doc_hrefs=doc_hrefs,
            log=lambda *_: None,
        )
