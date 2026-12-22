"""Input discovery: patterns, directories, and the ordering between numbered files."""

import shutil
import subprocess

import pytest

from readalign.audio import (
    AudioTrack,
    Chapter,
    _chapters_from,
    _duration_of,
    _output_plan,
    discover_inputs,
    ffprobe,
    natural_key,
    plan_split_boundaries,
    plan_windows,
    prepare_tracks,
)
from readalign.errors import DRMError, InputError


def test_natural_order_puts_part2_before_part10():
    names = ["part10.mp3", "part2.mp3", "part1.mp3"]
    assert sorted(names, key=natural_key) == ["part1.mp3", "part2.mp3", "part10.mp3"]


def test_a_glob_pattern_is_expanded_in_natural_order(tmp_path):
    """The shell does not expand patterns for a native command on Windows, so readalign must."""
    for name in ("part10.mp3", "part2.mp3", "part1.mp3"):
        (tmp_path / name).write_bytes(b"x")
    assert discover_inputs(str(tmp_path / "part*.mp3")) == [
        str(tmp_path / "part1.mp3"),
        str(tmp_path / "part2.mp3"),
        str(tmp_path / "part10.mp3"),
    ]


def test_a_glob_that_matches_nothing_is_a_clear_error(tmp_path):
    with pytest.raises(InputError, match="matched no audio files"):
        discover_inputs(str(tmp_path / "book-*.mp3"))


def test_a_glob_skips_files_that_are_not_audio(tmp_path):
    (tmp_path / "a.mp3").write_bytes(b"x")
    (tmp_path / "cover.jpg").write_bytes(b"x")
    assert discover_inputs(str(tmp_path / "*")) == [str(tmp_path / "a.mp3")]


def test_a_drm_file_a_glob_matches_is_refused(tmp_path):
    (tmp_path / "a.mp3").write_bytes(b"x")
    (tmp_path / "b.aax").write_bytes(b"x")
    with pytest.raises(DRMError, match=r"b\.aax"):
        discover_inputs(str(tmp_path / "*"))


@pytest.mark.parametrize("duration", ["inf", "nan", "-1", "N/A", {}])
def test_invalid_audio_duration_is_rejected(duration):
    probe = {"format": {"duration": duration}, "streams": [{"codec_type": "audio"}]}
    with pytest.raises(InputError, match="no readable duration"):
        _duration_of(probe, "audio.mp3")


def test_invalid_chapter_marks_are_ignored():
    probe = {"chapters": [
        {"start_time": "nan", "end_time": "inf"},
        {"start_time": "-1", "end_time": "2"},
        {"start_time": "0", "end_time": "3"},
    ]}
    assert len(_chapters_from(probe)) == 1


def test_work_directory_cannot_overwrite_any_source_audio(tmp_path, monkeypatch):
    from readalign import audio

    directory = tmp_path / "audio"
    directory.mkdir()
    source = directory / "part001.mp3"
    source.write_bytes(b"original")
    monkeypatch.setattr(audio, "ffprobe", lambda path: {
        "streams": [{"codec_type": "audio", "codec_name": "mp3"}],
    })
    with pytest.raises(InputError, match="overwrite source audio"):
        prepare_tracks([str(source)], str(tmp_path), "96k", log=lambda *_: None)
    assert source.read_bytes() == b"original"


@pytest.mark.parametrize("codec,container,expected", [
    ("mp3", "mp3", (".mp3", "audio/mpeg", False)),
    ("aac", "mov,mp4,m4a,3gp,3g2,mj2", (".m4a", "audio/mp4", False)),
    ("opus", "ogg", (".opus", "audio/ogg; codecs=opus", False)),
    ("flac", "flac", (".m4a", "audio/mp4", True)),
])
def test_output_format_defaults_preserve_existing_behavior(codec, container, expected):
    probe = {"streams": [{"codec_type": "audio", "codec_name": codec}],
             "format": {"format_name": container}}
    assert _output_plan("source", probe) == expected
    assert _output_plan("source", probe, "mp3") == (".mp3", "audio/mpeg", codec != "mp3")


def test_unknown_audio_format_is_rejected(tmp_path):
    with pytest.raises(InputError, match="audio format"):
        prepare_tracks([], str(tmp_path), "96k", audio_format="wav")


@pytest.mark.skipif(not (shutil.which("ffmpeg") and shutil.which("ffprobe")),
                    reason="ffmpeg and ffprobe are needed")
@pytest.mark.parametrize("source_codec,suffix", [("aac", ".m4a"), ("libmp3lame", ".mp3")])
def test_mp3_mode_prepares_real_audio_without_changing_source(tmp_path, source_codec, suffix):
    source = tmp_path / ("narration" + suffix)
    subprocess.run([
        "ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "lavfi", "-i",
        "sine=frequency=440:duration=2", "-c:a", source_codec, str(source),
    ], check=True)
    original = source.read_bytes()
    tracks = prepare_tracks([str(source)], str(tmp_path / "work"), "96k",
                            log=lambda *_: None, audio_format="mp3")
    track, = tracks
    assert track.media_type == "audio/mpeg"
    assert track.path.endswith(".mp3")
    assert track.transcoded == (source_codec != "libmp3lame")
    assert 1.9 < track.duration < 2.2
    assert ffprobe(track.path)["streams"][0]["codec_name"] == "mp3"
    assert source.read_bytes() == original


@pytest.mark.skipif(not (shutil.which("ffmpeg") and shutil.which("ffprobe")),
                    reason="ffmpeg and ffprobe are needed")
def test_mp3_conversion_downmixes_surround_and_retains_chapters(tmp_path):
    source = tmp_path / "surround.m4a"
    metadata = tmp_path / "chapters.txt"
    metadata.write_text(";FFMETADATA1\n[CHAPTER]\nTIMEBASE=1/1000\nSTART=0\nEND=1000\n"
                        "title=First\n[CHAPTER]\nTIMEBASE=1/1000\nSTART=1000\nEND=2000\n"
                        "title=Second\n", encoding="utf-8")
    subprocess.run([
        "ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "lavfi", "-i",
        "anullsrc=r=48000:cl=5.1", "-i", str(metadata), "-map_metadata", "1",
        "-t", "2", "-c:a", "aac", str(source),
    ], check=True)
    original = source.read_bytes()
    track, = prepare_tracks([str(source)], str(tmp_path / "work"), "96k",
                            log=lambda *_: None, audio_format="mp3")
    probe = ffprobe(track.path)
    assert probe["streams"][0]["codec_name"] == "mp3"
    assert probe["streams"][0]["channels"] == 2
    assert [chapter.title for chapter in track.chapters] == ["First", "Second"]
    assert track.chapters[1].start == pytest.approx(1, abs=0.05)
    assert source.read_bytes() == original


def test_plan_split_boundaries_filters_degenerate_and_clamps_chapters():
    probe = {
        "chapters": [
            {"start_time": "-2", "end_time": "0", "tags": {"title": "Before"}},
            {"start_time": "0", "end_time": "0", "tags": {"title": "Zero"}},
            {"start_time": "0", "end_time": "10", "tags": {"title": "First"}},
            {"start_time": "10", "end_time": "10.005", "tags": {"title": "Tiny"}},
            {"start_time": "10", "end_time": "35", "tags": {"title": "Second"}},
            {"start_time": "40", "end_time": "50", "tags": {"title": "Outside"}},
        ]
    }
    assert plan_split_boundaries(probe, None, 30.0, max_seconds=60.0) == [
        (0.0, 10.0), (10.0, 30.0),
    ]
    assert plan_split_boundaries(probe, None, 30.0, max_seconds=60.0, use_chapters=False) == [
        (0.0, 30.0),
    ]
    single = {"chapters": [{"start_time": "2.0", "end_time": "30.0"}]}
    assert plan_split_boundaries(single, None, 30.0, max_seconds=60.0) == [(0.0, 30.0)]


def test_overlapping_and_container_chapters_pick_narrowest_title(monkeypatch, tmp_path):
    from readalign import audio

    source = tmp_path / "nested.m4a"
    source.write_bytes(b"x")
    monkeypatch.setattr(audio, "ffprobe", lambda _path: {
        "format": {"format_name": "mov,mp4,m4a,3gp,3g2,mj2", "duration": "30"},
        "streams": [{"codec_type": "audio", "codec_name": "aac"}],
        "chapters": [
            {"start_time": "0", "end_time": "30", "tags": {"title": "Full Book"}},
            {"start_time": "0", "end_time": "10", "tags": {"title": "Chapter 1"}},
            {"start_time": "10", "end_time": "22", "tags": {"title": "Chapter 2"}},
            {"start_time": "20", "end_time": "30", "tags": {"title": "Chapter 3"}},
        ],
    })
    planned = audio.plan_tracks([str(source)], split_chapters="always", max_track_minutes=45)
    assert [(item.start, item.end, item.title) for item in planned] == [
        (0.0, 10.0, "Chapter 1"),
        (10.0, 20.0, "Chapter 2"),
        (20.0, 30.0, "Chapter 3"),
    ]


def test_plan_split_boundaries_subdivides_at_silences_and_respects_zero_max(monkeypatch):
    from readalign import audio

    silences_seen = []

    def fake_silences(_path):
        silences_seen.append(True)
        return [(9.2, 9.8), (19.1, 19.9), (39.3, 39.7)]

    monkeypatch.setattr(audio, "detect_silences", fake_silences)

    assert plan_split_boundaries({}, "book.m4b", 25.0, max_seconds=10.0) == [
        (0.0, 9.5), (9.5, 19.5), (19.5, 25.0),
    ]
    assert len(silences_seen) == 1

    # Zero disables duration splitting when chapters are absent.
    assert plan_split_boundaries({}, "book.m4b", 5000.0, max_seconds=0) == [(0.0, 5000.0)]

    # Long chapters are subdivided while keeping valid chapter boundaries intact.
    probe = {
        "chapters": [
            {"start_time": "0", "end_time": "25"},
            {"start_time": "25", "end_time": "30"},
        ]
    }
    assert plan_split_boundaries(probe, "book.m4b", 30.0, max_seconds=10.0) == [
        (0.0, 9.5), (9.5, 19.5), (19.5, 25.0), (25.0, 30.0),
    ]
    assert plan_split_boundaries({}, "book.m4b", 25.0, max_seconds=10.0, use_silences=False) == [
        (0.0, 10.0), (10.0, 20.0), (20.0, 25.0),
    ]


def test_plan_windows_delegates_to_shared_boundary_planner():
    short = AudioTrack(
        index=1, source="a.m4b", path="a.m4b", href="audio/part001.m4a",
        media_type="audio/mp4", duration=20.0, offset=0.0,
        chapters=[Chapter(0.0, 10.0, "One"), Chapter(10.0, 20.0, "Two")],
    )
    assert plan_windows(short, 60.0) == [(0.0, 20.0)]
    long = AudioTrack(
        index=1, source="a.m4b", path="a.m4b", href="audio/part001.m4a",
        media_type="audio/mp4", duration=20.0, offset=0.0,
        chapters=[Chapter(0.0, 10.0, "One"), Chapter(10.0, 20.0, "Two")],
    )
    assert plan_windows(long, 12.0) == [(0.0, 10.0), (10.0, 20.0)]


@pytest.mark.skipif(not (shutil.which("ffmpeg") and shutil.which("ffprobe")),
                    reason="ffmpeg and ffprobe are needed")
@pytest.mark.parametrize("audio_format", ["auto", "mp3"])
def test_prepare_tracks_splits_chapters_with_exact_cumulative_offsets(tmp_path, audio_format):
    import math

    source = tmp_path / "book.m4a"
    metadata = tmp_path / "chapters.txt"
    metadata.write_text(
        ";FFMETADATA1\n"
        "[CHAPTER]\nTIMEBASE=1/1000\nSTART=0\nEND=2000\ntitle=Part A\n"
        "[CHAPTER]\nTIMEBASE=1/1000\nSTART=2000\nEND=4000\ntitle=Part B\n"
        "[CHAPTER]\nTIMEBASE=1/1000\nSTART=4000\nEND=6000\ntitle=Part C\n",
        encoding="utf-8",
    )
    subprocess.run([
        "ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "lavfi", "-i",
        "sine=frequency=440:duration=6", "-i", str(metadata), "-map_metadata", "1",
        "-c:a", "aac", str(source),
    ], check=True)
    tail = tmp_path / "epilogue.m4a"
    subprocess.run([
        "ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "lavfi", "-i",
        "sine=frequency=520:duration=2", "-c:a", "aac", str(tail),
    ], check=True)
    original = source.read_bytes()

    tracks = prepare_tracks(
        [str(source), str(tail)], str(tmp_path / "work"), "96k",
        log=lambda *_: None, audio_format=audio_format, split_chapters="auto",
    )
    assert len(tracks) == 4
    assert [track.index for track in tracks] == [1, 2, 3, 4]
    expected_suffix = ".mp3" if audio_format == "mp3" else ".m4a"
    assert [track.href for track in tracks] == [
        f"audio/part00{i}{expected_suffix}" for i in range(1, 5)
    ]
    assert [track.chapters[0].title for track in tracks[:3]] == ["Part A", "Part B", "Part C"]
    assert tracks[0].offset == 0.0
    for idx in range(1, len(tracks)):
        assert math.isclose(tracks[idx].offset, tracks[idx - 1].end, rel_tol=0, abs_tol=1e-6)
    for track in tracks[:3]:
        probed = ffprobe(track.path)
        assert probed.get("chapters", []) == []
        assert track.duration == pytest.approx(_duration_of(probed, track.path), abs=1e-6)
    assert source.read_bytes() == original


def test_discover_inputs_handles_square_brackets_in_paths(tmp_path):
    bracket_file = tmp_path / "Book Two [Unabridged].mp3"
    bracket_file.write_bytes(b"x")
    assert discover_inputs(str(bracket_file)) == [str(bracket_file)]

    bracket_dir = tmp_path / "Author [Draft]"
    bracket_dir.mkdir()
    part1 = bracket_dir / "part1 [a].mp3"
    part2 = bracket_dir / "part2 [b].mp3"
    part1.write_bytes(b"x")
    part2.write_bytes(b"x")
    assert discover_inputs(str(bracket_dir)) == [str(part1), str(part2)]


def test_output_plan_aac_and_allow_opus_false(monkeypatch, tmp_path):
    from readalign import audio

    opus_probe = {
        "streams": [{"codec_type": "audio", "codec_name": "opus"}],
        "format": {"format_name": "ogg", "duration": "10"},
    }
    mp3_probe = {
        "streams": [{"codec_type": "audio", "codec_name": "mp3"}],
        "format": {"format_name": "mp3", "duration": "10"},
    }
    aac_probe = {
        "streams": [{"codec_type": "audio", "codec_name": "aac"}],
        "format": {"format_name": "mov,mp4,m4a,3gp,3g2,mj2", "duration": "10"},
    }
    assert _output_plan("a.opus", opus_probe, "auto", allow_opus=True) == (
        ".opus", "audio/ogg; codecs=opus", False
    )
    assert _output_plan("a.opus", opus_probe, "auto", allow_opus=False) == (
        ".m4a", "audio/mp4", True
    )
    assert _output_plan("a.mp3", mp3_probe, "auto", allow_opus=False) == (
        ".mp3", "audio/mpeg", False
    )
    assert _output_plan("a.opus", opus_probe, "aac") == (".m4a", "audio/mp4", True)
    assert _output_plan("a.mp3", mp3_probe, "aac") == (".m4a", "audio/mp4", True)
    assert _output_plan("a.m4a", aac_probe, "aac") == (".m4a", "audio/mp4", False)

    source = tmp_path / "book.opus"
    source.write_bytes(b"x")
    monkeypatch.setattr(audio, "ffprobe", lambda _path: opus_probe)
    planned = audio.plan_tracks([str(source)], audio_format="auto", allow_opus=False)
    assert (planned[0].suffix, planned[0].media_type, planned[0].transcode) == (
        ".m4a", "audio/mp4", True
    )
    planned_aac = audio.plan_tracks([str(source)], audio_format="aac")
    assert (planned_aac[0].suffix, planned_aac[0].media_type, planned_aac[0].transcode) == (
        ".m4a", "audio/mp4", True
    )
