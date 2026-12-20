"""The command line surface: defaults, exit codes, and refusals that stay readable."""

import json
import os
import shutil
import zipfile

import pytest

from conftest import build_epub
from readalign.cli import build_parser, main
from test_epub import ENCRYPTION

has_ffmpeg = shutil.which("ffmpeg") and shutil.which("ffprobe")


def test_defaults_match_the_documented_ones():
    args = build_parser().parse_args(["build", "--audio", "a", "--epub", "b", "--out", "c"])
    assert args.model == "large-v3-turbo"
    assert args.drift_threshold == 2.5
    assert args.sidecars is True
    assert args.dry_run is False
    assert args.language is None
    assert args.report is None
    assert args.audio_format == "auto"
    assert args.split_chapters == "auto"
    assert args.max_track_minutes == 45
    assert args.upgrade_epub2 is True
    assert args.aligner is None
    assert args.granularity == "sentence"
    assert args.external_audio_base is None


def test_split_chapters_options_and_validation(tmp_path, capsys):
    for policy in ("auto", "always", "never"):
        args = build_parser().parse_args(
            ["build", "--audio", "a", "--epub", "b", "--out", "c",
             "--split-chapters", policy, "--max-track-minutes", "0"]
        )
        assert args.split_chapters == policy
        assert args.max_track_minutes == 0
    with pytest.raises(SystemExit) as error:
        build_parser().parse_args(
            ["build", "--audio", "a", "--epub", "b", "--out", "c", "--split-chapters", "bogus"]
        )
    assert error.value.code == 2
    for bad in ("-1", "nan", "inf"):
        code = main(["build", "--audio", "unused", "--epub", "unused",
                     "--out", str(tmp_path / "out.epub"), f"--max-track-minutes={bad}"])
        assert code == 1
        assert "--max-track-minutes" in capsys.readouterr().err


def test_no_sidecars_flag():
    args = build_parser().parse_args(
        ["build", "--audio", "a", "--epub", "b", "--out", "c", "--no-sidecars"]
    )
    assert args.sidecars is False


def test_unknown_audio_format_is_an_argparse_error():
    with pytest.raises(SystemExit) as error:
        build_parser().parse_args(["build", "--audio", "a", "--epub", "b", "--out", "c",
                                  "--audio-format", "wav"])
    assert error.value.code == 2


def test_new_cli_flags_parse_and_validate_external_audio_base(tmp_path, capsys):
    args = build_parser().parse_args([
        "build", "--audio", "a", "--epub", "b", "--out", "c",
        "--aligner", "qwen3",
        "--granularity", "word",
        "--external-audio-base", "https://cdn.example.com/books/test",
    ])
    assert args.aligner == "qwen3"
    assert args.granularity == "word"
    assert args.external_audio_base == "https://cdn.example.com/books/test"

    with pytest.raises(SystemExit) as bad_aligner:
        build_parser().parse_args([
            "build", "--audio", "a", "--epub", "b", "--out", "c", "--aligner", "unknown",
        ])
    assert bad_aligner.value.code == 2

    with pytest.raises(SystemExit) as bad_gran:
        build_parser().parse_args([
            "build", "--audio", "a", "--epub", "b", "--out", "c", "--granularity", "char",
        ])
    assert bad_gran.value.code == 2

    code = main([
        "build", "--audio", "unused", "--epub", "unused",
        "--out", str(tmp_path / "out.epub"),
        "--external-audio-base", "ftp://not-allowed.example.com/audio",
    ])
    assert code == 1
    assert "--external-audio-base" in capsys.readouterr().err


@pytest.mark.skipif(not has_ffmpeg, reason="ffmpeg is needed")
def test_cli_aligner_qwen3_word_granularity_and_external_audio_end_to_end(tmp_path, monkeypatch):
    from conftest import speak
    from readalign import refine as refine_mod
    from readalign.cli import check_epub
    from readalign.epub import load_epub
    from test_output import silent_mp3

    epub = build_epub(str(tmp_path / "book.epub"))
    package = load_epub(epub)
    words = speak([sentence for doc in package.docs for sentence in doc.sentences])
    audio = silent_mp3(tmp_path / "narration.mp3", words[-1].end + 2.0)

    monkeypatch.setattr(
        "readalign.asr.transcribe_tracks",
        lambda *a, **k: (
            words,
            {"cached_tracks": 0, "seconds": 0, "device": "test", "language": "en"},
        ),
    )

    called = {}

    def fake_refine(result, tracks, *, device="auto", aligner="mms", language=None, log=print):
        called["aligner"] = aligner
        called["language"] = language
        return {
            "aligner": aligner,
            "model": refine_mod.QWEN3_MODEL_ID,
            "device": "cpu",
            "adjusted": len(result.timed),
            "failed_chunks": 0,
            "mean_shift": 0.01,
            "licence": refine_mod.QWEN3_LICENCE_NOTE,
        }

    monkeypatch.setattr(refine_mod, "refine", fake_refine)
    out = tmp_path / "qwen-word-remote.epub"
    code = main([
        "build", "--audio", str(audio), "--epub", epub, "--out", str(out),
        "--aligner", "qwen3",
        "--granularity", "word",
        "--external-audio-base", "https://cdn.example.com/voyage",
    ])
    assert code == 0
    assert called == {"aligner": "qwen3", "language": "en"}
    assert check_epub(str(out), probe_audio=True)["ok"]
    report = json.loads((tmp_path / "readalign-report.json").read_text(encoding="utf-8"))
    assert report["granularity"] == "word"
    assert report["external_audio_base"] == "https://cdn.example.com/voyage/"
    assert report["asr"]["refine"]["aligner"] == "qwen3"
    assert not any("CC BY-NC" in warning for warning in report["warnings"])


@pytest.mark.parametrize("protected", ["ebook", "output", "report"])
@pytest.mark.parametrize("stage", ["audio", "wav"])
def test_work_files_cannot_overwrite_protected_paths(tmp_path, monkeypatch, capsys,
                                                   protected, stage):
    from readalign import audio

    work = tmp_path / "work"
    target = work / stage / ("part001.mp3" if stage == "audio" else "part001.wav")
    target.parent.mkdir(parents=True)
    epub = build_epub(str(target if protected == "ebook" else tmp_path / "book.epub"))
    if protected != "ebook":
        target.write_bytes(b"previous successful output")
    original = target.read_bytes()
    narration = tmp_path / "narration.mp3"
    narration.write_bytes(b"input")
    monkeypatch.setattr(audio, "require_ffmpeg", lambda: None)
    monkeypatch.setattr(audio, "ffprobe", lambda *_: pytest.fail("must refuse before preparing"))
    args = ["build", "--audio", str(narration), "--epub", epub, "--out",
            str(target if protected == "output" else tmp_path / "out.epub"),
            "--work-dir", str(work)]
    if protected == "report":
        args += ["--report", str(target)]
    assert main(args) == 1
    assert "overwrite" in capsys.readouterr().err
    assert target.read_bytes() == original


@pytest.mark.parametrize("protected", ["ebook", "audio"])
def test_sidecar_directory_cannot_contain_protected_paths(tmp_path, monkeypatch, capsys,
                                                        protected):
    from readalign import audio

    directory = tmp_path / "out-sidecars"
    directory.mkdir()
    target = directory / ("chapter1.vtt" if protected != "audio" else "narration.mp3")
    epub = build_epub(str(target if protected == "ebook" else tmp_path / "book.epub"))
    narration = target if protected == "audio" else tmp_path / "narration.mp3"
    narration.write_bytes(b"input")
    original = target.read_bytes()
    monkeypatch.setattr(audio, "require_ffmpeg", lambda: None)
    monkeypatch.setattr(audio, "ffprobe", lambda *_: pytest.fail("must refuse before preparing"))
    assert main(["build", "--audio", str(narration), "--epub", epub, "--out",
                 str(tmp_path / "out.epub")]) == 1
    assert "sidecar" in capsys.readouterr().err
    assert target.read_bytes() == original


@pytest.mark.skipif(not has_ffmpeg, reason="ffmpeg is needed")
def test_no_sidecars_allows_input_in_sidecar_directory(tmp_path):
    from pathlib import Path

    directory = tmp_path / "out-sidecars"
    directory.mkdir()
    epub = build_epub(str(directory / "book.epub"))
    original = (directory / "book.epub").read_bytes()
    sample = Path(__file__).resolve().parent.parent / "examples" / "aesop" / "aesop-section-37.mp3"
    assert main(["build", "--audio", str(sample), "--epub", epub,
                 "--out", str(tmp_path / "out.epub"), "--no-sidecars", "--dry-run"]) == 0
    assert (directory / "book.epub").read_bytes() == original


@pytest.mark.skipif(not has_ffmpeg, reason="ffmpeg is needed")
def test_mp3_build_converts_aac_and_records_requested_format(tmp_path, monkeypatch):
    import subprocess

    from conftest import speak
    from readalign.audio import ffprobe
    from readalign.cli import check_epub
    from readalign.epub import load_epub

    epub = build_epub(str(tmp_path / "book.epub"))
    package = load_epub(epub)
    words = speak([sentence for doc in package.docs for sentence in doc.sentences])
    audio = tmp_path / "narration.m4a"
    subprocess.run([
        "ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "lavfi", "-i",
        "anullsrc=r=22050:cl=mono", "-t", str(words[-1].end + 2), "-c:a", "aac", str(audio),
    ], check=True)
    monkeypatch.setattr(
        "readalign.asr.transcribe_tracks",
        lambda *a, **k: (words, {"cached_tracks": 0, "seconds": 0, "device": "test"}),
    )
    out = tmp_path / "mp3.epub"
    assert main(["build", "--audio", str(audio), "--epub", epub, "--out", str(out),
                 "--audio-format", "mp3"]) == 0
    assert check_epub(str(out))["ok"]
    report = json.loads((tmp_path / "readalign-report.json").read_text(encoding="utf-8"))
    assert report["audio_format"] == "mp3"
    assert report["input"]["transcoded"] == ["narration.m4a"]
    with zipfile.ZipFile(out) as archive:
        audio_name, = [name for name in archive.namelist() if name.endswith(".mp3")]
        assert archive.getinfo(audio_name).compress_type == zipfile.ZIP_STORED
        prepared = tmp_path / "embedded.mp3"
        prepared.write_bytes(archive.read(audio_name))
        assert ffprobe(str(prepared))["streams"][0]["codec_name"] == "mp3"
    sidecars = json.loads((tmp_path / "mp3-sidecars" / "align.json").read_text(encoding="utf-8"))
    assert sidecars["audio"][0]["href"] == "audio/part001.mp3"
    assert all(row["audio"] == "audio/part001.mp3" for row in sidecars["alignment"])


def test_missing_subcommand_is_an_argparse_error(capsys):
    with pytest.raises(SystemExit):
        main([])
    assert "usage: readalign" in capsys.readouterr().err


def test_missing_epub_is_a_message_not_a_traceback(tmp_path, capsys):
    code = main(["build", "--audio", str(tmp_path), "--epub", str(tmp_path / "gone.epub"),
                 "--out", str(tmp_path / "out.epub"), "--dry-run"])
    assert code == 1
    assert "gone.epub" in capsys.readouterr().err


def test_drm_epub_exits_two(tmp_path, capsys):
    path = build_epub(str(tmp_path / "drm.epub"), extra={"META-INF/encryption.xml": ENCRYPTION})
    code = main(["build", "--audio", str(tmp_path), "--epub", path,
                 "--out", str(tmp_path / "out.epub"), "--dry-run"])
    assert code == 2
    assert "readalign does not handle DRM-protected files" in capsys.readouterr().err


@pytest.mark.skipif(not has_ffmpeg, reason="ffmpeg is needed")
def test_drm_audio_exits_two(tmp_path, capsys):
    (tmp_path / "book.aax").write_bytes(b"not really an audible file")
    epub = build_epub(str(tmp_path / "book.epub"))
    code = main(["build", "--audio", str(tmp_path / "book.aax"), "--epub", epub,
                 "--out", str(tmp_path / "out.epub"), "--dry-run"])
    assert code == 2
    err = capsys.readouterr().err
    assert "DRM" in err
    assert "book.aax" in err


@pytest.mark.skipif(not has_ffmpeg, reason="ffmpeg is needed")
def test_drm_file_in_an_audio_directory_is_named(tmp_path, capsys):
    from test_output import silent_mp3

    epub = build_epub(str(tmp_path / "book.epub"))
    audio = tmp_path / "audio"
    audio.mkdir()
    silent_mp3(audio / "part01.mp3", 5)
    (audio / "licence.acsm").write_bytes(b"a download ticket, not audio")
    code = main(["build", "--audio", str(audio), "--epub", epub,
                 "--out", str(tmp_path / "out.epub"), "--dry-run"])
    assert code == 2
    err = capsys.readouterr().err
    assert "licence.acsm" in err


@pytest.mark.skipif(not has_ffmpeg, reason="ffmpeg is needed")
def test_dry_run_prints_a_plan_and_writes_nothing(tmp_path, capsys):
    from test_output import silent_mp3

    epub = build_epub(str(tmp_path / "book.epub"))
    audio = tmp_path / "audio"
    audio.mkdir()
    silent_mp3(audio / "part01.mp3", 5)
    out = tmp_path / "out.epub"
    code = main(["build", "--audio", str(audio), "--epub", epub, "--out", str(out), "--dry-run"])
    output = capsys.readouterr().out
    assert code == 0
    assert "dry run" in output
    assert "documents      2 of 2 spine items carry text" in output
    assert not out.exists()


def test_empty_audio_directory_is_a_clear_error(tmp_path, capsys):
    epub = build_epub(str(tmp_path / "book.epub"))
    empty = tmp_path / "empty"
    empty.mkdir()
    code = main(["build", "--audio", str(empty), "--epub", epub,
                 "--out", str(tmp_path / "out.epub"), "--dry-run"])
    assert code == 1
    assert "no audio files" in capsys.readouterr().err.lower()


def test_check_on_an_epub_without_overlays(tmp_path, capsys):
    epub = build_epub(str(tmp_path / "plain.epub"))
    code = main(["check", epub, "--no-audio-probe"])
    assert code == 1
    assert "no spine document has a media-overlay attribute" in capsys.readouterr().err


def _rewrite(path, changes):
    """Copy an EPUB with some entries replaced, keeping the stored mimetype first."""
    with zipfile.ZipFile(path) as archive:
        entries = {name: archive.read(name) for name in archive.namelist()}
    entries.update(changes)
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, data in entries.items():
            if name == "mimetype":
                info = zipfile.ZipInfo(name)
                info.compress_type = zipfile.ZIP_STORED
                archive.writestr(info, data)
            else:
                archive.writestr(name, data)
    return path


def test_check_on_a_corrupt_container_is_one_line_not_a_traceback(tmp_path, capsys):
    path = str(tmp_path / "corrupt.epub")
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("mimetype", b"application/epub+zip")
        archive.writestr("META-INF/container.xml", b"<container version=1.0><oops")
    code = main(["check", path])
    assert code == 1
    err = capsys.readouterr().err
    assert "container.xml is not well-formed XML" in err
    assert "Traceback" not in err


def test_check_on_a_corrupt_package_document_is_one_line(tmp_path, capsys):
    path = build_epub(str(tmp_path / "corrupt-opf.epub"))
    path = _rewrite(path, {"EPUB/package.opf": b"<?xml version=1.0?><package><manifest>"})
    code = main(["check", path, "--no-audio-probe"])
    assert code == 1
    assert "package document EPUB/package.opf is not well-formed XML" in capsys.readouterr().err


def test_check_reports_a_broken_overlay_as_a_finding_not_a_crash(tmp_path, capsys):
    path = build_epub(str(tmp_path / "brokensmil.epub"))
    with zipfile.ZipFile(path) as archive:
        opf = archive.read("EPUB/package.opf")
    path = _rewrite(
        path,
        {
            "EPUB/package.opf": opf.replace(
                b'<item id="c1" href="chapter1.xhtml" media-type="application/xhtml+xml"/>',
                b'<item id="c1" href="chapter1.xhtml" media-type="application/xhtml+xml" '
                b'media-overlay="ov1"/>',
            ).replace(
                b"</manifest>",
                b'<item id="ov1" href="ov1.smil" media-type="application/smil+xml"/></manifest>',
            ),
            "EPUB/ov1.smil": b"<smil xmlns=http://www.w3.org/ns/SMIL broken",
        },
    )
    code = main(["check", path, "--no-audio-probe"])
    assert code == 1
    assert "ov1.smil: the overlay is not well-formed XML" in capsys.readouterr().err


def test_negative_drift_threshold_is_refused(tmp_path, capsys):
    epub = build_epub(str(tmp_path / "book.epub"))
    code = main(["build", "--audio", str(tmp_path), "--epub", epub,
                 "--out", str(tmp_path / "out.epub"), "--drift-threshold", "-1"])
    assert code == 1
    assert "--drift-threshold" in capsys.readouterr().err


@pytest.mark.parametrize("value", ["nan", "inf", "-inf", "0"])
def test_nonfinite_or_zero_drift_threshold_is_refused(tmp_path, capsys, value):
    code = main(["build", "--audio", "unused", "--epub", "unused",
                 "--out", str(tmp_path / "out.epub"), f"--drift-threshold={value}"])
    assert code == 1
    assert "finite positive" in capsys.readouterr().err


@pytest.mark.parametrize("value", ["nan", "inf", "-inf", "-0.1", "1.1"])
def test_invalid_token_match_threshold_is_refused(tmp_path, capsys, value):
    code = main(["build", "--audio", "unused", "--epub", "unused",
                 "--out", str(tmp_path / "out.epub"), f"--min-token-match={value}"])
    assert code == 1
    assert "--min-token-match" in capsys.readouterr().err


@pytest.mark.parametrize("kind", ["hardlink", "symlink"])
def test_output_alias_cannot_overwrite_ebook(tmp_path, capsys, kind):
    epub = build_epub(str(tmp_path / "book.epub"))
    original = (tmp_path / "book.epub").read_bytes()
    out = tmp_path / "alias.epub"
    try:
        if kind == "hardlink":
            os.link(epub, out)
        else:
            out.symlink_to(epub)
    except OSError:
        pytest.skip(f"{kind} unavailable on this filesystem")
    code = main(["build", "--audio", "unused", "--epub", epub, "--out", str(out)])
    assert code == 1
    assert "overwrite your ebook" in capsys.readouterr().err
    assert (tmp_path / "book.epub").read_bytes() == original


@pytest.mark.skipif(not has_ffmpeg, reason="ffmpeg is needed")
@pytest.mark.parametrize("threshold,expected", [("0", 0), ("0.5", 0), ("1", 5)])
@pytest.mark.parametrize("custom_report", [False, True])
def test_build_token_match_gate_keeps_inspectable_outputs(
    tmp_path, monkeypatch, capsys, threshold, expected, custom_report,
):
    from conftest import speak
    from readalign.epub import load_epub
    from test_output import silent_mp3

    epub = build_epub(str(tmp_path / "book.epub"))
    package = load_epub(epub)
    words = speak([sentence for doc in package.docs for sentence in doc.sentences])
    # Omit one interior word, leaving enough anchors for a low-drift alignment.
    del words[len(words) // 2]
    audio = silent_mp3(tmp_path / "narration.mp3", words[-1].end + 2)
    monkeypatch.setattr(
        "readalign.asr.transcribe_tracks",
        lambda *a, **k: (words, {"cached_tracks": 0, "seconds": 0, "device": "test"}),
    )
    out = tmp_path / "out.epub"
    report_path = (tmp_path / "reports" / "voyage.json" if custom_report
                   else tmp_path / "readalign-report.json")
    code = main(["build", "--audio", audio, "--epub", epub, "--out", str(out),
                 "--min-token-match", threshold,
                 *(["--report", str(report_path)] if custom_report else [])])
    assert code == expected
    output = capsys.readouterr()
    if expected == 5:
        assert "--min-token-match" in output.err
        assert str(report_path) in output.err
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["token_match_gate"] == {
        "threshold": float(threshold), "passed": expected == 0,
    }
    assert 0.5 < report["coverage"]["token_match_rate"] < 1
    assert out.is_file()
    assert (tmp_path / "out-sidecars" / "align.json").is_file()
    assert main(["check", str(out)]) == 0


@pytest.mark.parametrize("target", ["book.epub", "out.epub", "out-sidecars/align.json"])
def test_report_cannot_overwrite_ebook_or_sidecars(tmp_path, capsys, target):
    epub = build_epub(str(tmp_path / "book.epub"))
    code = main(["build", "--audio", "unused", "--epub", epub,
                 "--out", str(tmp_path / "out.epub"), "--report", str(tmp_path / target)])
    assert code == 1
    assert "--report" in capsys.readouterr().err


def test_zero_beam_size_is_rejected_before_loading_inputs(tmp_path, capsys):
    code = main(["build", "--audio", "unused", "--epub", "unused", "--beam-size", "0",
                 "--out", str(tmp_path / "out.epub")])
    assert code == 1
    assert "--beam-size" in capsys.readouterr().err


def test_missing_validator_is_rejected_before_transcription(tmp_path, capsys):
    code = main(["build", "--audio", "unused", "--epub", "unused",
                 "--out", str(tmp_path / "out.epub"), "--verify", str(tmp_path / "missing.jar")])
    assert code == 1
    assert "--verify" in capsys.readouterr().err


def test_corrupt_zip_member_is_a_readable_check_error(tmp_path, capsys):
    path = tmp_path / "corrupt.epub"
    build_epub(str(path))
    with zipfile.ZipFile(path) as archive:
        info = archive.getinfo("META-INF/container.xml")
        offset = info.header_offset + 30 + len(info.filename.encode()) + len(info.extra)
    data = bytearray(path.read_bytes())
    data[offset] ^= 0xFF
    path.write_bytes(data)
    assert main(["check", str(path), "--no-audio-probe"]) == 1
    assert "not a readable EPUB" in capsys.readouterr().err


@pytest.mark.parametrize("protected", ["ebook", "output", "report"])
@pytest.mark.parametrize("stage", ["audio", "wav"])
def test_work_files_cannot_overwrite_protected_paths_when_one_file_splits(
    tmp_path, monkeypatch, capsys, protected, stage,
):
    from readalign import audio

    work = tmp_path / "work"
    target = work / stage / ("part003.m4a" if stage == "audio" else "part003.wav")
    target.parent.mkdir(parents=True)
    epub = build_epub(str(target if protected == "ebook" else tmp_path / "book.epub"))
    if protected != "ebook":
        target.write_bytes(b"protected split target")
    original = target.read_bytes()
    narration = tmp_path / "narration.m4a"
    narration.write_bytes(b"input")
    monkeypatch.setattr(audio, "require_ffmpeg", lambda: None)
    monkeypatch.setattr(audio, "ffprobe", lambda _path: {
        "format": {"format_name": "mov,mp4,m4a,3gp,3g2,mj2", "duration": "30"},
        "streams": [{"codec_type": "audio", "codec_name": "aac"}],
        "chapters": [
            {"start_time": "0", "end_time": "10", "tags": {"title": "One"}},
            {"start_time": "10", "end_time": "20", "tags": {"title": "Two"}},
            {"start_time": "20", "end_time": "30", "tags": {"title": "Three"}},
        ],
    })
    monkeypatch.setattr(
        audio, "prepare_tracks", lambda *a, **k: pytest.fail("must refuse before running ffmpeg")
    )
    args = ["build", "--audio", str(narration), "--epub", epub, "--out",
            str(target if protected == "output" else tmp_path / "out.epub"),
            "--work-dir", str(work)]
    if protected == "report":
        args += ["--report", str(target)]
    assert main(args) == 1
    assert "overwrite" in capsys.readouterr().err
    assert target.read_bytes() == original


def _write_multichapter_m4a(path, chapter_durations=(3.0, 3.0)):
    import subprocess

    total = sum(chapter_durations)
    lines = [";FFMETADATA1"]
    cursor_ms = 0
    for index, seconds in enumerate(chapter_durations, start=1):
        end_ms = cursor_ms + round(seconds * 1000)
        lines.extend([
            "[CHAPTER]",
            "TIMEBASE=1/1000",
            f"START={cursor_ms}",
            f"END={end_ms}",
            f"title=Chapter {index}",
        ])
        cursor_ms = end_ms
    metadata = path.with_suffix(".chapters.txt")
    metadata.write_text("\n".join(lines) + "\n", encoding="utf-8")
    subprocess.run([
        "ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "lavfi", "-i",
        "anullsrc=r=22050:cl=mono", "-i", str(metadata), "-map_metadata", "1",
        "-t", str(total), "-c:a", "aac", str(path),
    ], check=True)


@pytest.mark.skipif(not has_ffmpeg, reason="ffmpeg is needed")
@pytest.mark.parametrize("policy,expected_tracks", [("auto", 3), ("always", 3), ("never", 1)])
def test_dry_run_respects_split_chapters_policy(tmp_path, capsys, policy, expected_tracks):
    epub = build_epub(str(tmp_path / "book.epub"))
    source = tmp_path / "book.m4a"
    _write_multichapter_m4a(source, (2.0, 2.0, 2.0))
    out = tmp_path / "out.epub"
    code = main([
        "build", "--audio", str(source), "--epub", epub, "--out", str(out),
        "--split-chapters", policy, "--dry-run",
    ])
    output = capsys.readouterr().out
    assert code == 0
    if expected_tracks > 1:
        assert f"{expected_tracks} track(s) from 1 source file(s)" in output
        assert "part001.m4a (book.m4a: Chapter 1)" in output
    else:
        assert "1 file(s)" in output
    assert not out.exists()


@pytest.mark.skipif(not has_ffmpeg, reason="ffmpeg is needed")
@pytest.mark.parametrize("audio_format", ["auto", "mp3"])
def test_build_splits_multichapter_m4a_and_passes_check_epub(tmp_path, monkeypatch, audio_format):
    from conftest import speak
    from readalign.cli import check_epub
    from readalign.epub import load_epub

    epub = build_epub(str(tmp_path / "book.epub"))
    package = load_epub(epub)
    doc0_words = speak(package.docs[0].sentences, rate=0.2, start=0.2, gap=0.1)
    doc1_start = doc0_words[-1].end + 2.5
    doc1_words = speak(package.docs[1].sentences, rate=0.2, start=doc1_start, gap=0.1)
    words = [*doc0_words, *doc1_words]

    split_at = doc0_words[-1].end + 1.0
    ch2_len = max(3.0, words[-1].end - split_at + 1.5)
    audio = tmp_path / "audiobook.m4a"
    _write_multichapter_m4a(audio, (split_at, ch2_len))

    monkeypatch.setattr(
        "readalign.asr.transcribe_tracks",
        lambda *a, **k: (words, {"cached_tracks": 0, "seconds": 0, "device": "test"}),
    )
    out = tmp_path / "split.epub"
    code = main([
        "build", "--audio", str(audio), "--epub", epub, "--out", str(out),
        "--audio-format", audio_format, "--split-chapters", "auto",
    ])
    assert code == 0
    findings = check_epub(str(out), probe_audio=True)
    assert findings["ok"]
    assert findings["errors"] == []

    suffix = ".mp3" if audio_format == "mp3" else ".m4a"
    with zipfile.ZipFile(out) as archive:
        audio_entries = sorted(
            name for name in archive.namelist()
            if name.startswith("EPUB/audio/part") and name.endswith(suffix)
        )
        assert audio_entries == [f"EPUB/audio/part001{suffix}", f"EPUB/audio/part002{suffix}"]
        for entry in audio_entries:
            assert archive.getinfo(entry).compress_type == zipfile.ZIP_STORED

    report = json.loads((tmp_path / "readalign-report.json").read_text(encoding="utf-8"))
    assert report["split_chapters"] == "auto"
    assert report["input"]["source_files"] == 1
    assert report["input"]["prepared_tracks"] == 2
    assert report["input"]["split_chapters"] == "auto"
    assert report["asr"]["split_chapters"] == "auto"
    assert report["input"]["audio_files"] == ["audiobook.m4a"]

    sidecars = json.loads((tmp_path / "split-sidecars" / "align.json").read_text(encoding="utf-8"))
    assert [row["href"] for row in sidecars["audio"]] == [
        f"audio/part001{suffix}", f"audio/part002{suffix}",
    ]
