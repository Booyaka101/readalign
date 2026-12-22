"""Integration tests for v1.7 CLI flags, subcommands, language plumbing, and public API."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import zipfile
from urllib.parse import unquote

import pytest

import readalign
from conftest import build_epub, make_tracks
from readalign import align as align_mod
from readalign import asr, audio, cli, epub, patch, proofing
from readalign.asr import Word
from readalign.errors import InputError


def _fake_audio_pipeline(monkeypatch, duration: float = 20.0):
    """Stub ffmpeg/audio prep so CLI tests run without external media tools."""

    def fake_discover(source: str) -> list[str]:
        return [os.path.abspath(source)]

    def fake_plan(sources, **kwargs):
        return make_tracks([duration])

    def fake_prepare(
        sources, work_dir, bitrate, log=print, audio_format="auto", allow_opus=True, planned=None
    ):
        audio_dir = os.path.join(work_dir, "audio")
        os.makedirs(audio_dir, exist_ok=True)
        tracks = make_tracks([duration])
        path = os.path.join(audio_dir, "part001.mp3")
        with open(path, "wb") as handle:
            handle.write(b"ID3" + b"\x00" * 64)
        tracks[0].source = sources[0]
        tracks[0].path = path
        return tracks

    monkeypatch.setattr(audio, "require_ffmpeg", lambda: None)
    monkeypatch.setattr(audio, "discover_inputs", fake_discover)
    monkeypatch.setattr(audio, "plan_tracks", fake_plan)
    monkeypatch.setattr(audio, "prepare_tracks", fake_prepare)
    monkeypatch.setattr(audio, "decode_wav", lambda track, work_dir: track.path)
    monkeypatch.setattr(patch, "require_ffmpeg", lambda: None)
    monkeypatch.setattr(patch, "discover_inputs", fake_discover)
    monkeypatch.setattr(patch, "plan_tracks", fake_plan)
    monkeypatch.setattr(patch, "prepare_tracks", fake_prepare)


def _words_from_epub(epub_path: str, *, skip_docs=(), language=None) -> list[Word]:
    pkg = epub.load_epub(epub_path, skip_docs=skip_docs, language=language)
    words: list[Word] = []
    clock = 1.0
    for doc in pkg.docs:
        for sentence in doc.sentences:
            for token in sentence.words:
                words.append(Word(token, clock, clock + 0.25, 0.96))
                clock += 0.3
            clock += 0.4
    return words


def test_top_level_api_reexports_and_options():
    assert readalign.BuildOptions is readalign.api.BuildOptions
    assert readalign.BuildResult is readalign.api.BuildResult
    assert readalign.PatchOptions is readalign.api.PatchOptions
    assert readalign.ProofOptions is readalign.api.ProofOptions
    assert readalign.build_book is readalign.api.build_book
    assert readalign.check_book is readalign.api.check_book
    assert readalign.patch_book is readalign.api.patch_book
    assert readalign.proof_book is readalign.api.proof_book
    assert readalign.batch_build is readalign.api.batch_build

    opts = readalign.BuildOptions(
        epub="book.epub",
        audio="book.mp3",
        out="out.epub",
        asr_backend="mlx",
        batch_size=4,
        highlight_color="#ffee99",
        highlight_css="custom.css",
        accessibility_metadata=True,
        preset="apple-books",
        skip_doc=("cover.xhtml", "toc.xhtml"),
        chapters="map.json",
        proof_report=True,
    )
    ns = opts.to_namespace()
    assert ns.asr_backend == "mlx"
    assert ns.batch_size == 4
    assert ns.highlight_color == "#ffee99"
    assert ns.highlight_css == "custom.css"
    assert ns.accessibility_metadata is True
    assert ns.preset == "apple-books"
    assert ns.skip_doc == ["cover.xhtml", "toc.xhtml"]
    assert ns.chapters == "map.json"
    assert ns.proof_report == "auto"


def test_language_plumbing_epub_align_and_proofing(tmp_path):
    es_epub = build_epub(
        str(tmp_path / "es.epub"),
        chapters=[("Capitulo", "<p>Hola Sra. Garcia. Como esta hoy?</p>")],
    )
    pkg_es = epub.load_epub(es_epub, language="es")
    assert len(pkg_es.docs[0].sentences) == 2
    assert "Sra. Garcia." in pkg_es.docs[0].sentences[0].text

    zh_epub = build_epub(
        str(tmp_path / "zh.epub"),
        chapters=[("Chapter", "<p>第一句。第二句！</p>")],  # noqa: RUF001
    )
    pkg_zh = epub.load_epub(zh_epub, language="zh")
    assert len(pkg_zh.docs[0].sentences) == 2

    tracks = make_tracks([10.0])
    zh_words = [
        Word("第", 0.5, 0.7, 0.99),
        Word("一", 0.7, 0.9, 0.99),
        Word("句", 0.9, 1.1, 0.99),
        Word("第", 1.5, 1.7, 0.99),
        Word("二", 1.7, 1.9, 0.99),
        Word("句", 1.9, 2.1, 0.99),
    ]
    all_sents = [s for doc in pkg_zh.docs for s in doc.sentences]
    result = align_mod.align(all_sents, zh_words, tracks, language="zh", log=lambda *_: None)
    assert result.matched_tokens == 6

    analysis = proofing.analyze_narration(
        all_sents,
        zh_words,
        result,
        tracks,
        doc_hrefs={0: pkg_zh.docs[0].href},
        language="zh",
    )
    assert analysis["summary"]["omission"] == 0
    assert analysis["summary"]["substitution"] == 0


def test_build_v17_flags_check_and_patch(tmp_path, monkeypatch, capsys):
    src_epub = build_epub(str(tmp_path / "book.epub"))
    audio_file = tmp_path / "book.mp3"
    audio_file.write_bytes(b"ID3" + b"\x00" * 64)
    out_epub = tmp_path / "out.epub"
    report_path = tmp_path / "report.json"
    css_path = tmp_path / "custom.css"
    css_path.write_text(".-epub-media-overlay-active { background-color: #d7ecff; }\n", "utf-8")
    chapters_path = tmp_path / "chapters.json"
    chapters_path.write_text(
        json.dumps([{"document": "chapter2.xhtml", "track": 1, "start": 0, "end": 60}]),
        encoding="utf-8",
    )

    _fake_audio_pipeline(monkeypatch, duration=60.0)
    captured: dict = {}

    def fake_transcribe(tracks, **kwargs):
        captured["transcribe"] = kwargs
        words = _words_from_epub(src_epub, skip_docs=("chapter1.xhtml",))
        return words, {
            "device": "cpu",
            "compute_type": "int8",
            "model": kwargs["model_name"],
            "backend": "faster-whisper",
            "batch_size": kwargs["batch_size"],
            "cached_tracks": 0,
            "language": "en",
            "seconds": 0.1,
        }

    monkeypatch.setattr(asr, "transcribe_tracks", fake_transcribe)

    rc = cli.main(
        [
            "build",
            "--epub",
            src_epub,
            "--audio",
            str(audio_file),
            "--out",
            str(out_epub),
            "--report",
            str(report_path),
            "--asr-backend",
            "faster-whisper",
            "--batch-size",
            "2",
            "--granularity",
            "word",
            "--highlight-color",
            "#cde5ff",
            "--highlight-css",
            str(css_path),
            "--accessibility-metadata",
            "--preset",
            "apple-books",
            "--skip-doc",
            "chapter1.xhtml",
            "--chapters",
            str(chapters_path),
            "--proof-report",
            "--no-cache",
            "--quiet",
        ]
    )
    assert rc == 0
    assert captured["transcribe"]["backend"] == "faster-whisper"
    assert captured["transcribe"]["batch_size"] == 2

    assert out_epub.is_file()
    proof_html = tmp_path / "out-proof.html"
    assert proof_html.is_file()
    proof_text = proof_html.read_text(encoding="utf-8")
    proof_src = re.search(r'<audio[^>]*data-track="1"[^>]*src="([^"]+)"', proof_text)
    assert proof_src is not None
    assert "audio/part001" not in proof_src.group(1)
    assert (proof_html.parent / unquote(proof_src.group(1))).resolve() == audio_file.resolve()
    assert (proof_html.parent / unquote(proof_src.group(1))).is_file()

    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["asr_backend"] == "faster-whisper"
    assert report["batch_size"] == 2
    assert report["granularity"] == "word"
    assert report["accessibility_metadata"] is True
    assert report["preset"] == "apple-books"
    assert report["skipped_docs"] == ["chapter1.xhtml"]
    assert report["proof_report"] == str(proof_html)

    sidecar_dir = tmp_path / "out-sidecars"
    align_json = sidecar_dir / "align.json"
    assert align_json.is_file()
    align_data = json.loads(align_json.read_text(encoding="utf-8"))
    assert "words" in align_data["alignment"][0]
    vtts = list(sidecar_dir.glob("*.vtt"))
    assert vtts
    assert "<00:" in vtts[0].read_text(encoding="utf-8")

    # check --a11y --preset apple-books (JSON + text)
    capsys.readouterr()
    rc = cli.main(["check", str(out_epub), "--no-audio-probe", "--a11y", "--preset", "apple-books",
                   "--json"])
    assert rc == 0
    findings = json.loads(capsys.readouterr().out)
    assert findings["ok"] is True
    assert findings["accessibility"]["ok"] is True
    assert findings["preset"]["ok"] is True

    # check_book API supports the same audit options
    api_findings = readalign.check_book(
        str(out_epub), probe_audio=False, accessibility=True, preset="apple-books"
    )
    assert api_findings["ok"] is True

    # patch subcommand rebuilds overlays with highlight/a11y/preset without calling ASR
    def fail_transcribe(*args, **kwargs):
        raise AssertionError("ASR must not run during patch")

    monkeypatch.setattr(asr, "transcribe_tracks", fail_transcribe)
    patched_epub = tmp_path / "patched.epub"
    rc = cli.main(
        [
            "patch",
            "--epub",
            src_epub,
            "--audio",
            str(audio_file),
            "--align",
            str(align_json),
            "--out",
            str(patched_epub),
            "--granularity",
            "word",
            "--highlight-color",
            "#ffe066",
            "--accessibility-metadata",
            "--preset",
            "apple-books",
            "--quiet",
        ]
    )
    assert rc == 0
    assert patched_epub.is_file()
    with zipfile.ZipFile(patched_epub) as archive:
        opf = archive.read("EPUB/package.opf").decode("utf-8")
        css = archive.read("EPUB/css/readalign.css").decode("utf-8")
    assert "synchronizedAudioText" in opf
    assert "#ffe066" in css


def test_check_a11y_fails_on_missing_metadata(tmp_path, capsys):
    src_epub = build_epub(str(tmp_path / "plain.epub"))
    rc = cli.main(["check", src_epub, "--no-audio-probe", "--accessibility", "--preset",
                   "apple-books"])
    assert rc == 1
    captured = capsys.readouterr()
    assert "accessibility  failed" in captured.out
    assert "preset         apple-books (failed)" in captured.out
    assert "[a11y]" in captured.err
    assert "[apple-books]" in captured.err


def test_build_rejects_bad_highlight_css_and_proof_report_overwrite(tmp_path):
    src_epub = build_epub(str(tmp_path / "book.epub"))
    audio_file = tmp_path / "book.mp3"
    audio_file.write_bytes(b"ID3")
    out_epub = tmp_path / "out.epub"

    with pytest.raises(InputError, match="highlight-css"):
        cli.run_build(
            readalign.BuildOptions(
                epub=src_epub,
                audio=str(audio_file),
                out=str(out_epub),
                highlight_css=str(tmp_path / "missing.css"),
            ).to_namespace()
        )

    with pytest.raises(InputError, match="proof-report"):
        cli.run_build(
            readalign.BuildOptions(
                epub=src_epub,
                audio=str(audio_file),
                out=str(out_epub),
                proof_report=str(out_epub),
            ).to_namespace()
        )


def test_proof_subcommand_writes_bundle(tmp_path, monkeypatch):
    src_epub = build_epub(str(tmp_path / "book.epub"))
    audio_file = tmp_path / "book.mp3"
    audio_file.write_bytes(b"ID3" + b"\x00" * 64)
    out_dir = tmp_path / "proof-out"
    _fake_audio_pipeline(monkeypatch, duration=60.0)

    def fake_transcribe(tracks, **kwargs):
        words = _words_from_epub(src_epub)
        # Drop one word to trigger an omission pickup.
        return words[:-1], {
            "device": "cpu",
            "compute_type": "int8",
            "model": kwargs["model_name"],
            "backend": kwargs["backend"],
            "batch_size": kwargs["batch_size"],
            "cached_tracks": 0,
            "language": "en",
            "seconds": 0.1,
        }

    monkeypatch.setattr(asr, "transcribe_tracks", fake_transcribe)
    rc = cli.main(
        [
            "proof",
            "--epub",
            src_epub,
            "--audio",
            str(audio_file),
            "--out-dir",
            str(out_dir),
            "--daw",
            "reaper",
            "--long-pause-seconds",
            "2.0",
            "--min-confidence",
            "0.8",
            "--asr-backend",
            "faster-whisper",
            "--batch-size",
            "1",
            "--no-cache",
            "--quiet",
        ]
    )
    assert rc == 0
    for name in ("proof-report.json", "pickups.md", "pickups.csv", "markers-reaper.csv",
                 "proof.html"):
        assert (out_dir / name).is_file()
    proof_html = out_dir / "proof.html"
    proof_text = proof_html.read_text(encoding="utf-8")
    proof_src = re.search(r'<audio[^>]*data-track="1"[^>]*src="([^"]+)"', proof_text)
    assert proof_src is not None
    assert "audio/part001" not in proof_src.group(1)
    assert (proof_html.parent / unquote(proof_src.group(1))).resolve() == audio_file.resolve()
    assert (proof_html.parent / unquote(proof_src.group(1))).is_file()


def test_invalid_chapters_fails_before_audio_prep_and_asr(tmp_path, monkeypatch):
    src_epub = build_epub(str(tmp_path / "book.epub"))
    audio_file = tmp_path / "book.mp3"
    audio_file.write_bytes(b"ID3")
    bad_chapters = tmp_path / "bad-chapters.json"
    bad_chapters.write_text(json.dumps({"chapter1.xhtml": {"track": 1}}), encoding="utf-8")

    def fail_prepare(*args, **kwargs):
        raise AssertionError("prepare_tracks must not run for invalid --chapters")

    def fail_transcribe(*args, **kwargs):
        raise AssertionError("transcribe_tracks must not run for invalid --chapters")

    monkeypatch.setattr(audio, "prepare_tracks", fail_prepare)
    monkeypatch.setattr(asr, "transcribe_tracks", fail_transcribe)

    with pytest.raises(InputError, match="chapter map"):
        cli.run_build(
            readalign.BuildOptions(
                epub=src_epub,
                audio=str(audio_file),
                out=str(tmp_path / "out.epub"),
                chapters=str(bad_chapters),
            ).to_namespace()
        )

    proof_args = cli.build_parser().parse_args(
        [
            "proof",
            "--epub",
            src_epub,
            "--audio",
            str(audio_file),
            "--out-dir",
            str(tmp_path / "proof-out"),
            "--chapters",
            str(bad_chapters),
        ]
    )
    with pytest.raises(InputError, match="chapter map"):
        cli.run_proof(proof_args)


def test_batch_and_watch_subcommands_forward_flags(tmp_path, monkeypatch):
    lib_dir = tmp_path / "lib"
    lib_dir.mkdir()
    epub_path = build_epub(str(lib_dir / "sample.epub"))
    audio_path = lib_dir / "sample.mp3"
    audio_path.write_bytes(b"ID3")
    out_dir = tmp_path / "out"
    seen: list[readalign.BuildOptions] = []

    def fake_build_book(options, *, log=None):
        seen.append(options)
        return readalign.BuildResult(
            exit_code=0,
            output=options.out,
            report_path=options.report or str(tmp_path / "r.json"),
            report={},
            ok=True,
        )

    monkeypatch.setattr(readalign.api, "build_book", fake_build_book)

    rc = cli.main(
        [
            "batch",
            "--library",
            str(tmp_path / "lib"),
            "--out",
            str(out_dir),
            "--asr-backend",
            "faster-whisper",
            "--batch-size",
            "3",
            "--preset",
            "apple-books",
            "--skip-doc",
            "cover.xhtml",
            "--proof-report",
            "--quiet",
        ]
    )
    assert rc == 0
    assert len(seen) == 1
    assert seen[0].epub == os.path.abspath(epub_path)
    assert seen[0].batch_size == 3
    assert seen[0].preset == "apple-books"
    assert seen[0].skip_doc == ("cover.xhtml",)
    assert seen[0].proof_report == "auto"

    seen.clear()
    watch_out = tmp_path / "watch-out"
    rc = cli.main(
        [
            "watch",
            "--in",
            str(tmp_path / "lib"),
            "--out",
            str(watch_out),
            "--settle",
            "0",
            "--once",
            "--granularity",
            "word",
            "--accessibility-metadata",
            "--quiet",
        ]
    )
    assert rc == 0
    assert len(seen) == 1
    assert seen[0].granularity == "word"
    assert seen[0].accessibility_metadata is True


def test_build_book_with_print_log_does_not_recurse(tmp_path, monkeypatch):
    out_epub = tmp_path / "out.epub"

    def fake_run_build(args):
        print("hello from run_build")
        return 0

    monkeypatch.setattr(cli, "run_build", fake_run_build)
    result = readalign.build_book(
        readalign.BuildOptions(
            epub=str(tmp_path / "a.epub"),
            audio=str(tmp_path / "a.mp3"),
            out=str(out_epub),
            quiet=False,
        ),
        log=print,
    )
    assert result.ok is True


def test_apple_books_preset_transcodes_real_opus_to_aac(tmp_path, monkeypatch, capsys):
    if shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None:
        pytest.skip("ffmpeg and ffprobe are required")

    opus_path = tmp_path / "narration.opus"
    res = subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=4",
            "-c:a",
            "libopus",
            str(opus_path),
        ],
        capture_output=True,
        text=True,
    )
    if res.returncode != 0:
        pytest.skip(f"ffmpeg libopus unavailable: {res.stderr.strip()}")

    src_epub = build_epub(
        str(tmp_path / "book.epub"),
        chapters=[("One", "<p>Hello world. Goodbye world.</p>")],
    )
    out_epub = tmp_path / "apple.epub"
    report_path = tmp_path / "report.json"

    def fake_transcribe(tracks, **kwargs):
        return (
            [
                Word("Hello", 0.2, 0.7, 0.98),
                Word("world.", 0.7, 1.3, 0.98),
                Word("Goodbye", 1.8, 2.4, 0.98),
                Word("world.", 2.4, 3.0, 0.98),
            ],
            {
                "device": "cpu",
                "compute_type": "int8",
                "model": kwargs["model_name"],
                "backend": "faster-whisper",
                "batch_size": 1,
                "cached_tracks": 0,
                "language": "en",
                "seconds": 0.05,
            },
        )

    monkeypatch.setattr(asr, "transcribe_tracks", fake_transcribe)

    rc = cli.main(
        [
            "build",
            "--epub",
            src_epub,
            "--audio",
            str(opus_path),
            "--out",
            str(out_epub),
            "--report",
            str(report_path),
            "--preset",
            "apple-books",
            "--no-cache",
            "--no-sidecars",
            "--quiet",
        ]
    )
    assert rc == 0
    with zipfile.ZipFile(out_epub) as archive:
        names = archive.namelist()
    assert any(name.endswith(".m4a") for name in names)
    assert not any(name.endswith(".opus") for name in names)

    capsys.readouterr()
    rc = cli.main(
        ["check", str(out_epub), "--a11y", "--preset", "apple-books", "--json"]
    )
    assert rc == 0
    findings = json.loads(capsys.readouterr().out)
    assert findings["ok"] is True
    assert findings["accessibility"]["ok"] is True
    assert findings["preset"]["ok"] is True


def test_batch_and_watch_reject_explicit_proof_report_path(tmp_path):
    shared_html = str(tmp_path / "shared.html")
    batch_args = cli.build_parser().parse_args(
        [
            "batch",
            "--library",
            str(tmp_path),
            "--out",
            str(tmp_path / "out"),
            "--proof-report",
            shared_html,
        ]
    )
    with pytest.raises(InputError, match="bare --proof-report"):
        cli.run_batch_cmd(batch_args)

    watch_args = cli.build_parser().parse_args(
        [
            "watch",
            "--in",
            str(tmp_path),
            "--out",
            str(tmp_path / "out"),
            "--once",
            "--proof-report",
            shared_html,
        ]
    )
    with pytest.raises(InputError, match="bare --proof-report"):
        cli.run_watch_cmd(watch_args)


def test_patch_cli_skip_doc_language_and_use_clip_times(tmp_path, monkeypatch):
    seen: dict = {}

    def fake_patch_epub(epub_path, audio_input, align_path, out_path, **kwargs):
        seen["kwargs"] = kwargs
        return {
            "out": out_path,
            "matched_sentences": 2,
            "total_sentences": 2,
            "overlays": 1,
        }

    monkeypatch.setattr(patch, "patch_epub", fake_patch_epub)
    rc = cli.main(
        [
            "patch",
            "--epub",
            str(tmp_path / "book.epub"),
            "--audio",
            str(tmp_path / "book.mp3"),
            "--align",
            str(tmp_path / "align.json"),
            "--out",
            str(tmp_path / "out.epub"),
            "--skip-doc",
            "cover.xhtml",
            "--skip-doc",
            "toc.xhtml",
            "--language",
            "de",
            "--use-clip-times",
            "--audio-format",
            "aac",
            "--quiet",
        ]
    )
    assert rc == 0
    assert seen["kwargs"]["skip_docs"] == ("cover.xhtml", "toc.xhtml")
    assert seen["kwargs"]["language"] == "de"
    assert seen["kwargs"]["prefer_clip_times"] is True
    assert seen["kwargs"]["audio_format"] == "aac"

    seen.clear()
    readalign.patch_book(
        readalign.PatchOptions(
            epub=str(tmp_path / "book.epub"),
            audio=str(tmp_path / "book.mp3"),
            align=str(tmp_path / "align.json"),
            out=str(tmp_path / "out.epub"),
            skip_doc=("cover.xhtml",),
            language="fr",
            prefer_clip_times=True,
            quiet=True,
        )
    )
    assert seen["kwargs"]["skip_docs"] == ("cover.xhtml",)
    assert seen["kwargs"]["language"] == "fr"
    assert seen["kwargs"]["prefer_clip_times"] is True


def test_unmatched_skip_doc_surfaces_in_build_and_proof_reports(tmp_path, monkeypatch):
    src_epub = build_epub(str(tmp_path / "book.epub"))
    audio_file = tmp_path / "book.mp3"
    audio_file.write_bytes(b"ID3" + b"\x00" * 64)
    out_epub = tmp_path / "out.epub"
    report_path = tmp_path / "report.json"
    proof_dir = tmp_path / "proof-out"
    _fake_audio_pipeline(monkeypatch, duration=60.0)

    def fake_transcribe(tracks, **kwargs):
        return _words_from_epub(src_epub), {
            "device": "cpu",
            "compute_type": "int8",
            "model": kwargs["model_name"],
            "backend": "faster-whisper",
            "batch_size": 1,
            "cached_tracks": 0,
            "language": "en",
            "seconds": 0.05,
        }

    monkeypatch.setattr(asr, "transcribe_tracks", fake_transcribe)

    rc = cli.main(
        [
            "build",
            "--epub",
            src_epub,
            "--audio",
            str(audio_file),
            "--out",
            str(out_epub),
            "--report",
            str(report_path),
            "--skip-doc",
            "typo-missing.xhtml",
            "--no-cache",
            "--no-sidecars",
            "--quiet",
        ]
    )
    assert rc == 0
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert any("typo-missing.xhtml" in w for w in report["warnings"])

    rc = cli.main(
        [
            "proof",
            "--epub",
            src_epub,
            "--audio",
            str(audio_file),
            "--out-dir",
            str(proof_dir),
            "--skip-doc",
            "typo-proof.xhtml",
            "--no-cache",
            "--quiet",
        ]
    )
    assert rc == 0
    proof_report = json.loads((proof_dir / "proof-report.json").read_text(encoding="utf-8"))
    assert any("typo-proof.xhtml" in w for w in proof_report["report"]["warnings"])
    assert "skipped_docs" not in proof_report["report"]

    matched_proof_dir = tmp_path / "proof-skipped"
    rc = cli.main(
        [
            "proof",
            "--epub",
            src_epub,
            "--audio",
            str(audio_file),
            "--out-dir",
            str(matched_proof_dir),
            "--skip-doc",
            "chapter2.xhtml",
            "--no-cache",
            "--quiet",
        ]
    )
    assert rc == 0
    matched_report = json.loads(
        (matched_proof_dir / "proof-report.json").read_text(encoding="utf-8")
    )
    assert matched_report["report"]["skipped_docs"] == ["chapter2.xhtml"]


def test_positional_build_both_orders_and_default_out(tmp_path, monkeypatch):
    src_epub = build_epub(str(tmp_path / "mybook.epub"))
    audio_file = tmp_path / "mybook.mp3"
    audio_file.write_bytes(b"ID3" + b"\x00" * 64)
    out_dir = tmp_path / "cwd"
    out_dir.mkdir()
    monkeypatch.chdir(out_dir)
    _fake_audio_pipeline(monkeypatch, duration=60.0)

    def fake_transcribe(tracks, **kwargs):
        return _words_from_epub(src_epub), {
            "device": "cpu",
            "compute_type": "int8",
            "model": kwargs["model_name"],
            "backend": "faster-whisper",
            "batch_size": 1,
            "cached_tracks": 0,
            "language": "en",
            "seconds": 0.05,
        }

    monkeypatch.setattr(asr, "transcribe_tracks", fake_transcribe)

    expected_out = out_dir / "mybook-readalong.epub"
    for order in ([src_epub, str(audio_file)], [str(audio_file), src_epub]):
        if expected_out.exists():
            expected_out.unlink()
        rc = cli.main(["build", *order, "--no-cache", "--no-sidecars", "--quiet"])
        assert rc == 0
        assert expected_out.is_file()

    # Missing required input produces a crisp one-line InputError (exit 1, no traceback).
    assert cli.main(["build", src_epub]) == 1
    assert cli.main(["build", str(audio_file)]) == 1

    # patch default --out -> <epub-stem>-patched.epub in cwd.
    seen_patch: dict = {}

    def fake_patch_epub(epub_path, audio_input, align_path, out_path, **kwargs):
        seen_patch["out"] = out_path
        return {"out": out_path, "matched_sentences": 1, "total_sentences": 1, "overlays": 1}

    monkeypatch.setattr(patch, "patch_epub", fake_patch_epub)
    rc = cli.main([
        "patch", "--epub", src_epub, "--audio", str(audio_file),
        "--align", str(tmp_path / "align.json"), "--quiet",
    ])
    assert rc == 0
    assert seen_patch["out"] == str(out_dir / "mybook-patched.epub")


def test_build_open_defaults_proof_report_and_serves(tmp_path, monkeypatch):
    from readalign import webui

    src_epub = build_epub(str(tmp_path / "openbook.epub"))
    audio_file = tmp_path / "openbook.mp3"
    audio_file.write_bytes(b"ID3" + b"\x00" * 64)
    out_dir = tmp_path / "cwd"
    out_dir.mkdir()
    monkeypatch.chdir(out_dir)
    _fake_audio_pipeline(monkeypatch, duration=60.0)

    def fake_transcribe(tracks, **kwargs):
        return _words_from_epub(src_epub), {
            "device": "cpu",
            "compute_type": "int8",
            "model": kwargs["model_name"],
            "backend": "faster-whisper",
            "batch_size": 1,
            "cached_tracks": 0,
            "language": "en",
            "seconds": 0.05,
        }

    served: dict = {}

    def fake_serve(html_path, *, extra_roots=(), host="127.0.0.1", port=0, open_browser=True,
                   **kwargs):
        served["html_path"] = html_path
        served["extra_roots"] = extra_roots
        served["open_browser"] = open_browser
        return "http://127.0.0.1:0/proof.html"

    monkeypatch.setattr(asr, "transcribe_tracks", fake_transcribe)
    monkeypatch.setattr(webui, "serve_proof_report", fake_serve)

    rc = cli.main(["build", src_epub, str(audio_file), "--open", "--no-cache", "--no-sidecars",
                   "--quiet"])
    assert rc == 0
    expected_html = out_dir / "openbook-readalong-proof.html"
    assert expected_html.is_file()
    assert served["html_path"] == str(expected_html)
    assert served["open_browser"] is True


def test_positional_proof_default_out_dir_and_include_low_confidence(tmp_path, monkeypatch):
    src_epub = build_epub(str(tmp_path / "novel.epub"))
    audio_file = tmp_path / "novel.mp3"
    audio_file.write_bytes(b"ID3" + b"\x00" * 64)
    out_dir = tmp_path / "cwd"
    out_dir.mkdir()
    monkeypatch.chdir(out_dir)
    _fake_audio_pipeline(monkeypatch, duration=60.0)

    def fake_transcribe(tracks, **kwargs):
        return _words_from_epub(src_epub), {
            "device": "cpu",
            "compute_type": "int8",
            "model": kwargs["model_name"],
            "backend": "faster-whisper",
            "batch_size": 1,
            "cached_tracks": 0,
            "language": "en",
            "seconds": 0.05,
        }

    monkeypatch.setattr(asr, "transcribe_tracks", fake_transcribe)

    captured_flags: list[bool] = []
    real_write_bundle = proofing.write_proof_bundle

    def spy_write_bundle(*args, **kwargs):
        captured_flags.append(bool(kwargs.get("include_low_confidence", False)))
        return real_write_bundle(*args, **kwargs)

    monkeypatch.setattr(proofing, "write_proof_bundle", spy_write_bundle)

    # Default positional proof writes to <epub-stem>-proof with include_low_confidence=False.
    rc = cli.main(["proof", src_epub, str(audio_file), "--no-cache", "--quiet"])
    assert rc == 0
    default_proof_dir = out_dir / "novel-proof"
    assert (default_proof_dir / "proof.html").is_file()
    assert captured_flags == [False]

    # Passing --include-low-confidence threads True to write_proof_bundle.
    rc = cli.main([
        "proof", str(audio_file), src_epub, "--include-low-confidence", "--no-cache", "--quiet",
    ])
    assert rc == 0
    assert captured_flags == [False, True]

    # ProofOptions also carries include_low_confidence cleanly.
    opts = readalign.ProofOptions(
        epub=src_epub, audio=str(audio_file), out_dir=str(default_proof_dir),
        include_low_confidence=True,
    )
    assert opts.to_namespace().include_low_confidence is True


def test_doctor_command_and_json(capsys):
    rc = cli.main(["doctor"])
    assert rc in (0, 1)
    out = capsys.readouterr().out
    assert "Python" in out
    assert "ffmpeg" in out

    rc_json = cli.main(["doctor", "--json"])
    assert rc_json == rc
    data = json.loads(capsys.readouterr().out)
    assert "python" in data
    assert "ffmpeg" in data
    assert "accelerator" in data
    assert "ok" in data


def test_ui_and_view_help(capsys):
    with pytest.raises(SystemExit) as ui_exc:
        cli.main(["ui", "--help"])
    assert ui_exc.value.code == 0
    ui_help = capsys.readouterr().out
    assert "--port" in ui_help
    assert "--no-open" in ui_help
    assert "--work-dir" in ui_help

    with pytest.raises(SystemExit) as view_exc:
        cli.main(["view", "--help"])
    assert view_exc.value.code == 0
    view_help = capsys.readouterr().out
    assert "html_path" in view_help
    assert "--port" in view_help
    assert "--no-open" in view_help
