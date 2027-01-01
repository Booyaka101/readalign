"""Tests for the Python API, batch runner, watch folder, Docker config, and Calibre plugin."""

from __future__ import annotations

import csv
import importlib.util
import json
import os
import pathlib
import shutil
import sys
import time

import pytest

import readalign
from readalign import api, audio, batch, cli, watch
from readalign.errors import InputError


def _touch(path: str, content: bytes = b"x", *, mtime: float | None = None) -> str:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as handle:
        handle.write(content)
    if mtime is not None:
        os.utime(path, (mtime, mtime))
    return path


def _load_plugin_module(name: str, rel_path: str):
    repo_root = os.path.dirname(os.path.dirname(__file__))
    full_path = os.path.join(repo_root, rel_path)
    spec = importlib.util.spec_from_file_location(name, full_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def test_readalign_imports_from_clone():
    expected_root = os.path.normcase(
        os.path.realpath(os.path.join(os.path.dirname(os.path.dirname(__file__)), "src"))
    )
    actual_path = os.path.normcase(os.path.realpath(readalign.__file__))
    assert actual_path.startswith(expected_root)


def test_build_book_delegates_to_run_build_and_loads_report(tmp_path, monkeypatch):
    out_epub = tmp_path / "book-readalong.epub"
    report_file = tmp_path / "custom-report.json"
    captured = {}

    def fake_run_build(args):
        captured["args"] = args
        print("step 1")
        print("step 2")
        report_file.write_text(json.dumps({"coverage": {"aligned": 12}}), encoding="utf-8")
        return 0

    monkeypatch.setattr(cli, "run_build", fake_run_build)
    logs: list[str] = []
    options = api.BuildOptions(
        epub=str(tmp_path / "book.epub"),
        audio=str(tmp_path / "book.m4b"),
        out=str(out_epub),
        report=str(report_file),
        model="small",
        language="en",
        granularity="word",
        verify=True,
        cache=False,
        upgrade_epub2=False,
    )
    result = api.build_book(options, log=logs.append)

    assert result.ok is True
    assert result.exit_code == 0
    assert result.output == os.path.abspath(str(out_epub))
    assert result.report_path == os.path.abspath(str(report_file))
    assert result.report == {"coverage": {"aligned": 12}}
    assert logs == ["step 1", "step 2"]
    assert captured["args"].model == "small"
    assert captured["args"].language == "en"
    assert captured["args"].granularity == "word"
    assert captured["args"].verify == "auto"
    assert captured["args"].cache is False
    assert captured["args"].upgrade_epub2 is False


def test_build_book_nonzero_exit_marks_not_ok(tmp_path, monkeypatch):
    out_epub = tmp_path / "out.epub"
    default_report = tmp_path / "readalign-report.json"

    def fake_run_build(args):
        default_report.write_text(json.dumps({"drift": {"max": 5.2}}), encoding="utf-8")
        return 3

    monkeypatch.setattr(cli, "run_build", fake_run_build)
    result = api.build_book(
        api.BuildOptions(
            epub=str(tmp_path / "in.epub"),
            audio=str(tmp_path / "in.mp3"),
            out=str(out_epub),
            verify=False,
        )
    )
    assert result.ok is False
    assert result.exit_code == 3
    assert result.report == {"drift": {"max": 5.2}}


def test_check_book_delegates_to_cli_check_epub(monkeypatch):
    called = {}

    def fake_check(path, *, probe_audio=True):
        called["path"] = path
        called["probe_audio"] = probe_audio
        return {"ok": True, "errors": []}

    monkeypatch.setattr(cli, "check_epub", fake_check)
    result = api.check_book("demo.epub", probe_audio=False)
    assert result == {"ok": True, "errors": []}
    assert called == {"path": "demo.epub", "probe_audio": False}


def test_discover_pairs_library_dir(tmp_path):
    lib = tmp_path / "library"
    out = tmp_path / "out"
    _touch(str(lib / "Book Alpha" / "alpha.epub"))
    _touch(str(lib / "Book Alpha" / "alpha.m4b"))
    _touch(str(lib / "Book Beta" / "beta.epub"))
    _touch(str(lib / "Book Beta" / "part01.mp3"))
    _touch(str(lib / "Book Beta" / "part02.mp3"))
    _touch(str(lib / "Ebook Only" / "lonely.epub"))

    jobs = batch.discover_pairs(library_dir=str(lib), out_dir=str(out))
    assert [job.book_id for job in jobs] == ["book-alpha", "book-beta"]
    assert jobs[0].audio.endswith("alpha.m4b")
    assert jobs[1].audio == os.path.abspath(str(lib / "Book Beta"))


def test_discover_pairs_library_flat_multi_book_and_single_book_multitrack(tmp_path):
    flat_lib = tmp_path / "flat_lib"
    out = tmp_path / "out"
    book1_epub = _touch(str(flat_lib / "book1.epub"))
    book1_mp3 = _touch(str(flat_lib / "book1.mp3"))
    book2_epub = _touch(str(flat_lib / "book2.epub"))
    book2_mp3 = _touch(str(flat_lib / "book2.mp3"))
    _touch(str(flat_lib / "orphan.epub"))
    sub_epub = _touch(str(flat_lib / "Sub Book" / "sub.epub"))
    sub_m4b = _touch(str(flat_lib / "Sub Book" / "sub.m4b"))

    jobs = batch.discover_pairs(library_dir=str(flat_lib), out_dir=str(out))
    assert [job.book_id for job in jobs] == ["book1", "book2", "sub-book"]
    assert (jobs[0].epub, jobs[0].audio) == (
        os.path.abspath(book1_epub),
        os.path.abspath(book1_mp3),
    )
    assert (jobs[1].epub, jobs[1].audio) == (
        os.path.abspath(book2_epub),
        os.path.abspath(book2_mp3),
    )
    assert (jobs[2].epub, jobs[2].audio) == (
        os.path.abspath(sub_epub),
        os.path.abspath(sub_m4b),
    )

    single_lib = tmp_path / "single_lib"
    _touch(str(single_lib / "solo.epub"))
    _touch(str(single_lib / "part01.mp3"))
    _touch(str(single_lib / "part02.mp3"))
    single_jobs = batch.discover_pairs(library_dir=str(single_lib), out_dir=str(out))
    assert [job.book_id for job in single_jobs] == ["solo"]
    assert single_jobs[0].audio == os.path.abspath(str(single_lib))


def test_batch_cmd_default_summary_uses_out_dir_and_handles_zero_jobs(tmp_path, monkeypatch):
    empty_lib = tmp_path / "empty_lib"
    empty_lib.mkdir()
    out_dir = tmp_path / "batch_out"
    rc = cli.main(["batch", "--library", str(empty_lib), "--out", str(out_dir), "--quiet"])
    assert rc == 0
    empty_summary = out_dir / "batch-summary.json"
    assert empty_summary.is_file()
    data = json.loads(empty_summary.read_text(encoding="utf-8"))
    assert data["total"] == 0
    assert data["jobs"] == []

    epub = _touch(str(tmp_path / "book.epub"))
    audio = _touch(str(tmp_path / "book.mp3"))
    custom_dir = tmp_path / "custom_dest"
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps([{"epub": epub, "audio": audio, "out": str(custom_dir / "book.epub")}]),
        encoding="utf-8",
    )

    def fake_build_book(options, *, log=None):
        return readalign.BuildResult(
            exit_code=0,
            output=options.out,
            report_path=options.report or str(custom_dir / "report.json"),
            report={},
            ok=True,
        )

    monkeypatch.setattr(readalign.api, "build_book", fake_build_book)
    manifest_out = tmp_path / "manifest_out"
    rc = cli.main(["batch", "--manifest", str(manifest), "--out", str(manifest_out), "--quiet"])
    assert rc == 0
    assert (manifest_out / "batch-summary.json").is_file()
    assert not (custom_dir / "batch-summary.json").exists()


def test_discover_pairs_separate_dirs_exact_and_fuzzy(tmp_path):
    ebooks = tmp_path / "ebooks"
    audios = tmp_path / "audios"
    out = tmp_path / "out"

    _touch(str(ebooks / "The_Great_Voyage.epub"))
    _touch(str(audios / "the-great-voyage.m4b"))

    # 4 of 5 tokens match -> 0.80 overlap (should pair).
    _touch(str(ebooks / "Red Horizon Over Silent Seas.epub"))
    _touch(str(audios / "Red Horizon Over Calm Seas.mp3"))

    # Only 1 of 2 tokens match -> 0.50 overlap (must NOT pair).
    _touch(str(ebooks / "Dune.epub"))
    _touch(str(audios / "Dune Messiah.m4b"))

    jobs = batch.discover_pairs(
        ebooks_dir=str(ebooks), audiobooks_dir=str(audios), out_dir=str(out)
    )
    assert len(jobs) == 2
    by_id = {job.book_id: job for job in jobs}
    assert "the_great_voyage" in by_id
    assert "red-horizon-over-silent-seas" in by_id


def test_discover_pairs_csv_and_json_manifests(tmp_path):
    out = tmp_path / "out"
    epub = _touch(str(tmp_path / "a.epub"))
    audio = _touch(str(tmp_path / "a.mp3"))

    csv_path = tmp_path / "books.csv"
    with open(csv_path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["epub", "audio", "out"])
        writer.writeheader()
        writer.writerow({"epub": "a.epub", "audio": "a.mp3", "out": "custom/a.epub"})

    csv_jobs = batch.discover_pairs(manifest_path=str(csv_path), out_dir=str(out))
    assert len(csv_jobs) == 1
    assert csv_jobs[0].epub == os.path.abspath(epub)
    assert csv_jobs[0].audio == os.path.abspath(audio)
    assert csv_jobs[0].out == os.path.abspath(str(tmp_path / "custom" / "a.epub"))

    json_path = tmp_path / "books.json"
    json_path.write_text(
        json.dumps([{"epub": "a.epub", "audio": "a.mp3", "out": "custom/b.epub"}]),
        encoding="utf-8",
    )
    json_jobs = batch.discover_pairs(manifest_path=str(json_path), out_dir=str(out))
    assert len(json_jobs) == 1
    assert json_jobs[0].out == os.path.abspath(str(tmp_path / "custom" / "b.epub"))


def test_discover_pairs_rejects_ambiguous_sources(tmp_path):
    with pytest.raises(InputError):
        batch.discover_pairs(out_dir=str(tmp_path / "out"))
    with pytest.raises(InputError):
        batch.discover_pairs(ebooks_dir=str(tmp_path), out_dir=str(tmp_path / "out"))
    with pytest.raises(InputError):
        batch.discover_pairs(
            library_dir=str(tmp_path),
            manifest_path=str(tmp_path / "m.json"),
            out_dir=str(tmp_path / "out"),
        )


def test_run_batch_resume_error_isolation_and_summary(tmp_path):
    out = tmp_path / "out"
    existing_out = _touch(str(out / "done-readalong.epub"), b"already")
    jobs = [
        batch.BatchJob("done", "d.epub", "d.m4b", existing_out, str(out / "done-report.json")),
        batch.BatchJob("boom", "b.epub", "b.m4b", str(out / "boom.epub"), str(out / "boom.json")),
        batch.BatchJob("good", "g.epub", "g.m4b", str(out / "good.epub"), str(out / "good.json")),
    ]
    seen: list[str] = []
    messages: list[str] = []

    def fake_build(job: batch.BatchJob):
        seen.append(job.book_id)
        if job.book_id == "boom":
            raise RuntimeError("corrupt audio")
        _touch(job.out, b"built")
        return 0

    summary = batch.run_batch(jobs, resume=True, build_fn=fake_build, log=messages.append)
    assert seen == ["boom", "good"]
    assert summary["succeeded"] == 1
    assert summary["skipped"] == 1
    assert summary["failed"] == 1
    assert summary["summary_path"] is not None
    assert os.path.isfile(summary["summary_path"])
    saved = json.loads(pathlib.Path(summary["summary_path"]).read_text(encoding="utf-8"))
    assert saved["failed"] == 1
    assert "boom" in messages[-1]
    assert "corrupt audio" in messages[-1]


def test_run_batch_fail_fast(tmp_path):
    out = tmp_path / "out"
    jobs = [
        batch.BatchJob("first", "1.epub", "1.mp3", str(out / "1.epub"), str(out / "1.json")),
        batch.BatchJob("second", "2.epub", "2.mp3", str(out / "2.epub"), str(out / "2.json")),
    ]
    seen: list[str] = []

    def fail_build(job):
        seen.append(job.book_id)
        return 2

    summary = batch.run_batch(jobs, fail_fast=True, build_fn=fail_build, log=None)
    assert seen == ["first"]
    assert summary["processed"] == 1
    assert summary["failed"] == 1


def test_run_watch_settle_process_and_skip_fingerprint(tmp_path):
    in_dir = tmp_path / "in"
    out_dir = tmp_path / "out"
    old_time = time.time() - 10.0
    now_time = time.time()

    # Settled flat pair.
    _touch(str(in_dir / "flatbook.epub"), b"epub1", mtime=old_time)
    _touch(str(in_dir / "flatbook.m4b"), b"audio1", mtime=old_time)

    # Settled folder pair.
    _touch(str(in_dir / "Folder Book" / "book.epub"), b"epub2", mtime=old_time)
    _touch(str(in_dir / "Folder Book" / "part1.mp3"), b"mp3-1", mtime=old_time)

    # Unsettled pair (fresh mtime).
    _touch(str(in_dir / "fresh.epub"), b"epub3", mtime=now_time)
    _touch(str(in_dir / "fresh.mp3"), b"audio3", mtime=now_time)

    built: list[str] = []

    def fake_build(job: batch.BatchJob):
        built.append(job.book_id)
        _touch(job.out, b"out")
        return 0

    first = watch.run_watch(
        str(in_dir), str(out_dir), settle_seconds=3.0, once=True, build_fn=fake_build, log=None
    )
    assert sorted(first["processed"]) == ["flatbook", "folder-book"]
    assert first["pending"] == ["fresh"]
    assert first["ok"] is True
    assert os.path.isfile(first["state_path"])

    # Second pass skips already-processed fingerprints.
    second = watch.run_watch(
        str(in_dir), str(out_dir), settle_seconds=0.0, once=True, build_fn=fake_build, log=None
    )
    assert sorted(second["skipped"]) == ["flatbook", "folder-book"]
    assert second["processed"] == ["fresh"]
    assert sorted(built) == ["flatbook", "folder-book", "fresh"]

    # Touching with new size changes fingerprint and triggers rebuild.
    _touch(str(in_dir / "flatbook.m4b"), b"audio1-updated", mtime=old_time)
    third = watch.run_watch(
        str(in_dir), str(out_dir), settle_seconds=0.0, once=True, build_fn=fake_build, log=None
    )
    assert third["processed"] == ["flatbook"]


def test_dockerfile_and_compose_present():
    repo_root = os.path.dirname(os.path.dirname(__file__))
    dockerfile = pathlib.Path(repo_root, "Dockerfile").read_text(encoding="utf-8")
    compose = pathlib.Path(repo_root, "docker-compose.yml").read_text(encoding="utf-8")

    assert "FROM python:3.11-slim" in dockerfile
    assert "--no-install-recommends ffmpeg" in dockerfile
    assert 'ENTRYPOINT ["readalign"]' in dockerfile
    assert 'CMD ["watch", "--in", "/in", "--out", "/out"]' in dockerfile

    assert "/in" in compose
    assert "/out" in compose
    assert "/cache" in compose
    assert "nvidia" in compose


def test_calibre_plugin_helpers_and_metadata(tmp_path):
    plugin_init = _load_plugin_module(
        "calibre_readalign_init_test", os.path.join("contrib", "calibre-plugin", "__init__.py")
    )
    plugin_action = _load_plugin_module(
        "calibre_readalign_action_test", os.path.join("contrib", "calibre-plugin", "action.py")
    )

    assert plugin_init.ReadAlignPlugin.author == "Christo Bosch"
    assert plugin_init.ReadAlignPlugin.name == "ReadAlign"

    epub = _touch(str(tmp_path / "story.epub"))
    audio = _touch(str(tmp_path / "story.m4b"))
    plugin_action.validate_inputs(epub, audio)
    out = plugin_action.default_output_path(epub)
    assert out == os.path.abspath(str(tmp_path / "story-readalong.epub"))

    cmd = plugin_action.build_cli_command(
        epub, audio, out, model="base", language="fr", extra_args=["--quiet"]
    )
    assert cmd == [
        "readalign",
        "build",
        "--epub",
        epub,
        "--audio",
        audio,
        "--out",
        out,
        "--model",
        "base",
        "--language",
        "fr",
        "--quiet",
    ]

    with pytest.raises(ValueError):
        plugin_action.validate_inputs(str(tmp_path / "missing.epub"), audio)

    code, output = plugin_action.run_readalign_subprocess(
        [sys.executable, "-c", "print('hello from worker')"]
    )
    assert code == 0
    assert "hello from worker" in output


def test_manifest_malformed_and_empty_dict(tmp_path):
    out = tmp_path / "out"

    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{not valid json", encoding="utf-8")
    with pytest.raises(InputError, match="failed to read JSON manifest"):
        batch.discover_pairs(manifest_path=str(bad_json), out_dir=str(out))

    bad_utf8_json = tmp_path / "bad_utf8.json"
    bad_utf8_json.write_bytes(b"\xff\xfe{}")
    with pytest.raises(InputError, match="failed to read JSON manifest"):
        batch.discover_pairs(manifest_path=str(bad_utf8_json), out_dir=str(out))

    bad_csv = tmp_path / "bad.csv"
    bad_csv.write_bytes(b"epub,audio\n\xff\xfe.epub,a.mp3\n")
    with pytest.raises(InputError, match="failed to read CSV manifest"):
        batch.discover_pairs(manifest_path=str(bad_csv), out_dir=str(out))

    for key in ("jobs", "books"):
        empty_manifest = tmp_path / f"empty_{key}.json"
        empty_manifest.write_text(json.dumps({key: []}), encoding="utf-8")
        assert batch.discover_pairs(manifest_path=str(empty_manifest), out_dir=str(out)) == []

    bad_jobs_type = tmp_path / "bad_type.json"
    bad_jobs_type.write_text(json.dumps({"jobs": "nope"}), encoding="utf-8")
    with pytest.raises(InputError, match="jobs"):
        batch.discover_pairs(manifest_path=str(bad_jobs_type), out_dir=str(out))


def test_watch_corrupt_state_resets_with_warning(tmp_path):
    in_dir = tmp_path / "in"
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    _touch(str(in_dir / "book.epub"))
    _touch(str(in_dir / "book.mp3"))

    state_file = out_dir / watch.DEFAULT_STATE_NAME
    for raw in (b"{broken", b"\xff\xfe", b"[]", b'{"version": 1, "processed": "bad"}'):
        state_file.write_bytes(raw)
        logs: list[str] = []
        result = watch.run_watch(
            str(in_dir),
            str(out_dir),
            settle_seconds=0.0,
            once=True,
            build_fn=lambda job: (_touch(job.out, b"ok"), 0)[1],
            log=logs.append,
        )
        assert result["ok"] is True
        assert result["processed"] == ["book"]
        assert any("warning" in line.lower() for line in logs)


def test_audio_extensions_reuse_audio_module_and_support_wav(tmp_path):
    assert frozenset(audio.AUDIO_EXTENSIONS) == batch.SUPPORTED_AUDIO_EXTENSIONS

    lib = tmp_path / "lib"
    out = tmp_path / "out"
    _touch(str(lib / "WavBook" / "wavbook.epub"))
    _touch(str(lib / "WavBook" / "wavbook.wav"))
    _touch(str(lib / "OggBook" / "oggbook.epub"))
    _touch(str(lib / "OggBook" / "oggbook.ogg"))

    jobs = batch.discover_pairs(library_dir=str(lib), out_dir=str(out))
    assert [job.book_id for job in jobs] == ["oggbook", "wavbook"]
    assert jobs[0].audio.endswith("oggbook.ogg")
    assert jobs[1].audio.endswith("wavbook.wav")

    watch_out = tmp_path / "watch_out"
    res = watch.run_watch(
        str(lib),
        str(watch_out),
        settle_seconds=0.0,
        once=True,
        build_fn=lambda job: (_touch(job.out, b"ok"), 0)[1],
        log=None,
    )
    assert sorted(res["processed"]) == ["oggbook", "wavbook"]


def test_watch_discovers_nested_author_book_and_skips_hidden(tmp_path):
    in_dir = tmp_path / "in"
    out_dir = tmp_path / "out"

    _touch(str(in_dir / "Author Name" / "Nested Book" / "book.epub"))
    _touch(str(in_dir / "Author Name" / "Nested Book" / "book.mp3"))
    _touch(str(in_dir / "Author Name" / "Audio Sub" / "story.epub"))
    _touch(str(in_dir / "Author Name" / "Audio Sub" / "audio" / "part1.wav"))
    # Parent EPUB should not steal child book's audio.
    _touch(str(in_dir / "Collection" / "index.epub"))
    _touch(str(in_dir / "Collection" / "Child Book" / "child.epub"))
    _touch(str(in_dir / "Collection" / "Child Book" / "child.mp3"))
    # Hidden directory must be ignored completely.
    _touch(str(in_dir / ".hidden" / "Secret" / "secret.epub"))
    _touch(str(in_dir / ".hidden" / "Secret" / "secret.mp3"))

    built: list[tuple[str, str]] = []

    def fake_build(job: batch.BatchJob):
        built.append((job.book_id, job.audio))
        _touch(job.out, b"ok")
        return 0

    result = watch.run_watch(
        str(in_dir), str(out_dir), settle_seconds=0.0, once=True, build_fn=fake_build, log=None
    )
    assert sorted(result["processed"]) == ["audio-sub", "child-book", "nested-book"]
    assert "collection" not in result["processed"]
    assert "secret" not in result["processed"]
    assert result["ok"] is True


def test_public_api_patch_proof_and_batch_build(tmp_path, monkeypatch):
    from readalign import patch as patch_mod

    css_file = tmp_path / "custom.css"
    css_file.write_text(".-epub-media-overlay-active { background: #ff0; }", encoding="utf-8")
    captured_patch = {}

    def fake_patch_epub(epub, audio_in, align_in, out_in, **kwargs):
        captured_patch["args"] = (epub, audio_in, align_in, out_in)
        captured_patch["kwargs"] = kwargs
        return {"out": out_in, "matched_sentences": 3, "total_sentences": 3, "overlays": 1}

    monkeypatch.setattr(patch_mod, "patch_epub", fake_patch_epub)
    patch_result = api.patch_book(
        api.PatchOptions(
            epub="in.epub",
            audio="in.mp3",
            align="align.json",
            out="out.epub",
            highlight_css=str(css_file),
            granularity="word",
            quiet=True,
        )
    )
    assert patch_result["matched_sentences"] == 3
    assert captured_patch["args"] == ("in.epub", "in.mp3", "align.json", "out.epub")
    assert captured_patch["kwargs"]["highlight_css"] == css_file.read_text(encoding="utf-8")
    assert captured_patch["kwargs"]["granularity"] == "word"

    proof_dir = tmp_path / "proof_out"
    captured_proof = {}

    def fake_run_proof(args):
        captured_proof["args"] = args
        print("proofing complete")
        proof_dir.mkdir(parents=True, exist_ok=True)
        (proof_dir / "proof-report.json").write_text(
            json.dumps({"analysis": {"summary": {"total_issues": 2}}}),
            encoding="utf-8",
        )
        return 0

    monkeypatch.setattr(cli, "run_proof", fake_run_proof)
    proof_logs: list[str] = []
    proof_result = api.proof_book(
        api.ProofOptions(
            epub="in.epub",
            audio="in.mp3",
            out_dir=str(proof_dir),
            daw="audition",
            long_pause_seconds=3.0,
            min_confidence=0.8,
        ),
        log=proof_logs.append,
    )
    assert proof_result["ok"] is True
    assert proof_result["exit_code"] == 0
    assert proof_result["report"]["analysis"]["summary"]["total_issues"] == 2
    assert proof_logs == ["proofing complete"]
    assert captured_proof["args"].daw == "audition"
    assert captured_proof["args"].long_pause_seconds == 3.0
    assert captured_proof["args"].min_confidence == 0.8

    lib = tmp_path / "batch_lib"
    out_dir = tmp_path / "batch_out"
    _touch(str(lib / "Alpha" / "alpha.epub"))
    _touch(str(lib / "Alpha" / "alpha.wav"))

    seen_models: list[str] = []

    def fake_build_book(options, *, log=None):
        seen_models.append(options.model)
        _touch(options.out, b"epub")
        return api.BuildResult(
            exit_code=0, output=options.out, report_path=options.report or "", report={}, ok=True
        )

    monkeypatch.setattr(api, "build_book", fake_build_book)
    summary = api.batch_build(library_dir=str(lib), out_dir=str(out_dir), model="small", log=None)
    assert summary["succeeded"] == 1
    assert seen_models == ["small"]
    assert os.path.isfile(str(out_dir / "batch-summary.json"))

    with pytest.raises(InputError, match="build_kwargs"):
        api.batch_build(
            library_dir=str(lib),
            out_dir=str(out_dir),
            build_fn=lambda job: 0,
            model="small",
        )


def test_dockerfile_cuda_build_arg_documented():
    repo_root = os.path.dirname(os.path.dirname(__file__))
    dockerfile = pathlib.Path(repo_root, "Dockerfile").read_text(encoding="utf-8")
    compose = pathlib.Path(repo_root, "docker-compose.yml").read_text(encoding="utf-8")

    assert "ARG INSTALL_CUDA=0" in dockerfile
    assert "nvidia-cublas-cu12" in dockerfile
    assert "nvidia-cudnn-cu12" in dockerfile
    assert "INSTALL_CUDA" in compose
    assert compose.index("INSTALL_CUDA") < compose.index("deploy:")


def test_calibre_plugin_staging_extensions_and_exit_codes(tmp_path):
    plugin_action = _load_plugin_module(
        "calibre_readalign_action_reg_test", os.path.join("contrib", "calibre-plugin", "action.py")
    )

    for ext in audio.AUDIO_EXTENSIONS:
        assert f"*{ext}" in plugin_action.SUPPORTED_AUDIO_FILTER

    epub = _touch(str(tmp_path / "lib" / "book.epub"))
    audio_file = _touch(str(tmp_path / "book.wav"))
    plugin_action.validate_inputs(epub, audio_file)

    staging = plugin_action.create_staging_dir()
    try:
        assert os.path.isdir(staging)
        assert not plugin_action.is_inside_directory(staging, str(tmp_path / "lib"))
        assert plugin_action.is_inside_directory(epub, str(tmp_path / "lib"))
        staged_out = plugin_action.default_output_path(epub, out_dir=staging)
        assert plugin_action.is_inside_directory(staged_out, staging)
        cmd = plugin_action.build_cli_command(epub, audio_file, staged_out, sidecars=False)
        assert "--no-sidecars" in cmd

        # Exit code 0 with output file is ok.
        _touch(staged_out, b"epub")
        assert plugin_action.classify_build_exit(0, staged_out)[0] == "ok"
        # Exit codes 3 and 5 with output file are warnings, not discarded failures.
        assert plugin_action.classify_build_exit(3, staged_out)[0] == "warning"
        assert plugin_action.classify_build_exit(5, staged_out)[0] == "warning"
        # Exit code 1 with output file is still an error.
        assert plugin_action.classify_build_exit(1, staged_out)[0] == "error"
        # Exit code 3 without an output file is an error.
        missing = os.path.join(staging, "missing.epub")
        assert plugin_action.classify_build_exit(3, missing)[0] == "error"
    finally:
        shutil.rmtree(staging, ignore_errors=True)


def test_watch_root_single_epub_multi_audio_isolated_from_subfolders(tmp_path):
    in_dir = tmp_path / "in"
    out_dir = tmp_path / "out"

    # Root has 1 EPUB + 2 non-matching direct audio files.
    _touch(str(in_dir / "Root Book.epub"), b"root-epub")
    _touch(str(in_dir / "track01.mp3"), b"root-t1")
    _touch(str(in_dir / "track02.mp3"), b"root-t2")
    # Unrelated subfolder book MUST remain isolated from Root Book's fingerprint and audio target.
    sub_audio = _touch(str(in_dir / "Other Book" / "other.m4b"), b"other-audio-v1")
    _touch(str(in_dir / "Other Book" / "other.epub"), b"other-epub")

    built: list[tuple[str, str]] = []

    def fake_build(job: batch.BatchJob):
        built.append((job.book_id, job.audio))
        _touch(job.out, b"ok")
        return 0

    first = watch.run_watch(
        str(in_dir), str(out_dir), settle_seconds=0.0, once=True, build_fn=fake_build, log=None
    )
    assert sorted(first["processed"]) == ["other-book", "root-book"]
    by_id = dict(built)
    assert os.path.abspath(by_id["root-book"]) == os.path.abspath(str(in_dir))
    assert os.path.abspath(by_id["other-book"]) == os.path.abspath(sub_audio)

    # Touching the unrelated subfolder audio must NOT change Root Book's fingerprint.
    _touch(sub_audio, b"other-audio-v2-changed")
    second = watch.run_watch(
        str(in_dir), str(out_dir), settle_seconds=0.0, once=True, build_fn=fake_build, log=None
    )
    assert second["processed"] == ["other-book"]
    assert second["skipped"] == ["root-book"]

    # Adding a direct root audio file DOES change Root Book's fingerprint.
    _touch(str(in_dir / "track03.mp3"), b"root-t3")
    third = watch.run_watch(
        str(in_dir), str(out_dir), settle_seconds=0.0, once=True, build_fn=fake_build, log=None
    )
    assert third["processed"] == ["root-book"]
    assert third["skipped"] == ["other-book"]


def test_watch_root_single_epub_single_non_matching_audio(tmp_path):
    in_dir = tmp_path / "in"
    out_dir = tmp_path / "out"
    _touch(str(in_dir / "Story.epub"), b"epub")
    audio_path = _touch(str(in_dir / "narration-master.m4b"), b"audio")

    built: list[tuple[str, str]] = []
    res = watch.run_watch(
        str(in_dir),
        str(out_dir),
        settle_seconds=0.0,
        once=True,
        build_fn=lambda job: (built.append((job.book_id, job.audio)), _touch(job.out, b"ok"), 0)[2],
        log=None,
    )
    assert res["processed"] == ["story"]
    assert os.path.abspath(built[0][1]) == os.path.abspath(audio_path)


def test_watch_bounded_retries_and_retry_failed_flag(tmp_path):
    in_dir = tmp_path / "in"
    out_dir = tmp_path / "out"
    _touch(str(in_dir / "flaky.epub"), b"epub")
    _touch(str(in_dir / "flaky.mp3"), b"audio")

    # Transient failure: fails twice, succeeds on the 3rd attempt (default max_retries=2).
    attempts = 0

    def transient_build(job: batch.BatchJob):
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            return 1
        _touch(job.out, b"ok")
        return 0

    r1 = watch.run_watch(
        str(in_dir), str(out_dir), settle_seconds=0.0, once=True, build_fn=transient_build, log=None
    )
    assert r1["ok"] is False and r1["failed"][0]["failure_count"] == 1
    r2 = watch.run_watch(
        str(in_dir), str(out_dir), settle_seconds=0.0, once=True, build_fn=transient_build, log=None
    )
    assert r2["ok"] is False and r2["failed"][0]["failure_count"] == 2
    r3 = watch.run_watch(
        str(in_dir), str(out_dir), settle_seconds=0.0, once=True, build_fn=transient_build, log=None
    )
    assert r3["ok"] is True and r3["processed"] == ["flaky"]
    assert attempts == 3

    # Permanent failure stops after 1 + max_retries attempts, then resumes on retry_failed=True.
    perm_in = tmp_path / "perm_in"
    perm_out = tmp_path / "perm_out"
    _touch(str(perm_in / "bad.epub"), b"epub")
    _touch(str(perm_in / "bad.mp3"), b"audio")
    perm_attempts = 0

    def always_fail(job: batch.BatchJob):
        nonlocal perm_attempts
        perm_attempts += 1
        return 1

    for expected in (1, 2):
        res = watch.run_watch(
            str(perm_in),
            str(perm_out),
            settle_seconds=0.0,
            once=True,
            max_retries=1,
            build_fn=always_fail,
            log=None,
        )
        assert res["ok"] is False
        assert res["failed"][0]["failure_count"] == expected
    assert perm_attempts == 2

    # Exhausted fingerprint is now skipped.
    skipped_res = watch.run_watch(
        str(perm_in),
        str(perm_out),
        settle_seconds=0.0,
        once=True,
        max_retries=1,
        build_fn=always_fail,
        log=None,
    )
    assert skipped_res["skipped"] == ["bad"]
    assert skipped_res["failed"] == []
    assert perm_attempts == 2

    # retry_failed=True forces a retry even after exhaustion.
    forced_res = watch.run_watch(
        str(perm_in),
        str(perm_out),
        settle_seconds=0.0,
        once=True,
        max_retries=1,
        retry_failed=True,
        build_fn=always_fail,
        log=None,
    )
    assert forced_res["failed"][0]["failure_count"] == 3
    assert perm_attempts == 3


def test_watch_cli_forwards_max_retries_and_retry_failed(tmp_path, monkeypatch):
    seen: dict = {}

    def fake_run_watch(in_dir, out_dir, **kwargs):
        seen.update(kwargs)
        return {"ok": True}

    monkeypatch.setattr(watch, "run_watch", fake_run_watch)
    args = cli.build_parser().parse_args(
        [
            "watch",
            "--in",
            str(tmp_path),
            "--out",
            str(tmp_path / "out"),
            "--once",
            "--max-retries",
            "4",
            "--retry-failed",
        ]
    )
    assert cli.run_watch_cmd(args) == 0
    assert seen["max_retries"] == 4
    assert seen["retry_failed"] is True
