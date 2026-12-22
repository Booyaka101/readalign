"""Tests for the Python API, batch runner, watch folder, Docker config, and Calibre plugin."""

from __future__ import annotations

import csv
import importlib.util
import json
import os
import pathlib
import sys
import time

import pytest

import readalign
from readalign import api, batch, cli, watch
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
