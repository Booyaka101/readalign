"""Public Python API for building and checking readalign EPUB 3 Read-Along editions."""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import sys
from collections.abc import Callable
from dataclasses import dataclass

from . import cli
from .doctor import diagnose_environment, format_doctor_report
from .errors import InputError

LogCallback = Callable[..., object]


class _LogWriter:
    """Line-buffered writable adapter that forwards print output to a callback."""

    def __init__(self, log: LogCallback, real_stdout) -> None:
        self._log = log
        self._real_stdout = real_stdout
        self._buffer = ""

    def _emit(self, line: str) -> None:
        with contextlib.redirect_stdout(self._real_stdout):
            self._log(line)

    def write(self, data: str) -> int:
        self._buffer += data
        while "\n" in self._buffer:
            line, self._buffer = self._buffer.split("\n", 1)
            self._emit(line)
        return len(data)

    def flush(self) -> None:
        if self._buffer:
            self._emit(self._buffer)
            self._buffer = ""


@dataclass(slots=True)
class BuildOptions:
    """Configuration for building one Read-Along EPUB via :func:`build_book`."""

    epub: str
    audio: str
    out: str
    report: str | None = None
    model: str = cli.DEFAULT_MODEL
    language: str | None = None
    asr_backend: str = "auto"
    batch_size: int = 1
    drift_threshold: float = cli.DEFAULT_DRIFT
    min_token_match: float = 0.0
    sidecars: bool = True
    dry_run: bool = False
    narrator: str | None = None
    refine: bool = False
    aligner: str | None = None
    granularity: str = "sentence"
    external_audio_base: str | None = None
    highlight_color: str | None = None
    highlight_css: str | None = None
    accessibility_metadata: bool = False
    preset: str | None = None
    skip_doc: tuple[str, ...] | list[str] = ()
    chapters: str | None = None
    proof_report: str | bool | None = None
    device: str = "auto"
    beam_size: int = 5
    vad: bool = True
    audio_bitrate: str = "96k"
    audio_format: str = "auto"
    split_chapters: str = "auto"
    max_track_minutes: float = 45.0
    verify: str | bool | None = None
    work_dir: str | None = None
    cache_dir: str | None = None
    cache: bool = True
    upgrade_epub2: bool = True
    quiet: bool = False

    def to_namespace(self) -> argparse.Namespace:
        """Convert these options into the Namespace consumed by ``cli.run_build``."""
        verify_arg = "auto" if self.verify is True else (self.verify or None)
        proof_arg = "auto" if self.proof_report is True else (self.proof_report or None)

        return argparse.Namespace(
            command="build",
            epub=self.epub,
            audio=self.audio,
            out=self.out,
            report=self.report,
            model=self.model,
            language=self.language,
            asr_backend=self.asr_backend,
            batch_size=self.batch_size,
            drift_threshold=self.drift_threshold,
            min_token_match=self.min_token_match,
            sidecars=self.sidecars,
            dry_run=self.dry_run,
            narrator=self.narrator,
            refine=self.refine,
            aligner=self.aligner,
            granularity=self.granularity,
            external_audio_base=self.external_audio_base,
            highlight_color=self.highlight_color,
            highlight_css=self.highlight_css,
            accessibility_metadata=self.accessibility_metadata,
            preset=self.preset,
            skip_doc=list(self.skip_doc),
            chapters=self.chapters,
            proof_report=proof_arg,
            device=self.device,
            beam_size=self.beam_size,
            vad=self.vad,
            audio_bitrate=self.audio_bitrate,
            audio_format=self.audio_format,
            split_chapters=self.split_chapters,
            max_track_minutes=self.max_track_minutes,
            verify=verify_arg,
            work_dir=self.work_dir,
            cache_dir=self.cache_dir,
            cache=self.cache,
            upgrade_epub2=self.upgrade_epub2,
            quiet=self.quiet,
        )


@dataclass(slots=True)
class BuildResult:
    """Outcome returned by :func:`build_book`."""

    exit_code: int
    output: str
    report_path: str
    report: dict | None
    ok: bool


def _resolve_report_path(out_path: str, report_option: str | None) -> str:
    if report_option:
        return os.path.abspath(report_option)
    return os.path.join(os.path.dirname(out_path), "readalign-report.json")


def _load_json_if_present(path: str) -> dict | None:
    if not os.path.isfile(path):
        return None
    with open(path, encoding="utf-8") as handle:
        data = json.load(handle)
    return data if isinstance(data, dict) else None


@dataclass(slots=True)
class PatchOptions:
    """Configuration for rebuilding EPUB overlays from align.json via :func:`patch_book`."""

    epub: str
    audio: str
    align: str
    out: str
    audio_format: str = "auto"
    audio_bitrate: str = "96k"
    split_chapters: str = "auto"
    max_track_minutes: float = 45.0
    granularity: str = "sentence"
    narrator: str | None = None
    external_audio_base: str | None = None
    highlight_color: str | None = None
    highlight_css: str | None = None
    accessibility_metadata: bool = False
    preset: str | None = None
    skip_doc: tuple[str, ...] | list[str] = ()
    language: str | None = None
    prefer_clip_times: bool = False
    upgrade_epub2: bool = True
    work_dir: str | None = None
    quiet: bool = False


@dataclass(slots=True)
class ProofOptions:
    """Configuration for narration proofing via :func:`proof_book`."""

    epub: str
    audio: str
    out_dir: str
    model: str = cli.DEFAULT_MODEL
    language: str | None = None
    asr_backend: str = "auto"
    batch_size: int = 1
    device: str = "auto"
    beam_size: int = 5
    vad: bool = True
    skip_doc: tuple[str, ...] | list[str] = ()
    chapters: str | None = None
    cache_dir: str | None = None
    cache: bool = True
    upgrade_epub2: bool = True
    long_pause_seconds: float = 2.5
    min_confidence: float = 0.75
    daw: str = "reaper"
    include_low_confidence: bool = False
    quiet: bool = False

    def to_namespace(self) -> argparse.Namespace:
        """Convert these options into the Namespace consumed by ``cli.run_proof``."""
        return argparse.Namespace(
            command="proof",
            epub=self.epub,
            audio=self.audio,
            out_dir=self.out_dir,
            model=self.model,
            language=self.language,
            asr_backend=self.asr_backend,
            batch_size=self.batch_size,
            device=self.device,
            beam_size=self.beam_size,
            vad=self.vad,
            skip_doc=list(self.skip_doc),
            chapters=self.chapters,
            cache_dir=self.cache_dir,
            cache=self.cache,
            upgrade_epub2=self.upgrade_epub2,
            long_pause_seconds=self.long_pause_seconds,
            min_confidence=self.min_confidence,
            daw=self.daw,
            include_low_confidence=self.include_low_confidence,
            quiet=self.quiet,
        )


def _run_with_log(
    fn: Callable[[], int],
    log: LogCallback | None,
    quiet: bool,
) -> int:
    if log is not None and log is not print and not quiet:
        writer = _LogWriter(log, sys.stdout)
        with contextlib.redirect_stdout(writer):
            exit_code = int(fn())
        writer.flush()
        return exit_code
    return int(fn())


def build_book(options: BuildOptions, *, log: LogCallback | None = None) -> BuildResult:
    """Build a Read-Along EPUB in-process using ``cli.run_build`` and load its report JSON."""
    out_path = os.path.abspath(options.out)
    report_path = _resolve_report_path(out_path, options.report)
    args = options.to_namespace()
    exit_code = _run_with_log(lambda: cli.run_build(args), log, options.quiet)
    report = None if options.dry_run else _load_json_if_present(report_path)
    return BuildResult(
        exit_code=exit_code,
        output=out_path,
        report_path=report_path,
        report=report,
        ok=(exit_code == 0),
    )


def patch_book(options: PatchOptions, *, log: LogCallback | None = None) -> dict:
    """Rebuild EPUB media overlays from an edited ``align.json`` without invoking ASR."""
    from .patch import patch_epub

    active_log: LogCallback = (lambda *_: None) if options.quiet else (log or print)
    highlight_css = cli._read_highlight_css(options.highlight_css)
    return patch_epub(
        options.epub,
        options.audio,
        options.align,
        options.out,
        audio_format=options.audio_format,
        audio_bitrate=options.audio_bitrate,
        split_chapters=options.split_chapters,
        max_track_minutes=options.max_track_minutes,
        granularity=options.granularity,
        narrator=options.narrator,
        external_audio_base=options.external_audio_base,
        highlight_color=options.highlight_color,
        highlight_css=highlight_css,
        accessibility_metadata=options.accessibility_metadata,
        preset=options.preset,
        skip_docs=tuple(options.skip_doc),
        language=options.language,
        prefer_clip_times=options.prefer_clip_times,
        upgrade_epub2=options.upgrade_epub2,
        work_dir=options.work_dir,
        log=active_log,
    )


def proof_book(options: ProofOptions, *, log: LogCallback | None = None) -> dict:
    """Analyze narration discrepancies and export proofing artifacts via ``cli.run_proof``."""
    out_dir = os.path.abspath(options.out_dir)
    report_path = os.path.join(out_dir, "proof-report.json")
    args = options.to_namespace()
    exit_code = _run_with_log(lambda: cli.run_proof(args), log, options.quiet)
    report = _load_json_if_present(report_path)
    return {
        "exit_code": exit_code,
        "out_dir": out_dir,
        "report_path": report_path,
        "report": report,
        "ok": (exit_code == 0),
    }


def batch_build(
    *,
    out_dir: str,
    library_dir: str | None = None,
    ebooks_dir: str | None = None,
    audiobooks_dir: str | None = None,
    manifest_path: str | None = None,
    resume: bool = True,
    fail_fast: bool = False,
    summary_path: str | None = None,
    build_fn: Callable[[object], object] | None = None,
    log: LogCallback | None = None,
    **build_kwargs,
) -> dict:
    """Discover ebook/audiobook pairs and build them in batch mode."""
    from .batch import discover_pairs, run_batch

    if build_fn is not None and build_kwargs:
        raise InputError("build_kwargs cannot be combined with a custom build_fn")

    jobs = discover_pairs(
        ebooks_dir=ebooks_dir,
        audiobooks_dir=audiobooks_dir,
        library_dir=library_dir,
        manifest_path=manifest_path,
        out_dir=out_dir,
    )
    resolved_summary = (
        summary_path
        if summary_path is not None
        else os.path.join(os.path.abspath(out_dir), "batch-summary.json")
    )
    if build_fn is None and build_kwargs:
        def _run_job(job) -> BuildResult:
            options = BuildOptions(
                epub=job.epub,
                audio=job.audio,
                out=job.out,
                report=job.report,
                **build_kwargs,
            )
            return build_book(options, log=log)

        active_build_fn: Callable[[object], object] | None = _run_job
    else:
        active_build_fn = build_fn

    return run_batch(
        jobs,
        resume=resume,
        fail_fast=fail_fast,
        build_fn=active_build_fn,
        summary_path=resolved_summary,
        log=log,
    )


def check_book(
    epub_path: str,
    *,
    probe_audio: bool = True,
    accessibility: bool = False,
    preset: str | None = None,
) -> dict:
    """Validate media overlays (and optional a11y/preset checks) in an EPUB."""
    return cli.check_epub_with_options(
        epub_path,
        probe_audio=probe_audio,
        accessibility=accessibility,
        preset=preset,
    )


__all__ = [
    "BuildOptions",
    "BuildResult",
    "PatchOptions",
    "ProofOptions",
    "batch_build",
    "build_book",
    "check_book",
    "diagnose_environment",
    "format_doctor_report",
    "patch_book",
    "proof_book",
]
