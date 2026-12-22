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


def build_book(options: BuildOptions, *, log: LogCallback | None = None) -> BuildResult:
    """Build a Read-Along EPUB in-process using ``cli.run_build`` and load its report JSON."""
    out_path = os.path.abspath(options.out)
    report_path = _resolve_report_path(out_path, options.report)
    args = options.to_namespace()

    if log is not None and log is not print and not options.quiet:
        writer = _LogWriter(log, sys.stdout)
        with contextlib.redirect_stdout(writer):
            exit_code = int(cli.run_build(args))
        writer.flush()
    else:
        exit_code = int(cli.run_build(args))

    report = None if options.dry_run else _load_json_if_present(report_path)
    return BuildResult(
        exit_code=exit_code,
        output=out_path,
        report_path=report_path,
        report=report,
        ok=(exit_code == 0),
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
