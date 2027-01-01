"""Command line entry point for ``readalign``.

Everything below argparse is imported inside the function that needs it. Pulling in lxml and the
rest of the package costs 80ms, which is more than ``readalign --version`` should ever take.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
import tempfile
import time
import zipfile
import zlib
from urllib.parse import unquote

from . import __version__
from .errors import InputError, ReadAlignError
from .fs import ensure_directory, is_within, reserve_work_paths, same_path
from .members import open_archive

DEFAULT_MODEL = "large-v3-turbo"
DEFAULT_DRIFT = 2.5


def _cache_root() -> str:
    if os.name == "nt":
        base = os.environ.get("LOCALAPPDATA") or os.path.expanduser("~")
        return os.path.join(base, "readalign", "cache")
    base = os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache")
    return os.path.join(base, "readalign")


def _add_asr_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--model", default=DEFAULT_MODEL,
                        help=f"ASR model name (default: {DEFAULT_MODEL})")
    parser.add_argument("--language", default=None,
                        help="ISO language code of the narration (default: detect)")
    parser.add_argument("--asr-backend", choices=["auto", "faster-whisper", "mlx"], default="auto",
                        help="ASR backend: auto (default), faster-whisper, or mlx")
    parser.add_argument("--batch-size", type=int, default=1,
                        help="batch size for faster-whisper batched inference (default: 1)")
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"],
                        help="where to run the recogniser (default: auto)")
    parser.add_argument("--beam-size", type=int, default=5, help="whisper beam size (default: 5)")
    parser.add_argument("--no-vad", dest="vad", action="store_false", default=True,
                        help="disable the voice-activity filter")
    parser.add_argument("--skip-doc", action="append", default=[], metavar="PATTERN",
                        help="skip spine document matching href/filename/glob (repeatable)")
    parser.add_argument("--chapters", default=None, metavar="PATH",
                        help="JSON chapter map pinning documents to audio tracks/windows")
    parser.add_argument("--cache-dir", default=None,
                        help=f"transcript cache (default: {_cache_root()})")
    parser.add_argument("--no-cache", dest="cache", action="store_false", default=True,
                        help="do not read or write the transcript cache")
    parser.add_argument("--no-upgrade-epub2", dest="upgrade_epub2", action="store_false",
                        default=True,
                        help="refuse EPUB 2 input instead of upgrading it to EPUB 3 in memory")


def _add_packaging_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--granularity", choices=["sentence", "word"], default="sentence",
                        help="SMIL highlight granularity: sentence (default) or word")
    parser.add_argument("--audio-format", choices=["auto", "mp3", "aac"], default="auto",
                        help="embedded audio format: auto preserves supported codecs; mp3 avoids "
                             "AAC/Opus decoder limitations; aac transcodes to AAC .m4a "
                             "(default: auto)")
    parser.add_argument("--audio-bitrate", default="96k",
                        help="bitrate used when audio has to be transcoded (default: 96k)")
    parser.add_argument("--split-chapters", choices=["auto", "always", "never"], default="auto",
                        help="split monolithic audio by embedded chapters or max duration "
                             "(default: auto)")
    parser.add_argument("--max-track-minutes", type=float, default=45, metavar="MINUTES",
                        help="maximum track length before splitting on silence; 0 disables "
                             "duration splitting (default: 45)")
    parser.add_argument("--narrator", default=None, help="value for the media:narrator metadata")
    parser.add_argument("--external-audio-base", default=None, metavar="URL",
                        help="host audio remotely under this http:// or https:// base URL instead "
                             "of embedding audio in the EPUB")
    parser.add_argument("--highlight-color", default=None, metavar="COLOR",
                        help="custom CSS background color for the active read-along highlight")
    parser.add_argument("--highlight-css", default=None, metavar="PATH",
                        help="path to a custom CSS file for media-overlay highlighting")
    parser.add_argument("--accessibility-metadata", action="store_true", default=False,
                        help="add EPUB Accessibility 1.1 schema.org metadata")
    parser.add_argument("--preset", choices=["apple-books"], default=None,
                        help="apply packaging preset metadata and defaults (apple-books)")


def _add_build_passthrough_options(parser: argparse.ArgumentParser) -> None:
    _add_asr_options(parser)
    _add_packaging_options(parser)
    parser.add_argument("--drift-threshold", type=float, default=DEFAULT_DRIFT, metavar="SECONDS",
                        help="fail if any sentence drifts more than this "
                             f"(default: {DEFAULT_DRIFT})")
    parser.add_argument("--min-token-match", type=float, default=0.0, metavar="FRACTION",
                        help="exit 5 if the matched book-token fraction is below this "
                             "(0 to 1, default: 0, disabled)")
    sidecars = parser.add_mutually_exclusive_group()
    sidecars.add_argument("--sidecars", dest="sidecars", action="store_true", default=True,
                          help="write WebVTT and align.json next to the output (default)")
    sidecars.add_argument("--no-sidecars", dest="sidecars", action="store_false",
                          help="write only the EPUB and the report")
    parser.add_argument("--refine", action="store_true",
                        help="sharpen boundaries with a forced aligner "
                             "(defaults to MMS_FA, CC BY-NC 4.0, unless --aligner qwen3 is set)")
    parser.add_argument("--aligner", choices=["mms", "qwen3"], default=None,
                        help="forced-alignment backend: qwen3 (Apache-2.0, needs readalign[qwen3]) "
                             "or mms (CC BY-NC 4.0, needs readalign[refine]). "
                             "Passing --aligner enables refinement automatically")
    parser.add_argument("--verify", nargs="?", const="auto", default=None, metavar="EPUBCHECK",
                        help="validate the result with epubcheck after writing it (needs Java). "
                             "Pass its jar path, or leave the value off to search PATH, "
                             "EPUBCHECK_HOME and JAVA_HOME for one")
    parser.add_argument("--proof-report", nargs="?", const="auto", default=None, metavar="PATH",
                        help="write an interactive HTML proofing report (default path: "
                             "<out-stem>-proof.html beside --out)")
    parser.add_argument("--work-dir", default=None,
                        help="scratch directory to use instead of a temporary one")
    parser.add_argument("--quiet", action="store_true", help="only print errors and the summary")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="readalign",
        description="Turn a DRM-free audiobook and its ebook into one EPUB 3 with media overlays.",
    )
    parser.add_argument("--version", action="version", version=f"readalign {__version__}")
    subparsers = parser.add_subparsers(dest="command", required=True)

    build = subparsers.add_parser("build", help="align an audiobook to an ebook and write an EPUB")
    build.add_argument("inputs", nargs="*", metavar="INPUT",
                       help="optional positional EPUB and audio input in either order")
    build.add_argument("--audio", default=None,
                       help="audio file, or a directory of numbered files, or a glob")
    build.add_argument("--epub", default=None, help="the matching DRM-free EPUB")
    build.add_argument("--out", default=None,
                       help="path of the EPUB to write (default: <epub-stem>-readalong.epub)")
    build.add_argument("--report", default=None, metavar="PATH",
                       help="JSON report path (default: readalign-report.json beside --out)")
    build.add_argument("--open", action="store_true", default=False,
                       help="serve and open the proof report in your browser when done "
                            "(enables --proof-report if not set)")
    build.add_argument("--dry-run", action="store_true",
                       help="probe the inputs and print the plan without transcribing")
    _add_build_passthrough_options(build)

    check = subparsers.add_parser("check", help="validate the media overlays in an EPUB")
    check.add_argument("epub", help="the EPUB to inspect")
    check.add_argument("--json", action="store_true", help="print the findings as JSON")
    check.add_argument("--no-audio-probe", dest="probe", action="store_false", default=True,
                       help="skip the ffprobe duration check")
    check.add_argument("--a11y", "--accessibility", dest="accessibility", action="store_true",
                       default=False, help="audit EPUB Accessibility 1.1 metadata and CSS")
    check.add_argument("--preset", choices=["apple-books"], default=None,
                       help="audit reader preset readiness (apple-books)")

    patch = subparsers.add_parser(
        "patch", help="rebuild overlays from align.json without running ASR"
    )
    patch.add_argument("--epub", required=True, help="the matching DRM-free EPUB")
    patch.add_argument("--audio", required=True,
                       help="audio file, or a directory of numbered files, or a glob")
    patch.add_argument("--align", required=True, help="path to align.json from a previous build")
    patch.add_argument("--out", default=None,
                       help="path of the patched EPUB to write "
                            "(default: <epub-stem>-patched.epub)")
    _add_packaging_options(patch)
    patch.add_argument("--skip-doc", action="append", default=[], metavar="PATTERN",
                       help="skip spine document matching href/filename/glob (repeatable)")
    patch.add_argument("--language", default=None,
                       help="ISO language code for sentence splitting (default: OPF language)")
    patch.add_argument("--use-clip-times", dest="prefer_clip_times", action="store_true",
                       default=False,
                       help="prefer clip_begin/clip_end over start/end when both are present")
    patch.add_argument("--no-upgrade-epub2", dest="upgrade_epub2", action="store_false",
                       default=True,
                       help="refuse EPUB 2 input instead of upgrading it to EPUB 3 in memory")
    patch.add_argument("--work-dir", default=None,
                       help="scratch directory to use instead of a temporary one")
    patch.add_argument("--quiet", action="store_true", help="only print errors and the summary")

    proof = subparsers.add_parser(
        "proof", help="analyze narration discrepancies and export pickup/DAW proofing files"
    )
    proof.add_argument("inputs", nargs="*", metavar="INPUT",
                       help="optional positional EPUB and audio input in either order")
    proof.add_argument("--epub", default=None, help="the matching DRM-free EPUB")
    proof.add_argument("--audio", default=None,
                       help="audio file, or a directory of numbered files, or a glob")
    proof.add_argument("--out-dir", default=None,
                       help="directory for proofing bundle outputs (default: <epub-stem>-proof)")
    _add_asr_options(proof)
    proof.add_argument("--long-pause-seconds", type=float, default=2.5, metavar="SECONDS",
                       help="flag inter-word pauses at or above this length (default: 2.5)")
    proof.add_argument("--min-confidence", type=float, default=0.75, metavar="FRACTION",
                       help="confidence threshold for proofing summary (default: 0.75)")
    proof.add_argument("--daw", choices=["reaper", "audition", "protools"], default="reaper",
                       help="DAW marker export format (default: reaper)")
    proof.add_argument("--include-low-confidence", action="store_true", default=False,
                       help="include low-ASR-confidence guesses in pickup sheets and DAW markers")
    proof.add_argument("--open", action="store_true", default=False,
                       help="serve and open proof.html in your browser when done")
    proof.add_argument("--quiet", action="store_true", help="only print errors and the summary")

    batch = subparsers.add_parser(
        "batch", help="discover and build EPUB + audiobook pairs in batch mode"
    )
    batch.add_argument("--library", default=None,
                       help="directory containing paired files or per-book subfolders")
    batch.add_argument("--ebooks", default=None, help="directory of EPUB files")
    batch.add_argument("--audiobooks", default=None, help="directory of audiobook files/folders")
    batch.add_argument("--manifest", default=None,
                       help="CSV or JSON manifest describing batch jobs")
    batch.add_argument("--out", required=True, help="output directory for built EPUBs")
    resume_group = batch.add_mutually_exclusive_group()
    resume_group.add_argument("--resume", dest="resume", action="store_true", default=True,
                              help="skip jobs whose output EPUB already exists (default)")
    resume_group.add_argument("--no-resume", dest="resume", action="store_false",
                              help="rebuild jobs even if the output EPUB already exists")
    batch.add_argument("--fail-fast", action="store_true", default=False,
                       help="stop the batch after the first failed book")
    batch.add_argument("--summary", default=None, metavar="PATH",
                       help="JSON summary path (default: batch-summary.json inside --out)")
    _add_build_passthrough_options(batch)

    watch = subparsers.add_parser(
        "watch", help="watch a folder for settled EPUB + audio pairs and build them"
    )
    watch.add_argument("--in", dest="in_dir", required=True, help="watch input directory")
    watch.add_argument("--out", dest="out_dir", required=True, help="output directory")
    watch.add_argument("--poll", type=float, default=5.0, metavar="SECONDS",
                       help="seconds between directory scans (default: 5.0)")
    watch.add_argument("--settle", type=float, default=3.0, metavar="SECONDS",
                       help="seconds files must remain unchanged before building (default: 3.0)")
    watch.add_argument("--once", action="store_true", default=False,
                       help="scan once, process settled pairs, and exit")
    watch.add_argument("--state", default=None, metavar="PATH",
                       help="path to watch state JSON file")
    watch.add_argument("--max-retries", type=int, default=2, metavar="N",
                       help="retry failed builds up to N times before skipping (default: 2)")
    watch.add_argument("--retry-failed", action="store_true", default=False,
                       help="retry previously failed pairs even if max retries were reached")
    _add_build_passthrough_options(watch)

    ui = subparsers.add_parser(
        "ui", help="launch the local browser Studio workbench for drag-and-drop builds and proofing"
    )
    ui.add_argument("--port", type=int, default=8780,
                    help="local HTTP port (default: 8780; falls back to a free port if busy)")
    ui.add_argument("--no-open", dest="open", action="store_false", default=True,
                    help="do not automatically open the browser")
    ui.add_argument("--work-dir", default=None,
                    help="directory where Studio stores uploads and job outputs")

    doctor = subparsers.add_parser(
        "doctor", help="check Python, ffmpeg, GPU acceleration, optional extras, and epubcheck"
    )
    doctor.add_argument("--json", action="store_true", default=False,
                        help="print diagnostics as JSON")

    view = subparsers.add_parser(
        "view", help="serve an existing proof.html report locally with HTTP Range audio seeking"
    )
    view.add_argument("html_path", help="path to proof.html")
    view.add_argument("--port", type=int, default=0,
                      help="local HTTP port (default: 0, auto-select a free port)")
    view.add_argument("--no-open", dest="open", action="store_false", default=True,
                      help="do not automatically open the browser")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "build":
            return run_build(args)
        if args.command == "patch":
            return run_patch(args)
        if args.command == "proof":
            return run_proof(args)
        if args.command == "batch":
            return run_batch_cmd(args)
        if args.command == "watch":
            return run_watch_cmd(args)
        if args.command == "ui":
            return run_ui(args)
        if args.command == "doctor":
            return run_doctor(args)
        if args.command == "view":
            return run_view(args)
        return run_check(args)
    except ReadAlignError as exc:
        print(f"readalign: {exc}", file=sys.stderr)
        return exc.exit_code
    except KeyboardInterrupt:
        print("readalign: interrupted", file=sys.stderr)
        return 130
    except BrokenPipeError:  # pragma: no cover - only when output is piped into head
        return 0


def _dry_run_plan(package, tracks, log) -> int:
    from collections import Counter

    log("")
    log("dry run, nothing will be transcribed or written")
    version_note = (
        f"EPUB {package.version} (upgraded from EPUB {package.source_epub_version})"
        if package.upgraded_from_epub2
        else f"EPUB {package.version}"
    )
    log(f"  ebook          {package.title() or '(untitled)'}  {version_note}")
    log(f"  documents      {len(package.docs)} of {len(package.spine_ids)} spine items carry text")
    log(f"  sentences      {sum(len(doc.sentences) for doc in package.docs)}")
    total = sum(track.duration for track in tracks)
    source_counts = Counter(track.source for track in tracks)
    if len(source_counts) != len(tracks):
        log(f"  audio          {len(tracks)} track(s) from {len(source_counts)} source file(s), "
            f"{total / 3600:.2f} hours")
    else:
        log(f"  audio          {len(tracks)} file(s), {total / 3600:.2f} hours")
    for track in tracks:
        note = " (transcode)" if track.transcoded else " (stream copy)"
        if source_counts[track.source] > 1:
            title = track.chapters[0].title if track.chapters else os.path.basename(track.href)
            name = f"{os.path.basename(track.href)} ({os.path.basename(track.source)}: {title})"
        else:
            name = os.path.basename(track.source)
        log(f"    {track.index:>3}  {name}  "
            f"{track.duration / 60:.1f} min  -> {track.media_type}{note}")
    return 0


def _load_chapter_map(path: str | None):
    if not path:
        return None
    from .align import load_chapter_map

    return load_chapter_map(path)


def _read_highlight_css(path: str | None) -> str | None:
    if path is None:
        return None
    if os.path.isdir(path):
        raise InputError(f"--highlight-css points at a directory: {path}")
    try:
        with open(path, encoding="utf-8") as handle:
            return handle.read()
    except OSError as exc:
        raise InputError(f"cannot read --highlight-css file {path}: {exc}") from exc
    except UnicodeDecodeError as exc:
        raise InputError(f"--highlight-css file {path} is not valid UTF-8: {exc}") from exc


def _default_output_path(epub_path: str, suffix: str) -> str:
    stem = os.path.splitext(os.path.basename(epub_path))[0]
    return os.path.join(os.getcwd(), f"{stem}{suffix}")


def _resolve_epub_audio(args, *, command: str) -> tuple[str, str]:
    epub_path = getattr(args, "epub", None)
    audio_path = getattr(args, "audio", None)
    for item in getattr(args, "inputs", None) or ():
        if item.lower().endswith(".epub"):
            if epub_path is not None:
                raise InputError(f"multiple EPUB inputs given to {command}: {epub_path}, {item}")
            epub_path = item
        else:
            if audio_path is not None:
                raise InputError(
                    f"multiple audio inputs given to {command}: {audio_path}, {item}"
                )
            audio_path = item
    if not epub_path or not audio_path:
        missing = []
        if not epub_path:
            missing.append("an EPUB")
        if not audio_path:
            missing.append("an audio input")
        joined = " and ".join(missing)
        raise InputError(
            f"{command} requires {joined} (pass 'readalign {command} book.epub audiobook.m4b' "
            f"or --epub/--audio)"
        )
    args.epub = epub_path
    args.audio = audio_path
    return epub_path, audio_path


def _resolve_proof_report_path(out_path: str, option: str | None) -> str | None:
    if not option:
        return None
    if option == "auto":
        stem = os.path.splitext(os.path.basename(out_path))[0]
        return os.path.join(os.path.dirname(out_path), f"{stem}-proof.html")
    return os.path.abspath(option)


def _transcribe_and_align(
    args,
    package,
    sentences,
    tracks,
    work_dir: str,
    *,
    chapter_map: list[dict] | None = None,
    log,
) -> tuple[list, dict, object, dict[int, str], str | None]:
    from .align import align
    from .asr import transcribe_tracks
    from .audio import decode_wav

    for track in tracks:
        decode_wav(track, work_dir)

    cache_dir = (args.cache_dir or _cache_root()) if getattr(args, "cache", True) else None
    asr_backend = getattr(args, "asr_backend", "auto")
    batch_size = getattr(args, "batch_size", 1)
    log("transcribing")
    words, asr_info = transcribe_tracks(
        tracks,
        model_name=args.model,
        device=args.device,
        language=args.language,
        vad=args.vad,
        beam_size=args.beam_size,
        cache_dir=cache_dir,
        backend=asr_backend,
        batch_size=batch_size,
        log=log,
    )
    if asr_info["cached_tracks"] == len(tracks):
        log(f"  {len(words)} words from cache in {asr_info['seconds']}s")
    else:
        log(f"  {len(words)} words in {asr_info['seconds']}s on {asr_info['device']}")

    doc_hrefs = {index: doc.href for index, doc in enumerate(package.docs)}
    effective_language = args.language or asr_info.get("language")

    log("aligning")
    result = align(
        sentences,
        words,
        tracks,
        log=log,
        chapter_map=chapter_map,
        doc_hrefs=doc_hrefs,
        language=effective_language,
    )
    return words, asr_info, result, doc_hrefs, effective_language


def _validate_asr_args(args) -> None:
    if args.beam_size < 1:
        raise InputError("--beam-size must be a positive integer")
    batch_size = getattr(args, "batch_size", 1)
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise InputError("--batch-size must be a positive integer")


def _load_book_package(args, log):
    from .epub import load_epub

    skip_docs = tuple(getattr(args, "skip_doc", None) or ())
    log(f"readalign {__version__}")
    log(f"reading {args.epub}")
    package = load_epub(
        args.epub,
        upgrade_epub2=getattr(args, "upgrade_epub2", True),
        skip_docs=skip_docs,
        language=getattr(args, "language", None),
    )
    if package.upgraded_from_epub2:
        log(f"  upgraded EPUB {package.source_epub_version} to EPUB {package.version} in memory")
    if package.skipped_docs:
        log(f"  skipped {len(package.skipped_docs)} document(s) via --skip-doc")
    for pattern in getattr(package, "unmatched_skip_docs", ()):
        log(f"  warning: --skip-doc pattern matched no spine document: {pattern}")
    sentences = [sentence for doc in package.docs for sentence in doc.sentences]
    if not sentences:
        raise InputError(
            f"{args.epub} has spine documents but no sentences in them. It may be a "
            "fixed-layout or image-only EPUB, which readalign cannot narrate."
        )
    log(f"  {len(package.docs)} content documents, {len(sentences)} sentences")
    return package, sentences


def run_build(args) -> int:
    from .audio import discover_inputs, plan_tracks, prepare_tracks, require_ffmpeg
    from .package import (
        build_output,
        ensure_mimetype,
        validate_external_audio_base,
        write_epub,
    )
    from .report import build_report, document_stats, format_summary, write_report

    log = (lambda *_: None) if args.quiet else print
    started = time.monotonic()
    warnings: list[str] = []

    if not math.isfinite(args.drift_threshold) or args.drift_threshold <= 0:
        raise InputError("--drift-threshold must be a finite positive number of seconds")
    if not math.isfinite(args.min_token_match) or not 0 <= args.min_token_match <= 1:
        raise InputError("--min-token-match must be a finite fraction between 0 and 1")
    _validate_asr_args(args)
    if not math.isfinite(args.max_track_minutes) or args.max_track_minutes < 0:
        raise InputError("--max-track-minutes must be a finite non-negative number of minutes")
    external_audio_base = (
        validate_external_audio_base(args.external_audio_base)
        if args.external_audio_base is not None
        else None
    )
    highlight_color = getattr(args, "highlight_color", None)
    highlight_css_path = getattr(args, "highlight_css", None)
    highlight_css = _read_highlight_css(highlight_css_path)
    accessibility_metadata = bool(getattr(args, "accessibility_metadata", False))
    preset = getattr(args, "preset", None)
    chapters_path = getattr(args, "chapters", None)
    chapter_map = _load_chapter_map(chapters_path)
    asr_backend = getattr(args, "asr_backend", "auto")
    batch_size = getattr(args, "batch_size", 1)
    open_report = bool(getattr(args, "open", False))
    proof_report_opt = getattr(args, "proof_report", None)
    if open_report and not proof_report_opt:
        proof_report_opt = "auto"

    epub_path, _ = _resolve_epub_audio(args, command="build")
    if not args.out:
        args.out = _default_output_path(epub_path, "-readalong.epub")
    out_path = os.path.abspath(args.out)
    if os.path.isdir(out_path):
        raise InputError(f"--out points at a directory: {out_path}")
    if same_path(out_path, args.epub):
        raise InputError("--out is the same file as --epub, which would overwrite your ebook")
    report_path = os.path.abspath(args.report) if args.report else os.path.join(
        os.path.dirname(out_path), "readalign-report.json"
    )
    if os.path.isdir(report_path):
        raise InputError(f"--report points at a directory: {report_path}")
    if same_path(report_path, args.epub) or same_path(report_path, out_path):
        raise InputError("--report would overwrite the input or output EPUB")
    directory = os.path.join(os.path.dirname(out_path),
                             os.path.splitext(os.path.basename(out_path))[0] + "-sidecars")
    if args.sidecars and is_within(report_path, directory):
        raise InputError("--report must be outside the generated sidecar directory")

    proof_report_path = _resolve_proof_report_path(out_path, proof_report_opt)
    if proof_report_path is not None:
        if os.path.isdir(proof_report_path):
            raise InputError(f"--proof-report points at a directory: {proof_report_path}")
        if (
            same_path(proof_report_path, args.epub)
            or same_path(proof_report_path, out_path)
            or same_path(proof_report_path, report_path)
        ):
            raise InputError("--proof-report would overwrite the input, output EPUB, or report")
        if args.sidecars and is_within(proof_report_path, directory):
            raise InputError("--proof-report must be outside the generated sidecar directory")

    verification_tool = None
    if args.verify and not args.dry_run:
        from .verify import find_epubcheck

        verification_tool = find_epubcheck(args.verify)

    require_ffmpeg()
    package, sentences = _load_book_package(args, log)

    sources = discover_inputs(args.audio)
    for source in sources:
        if same_path(out_path, source) or same_path(report_path, source):
            raise InputError(f"an output path would overwrite source audio: {source}")
        if proof_report_path is not None and same_path(proof_report_path, source):
            raise InputError(f"--proof-report would overwrite source audio: {source}")
    if args.sidecars:
        for path in [args.epub, out_path, *sources]:
            if is_within(path, directory):
                raise InputError(f"inputs and output EPUB must be outside the generated "
                                 f"sidecar directory: {path}")
    log(f"preparing {len(sources)} audio file(s)")
    work_dir = args.work_dir or tempfile.mkdtemp(prefix="readalign-")
    temporary = args.work_dir is None
    ensure_directory(work_dir, "work directory")
    try:
        protected = [args.epub, out_path, report_path, *sources]
        if proof_report_path is not None:
            protected.append(proof_report_path)
        reserve_work_paths(work_dir, len(sources), protected)
        allow_opus = not (preset == "apple-books" and args.audio_format == "auto")
        planned = plan_tracks(
            sources,
            audio_format=args.audio_format,
            split_chapters=args.split_chapters,
            max_track_minutes=args.max_track_minutes,
            allow_opus=allow_opus,
        )
        reserve_work_paths(work_dir, len(planned), protected)
        tracks = prepare_tracks(
            sources, work_dir, args.audio_bitrate, log=log,
            audio_format=args.audio_format, allow_opus=allow_opus, planned=planned,
        )
        if args.dry_run:
            return _dry_run_plan(package, tracks, log)

        words, asr_info, result, doc_hrefs, effective_language = _transcribe_and_align(
            args, package, sentences, tracks, work_dir, chapter_map=chapter_map, log=log
        )
        effective_aligner = args.aligner or ("mms" if args.refine else None)
        if effective_aligner is not None:
            from .refine import refine

            asr_info["refine"] = refine(
                result,
                tracks,
                device=args.device,
                aligner=effective_aligner,
                language=effective_language,
                log=log,
            )
            if effective_aligner == "mms":
                warnings.append(
                    "built with --refine: the MMS-300m aligner is CC BY-NC 4.0, so these timings "
                    "are for non-commercial use"
                )

        entries_by_doc: dict[str, list] = {}
        for entry in result.timed:
            doc = package.docs[entry.sentence.doc_index]
            entries_by_doc.setdefault(doc.manifest_id, []).append(entry)
        if not entries_by_doc:
            raise InputError(
                "no sentence could be timed, so there is nothing to write. Check that the audio "
                "and the ebook are the same work."
            )

        files, summary = build_output(
            package,
            entries_by_doc,
            tracks,
            narrator=args.narrator,
            granularity=args.granularity,
            external_audio_base=external_audio_base,
            highlight_color=highlight_color,
            highlight_css=highlight_css,
            accessibility_metadata=accessibility_metadata,
            preset=preset,
        )
        ensure_mimetype(files)
        write_epub(out_path, files, package.order)
        log(f"wrote {out_path} ({os.path.getsize(out_path) / 1_048_576:.1f} MB, "
            f"{summary['overlays']} overlays, {summary['total_duration']})")

        verification = None
        if args.verify:
            from .verify import run_epubcheck

            log("verifying with epubcheck")
            verification = run_epubcheck(out_path, verification_tool, log=log)

        stats = document_stats(package, result)
        for pattern in getattr(package, "unmatched_skip_docs", ()):
            warnings.append(f"--skip-doc pattern matched no spine document: {pattern}")
        warnings.extend(getattr(result, "warnings", ()))
        for doc in package.docs:
            if doc.recovered:
                warnings.append(f"{doc.href} had malformed XML and was parsed in recovery mode")
            if doc.reencoded_from:
                warnings.append(f"{doc.href} was decoded as {doc.reencoded_from}, not UTF-8")
        if result.unaligned_regions:
            warnings.append(
                f"{len(result.unaligned_regions)} stretch(es) of the book had no match in the "
                "narration and were timed by interpolation"
            )
        asr_info["split_chapters"] = args.split_chapters
        extras = {
            "elapsed_seconds": round(time.monotonic() - started, 1),
            "audio_format": args.audio_format,
            "split_chapters": args.split_chapters,
            "asr_backend": asr_info.get("backend", asr_backend),
            "batch_size": asr_info.get("batch_size", batch_size),
            "token_match_gate": {
                "threshold": args.min_token_match,
                "passed": (result.matched_tokens / result.book_tokens
                           if result.book_tokens else 0.0) >= args.min_token_match,
            },
            "overlay_duration": summary["total_duration"],
            "granularity": args.granularity,
            **(
                {"external_audio_base": external_audio_base}
                if external_audio_base is not None
                else {}
            ),
            **({"highlight_color": highlight_color} if highlight_color is not None else {}),
            **({"accessibility_metadata": True} if accessibility_metadata or preset else {}),
            **({"preset": preset} if preset is not None else {}),
            **({"skipped_docs": list(package.skipped_docs)} if package.skipped_docs else {}),
            **({"chapter_map": os.path.abspath(chapters_path)} if chapters_path else {}),
            **({"proof_report": proof_report_path} if proof_report_path is not None else {}),
            **({"verify": verification} if verification is not None else {}),
        }
        report = build_report(
            package, result, tracks, stats,
            output=out_path,
            asr_info=asr_info,
            drift_threshold=args.drift_threshold,
            warnings=warnings,
            split_chapters=args.split_chapters,
            extras=extras,
        )
        write_report(report_path, report)

        if proof_report_path is not None:
            from .proofing import write_proof_report

            proof_audio_sources = summary["audio_hrefs"] if external_audio_base else None
            write_proof_report(
                proof_report_path,
                package=package,
                result=result,
                tracks=tracks,
                asr_words=words,
                report=report,
                drift_threshold=args.drift_threshold,
                audio_sources=proof_audio_sources,
            )
            log(f"wrote proofing report to {proof_report_path}")

        if args.sidecars:
            from .sidecar import write_sidecars

            written = write_sidecars(
                directory, result, tracks,
                doc_hrefs,
                summary["audio_hrefs"],
                title=package.title(),
                granularity=args.granularity,
            )
            log(f"wrote {len(written)} sidecar file(s) to {directory}")
    finally:
        if temporary:
            shutil.rmtree(work_dir, ignore_errors=True)

    print(format_summary(report))
    print(f"  report         {report_path}")
    if proof_report_path is not None:
        print(f"  proof report   {proof_report_path}")
    if verification is not None:
        verdict = "clean" if verification["ok"] else "reported problems"
        print(f"  epubcheck      {verification['errors']} error(s), "
              f"{verification['warnings']} warning(s): {verdict}")
    if not report["drift"]["within_threshold"]:
        print(
            f"readalign: max drift {report['drift']['max']:.2f}s exceeds the "
            f"--drift-threshold of {args.drift_threshold:.2f}s. The EPUB was still written; "
            f"check {report_path} for where it slipped.",
            file=sys.stderr,
        )
        exit_code = 3
    elif verification is not None and not verification["ok"]:
        print(
            "readalign: epubcheck reported problems with the output; the lines above are its "
            f"own. See the verify section of {report_path}.",
            file=sys.stderr,
        )
        exit_code = 4
    elif not report["token_match_gate"]["passed"]:
        print(
            f"readalign: token match {report['coverage']['token_match_rate']:.1%} is below "
            f"--min-token-match {args.min_token_match:.1%}. The EPUB was still written; "
            f"inspect {report_path} for unmatched regions.",
            file=sys.stderr,
        )
        exit_code = 5
    else:
        exit_code = 0

    if open_report and proof_report_path is not None:
        from .webui import serve_proof_report

        extra_roots = tuple(sorted({os.path.dirname(os.path.abspath(s)) for s in sources}))
        serve_proof_report(proof_report_path, extra_roots=extra_roots, open_browser=True)
    return exit_code


def _open_package(archive, path: str):
    """Return the package document path and its parsed root, or raise a plain InputError."""
    from lxml import etree

    from .epub import CONTAINER_NS

    names = set(archive.namelist())
    if "META-INF/container.xml" not in names:
        raise InputError(f"{path} has no META-INF/container.xml, so it is not an EPUB")
    try:
        container = etree.fromstring(archive.read("META-INF/container.xml"),
                                     etree.XMLParser(resolve_entities=False))
    except etree.XMLSyntaxError as exc:
        raise InputError(
            f"{path}: META-INF/container.xml is not well-formed XML: {exc}"
        ) from None
    rootfile = container.find(f".//{{{CONTAINER_NS}}}rootfile")
    if rootfile is None or not rootfile.get("full-path"):
        raise InputError(f"{path} has no rootfile in META-INF/container.xml")
    opf_path = rootfile.get("full-path")
    if opf_path not in names:
        raise InputError(f"{path} names a package document that is missing: {opf_path}")
    try:
        return opf_path, etree.fromstring(archive.read(opf_path),
                                         etree.XMLParser(resolve_entities=False))
    except etree.XMLSyntaxError as exc:
        raise InputError(
            f"{path}: the package document {opf_path} is not well-formed XML: {exc}"
        ) from None


def _overlay_durations(
    opf, opf_ns: str, errors: list[str]
) -> tuple[dict[str, float], float | None]:
    from .clock import parse_clock

    durations: dict[str, float] = {}
    total: float | None = None
    for meta in opf.iter(f"{{{opf_ns}}}meta"):
        if meta.get("property") != "media:duration":
            continue
        try:
            value = parse_clock((meta.text or "").strip())
        except ValueError as exc:
            errors.append(f"media:duration is not a SMIL clock value: {exc}")
            continue
        refines = meta.get("refines")
        if refines:
            durations[refines.lstrip("#")] = value
        else:
            total = value
    return durations, total


def _fragment_ids(
    archive, doc_path: str, cache: dict[str, set[str] | None], errors: list[str]
) -> set[str] | None:
    """The ids of one content document, or None when the document cannot be parsed at all."""
    from .epub import element_ids, parse_content_document
    from .errors import InputError

    if doc_path not in cache:
        try:
            tree, _, _ = parse_content_document(archive.read(doc_path), doc_path)
        except InputError as exc:
            errors.append(str(exc))
            cache[doc_path] = None
        else:
            cache[doc_path] = element_ids(tree)
    return cache[doc_path]


def _probe_clip_ends(archive, max_clip_end: dict[str, float], errors: list[str],
                     warnings: list[str]) -> dict[str, float]:
    """Acceptance check: no clipEnd may sit past the real duration ffprobe reports."""
    from .audio import _duration_of, ffprobe

    durations: dict[str, float] = {}
    with tempfile.TemporaryDirectory(prefix="readalign-check-") as scratch:
        for index, (audio_path, clip_end) in enumerate(sorted(max_clip_end.items())):
            # Archive names are URL paths, not trusted OS filenames (especially on Windows).
            extracted = os.path.join(scratch, f"audio-{index:04d}")
            with archive.open(audio_path) as source, open(extracted, "wb") as handle:
                shutil.copyfileobj(source, handle, 1 << 20)
            try:
                duration = _duration_of(ffprobe(extracted), audio_path)
            except (ReadAlignError, KeyError, ValueError, TypeError) as exc:
                errors.append(f"could not probe {audio_path}: {exc}")
                continue
            durations[audio_path] = round(duration, 3)
            if clip_end > duration + 0.05:
                errors.append(
                    f"{audio_path}: a clipEnd of {clip_end:.3f}s is past the file's real "
                    f"duration of {duration:.3f}s"
                )
    return durations


def check_epub(path: str, *, probe_audio: bool = True) -> dict:
    """Validate the media overlays of an EPUB. Structural faults are reported, not raised."""
    try:
        return _check_epub(path, probe_audio=probe_audio)
    except (zipfile.BadZipFile, zlib.error, NotImplementedError, RuntimeError) as exc:
        raise InputError(f"{path} is not a readable EPUB: {exc}") from None


def _check_epub(path: str, *, probe_audio: bool) -> dict:
    from lxml import etree

    from .clock import parse_clock
    from .epub import OPF_NS
    from .smil import SMIL_NS, is_remote_url, resolve_zip_href

    errors: list[str] = []
    warnings: list[str] = []
    with open_archive(path) as archive:
        names = set(archive.namelist())
        if len(names) != len(archive.namelist()):
            errors.append("the archive contains duplicate member names")
        entries = archive.infolist()
        if not entries or entries[0].filename != "mimetype":
            errors.append("the first archive entry is not 'mimetype'")
        elif entries[0].compress_type != zipfile.ZIP_STORED:
            errors.append("the 'mimetype' entry is compressed; OCF requires it stored")
        elif archive.read("mimetype") != b"application/epub+zip":
            errors.append("the 'mimetype' entry does not contain application/epub+zip")

        opf_path, opf = _open_package(archive, path)
        items = {item.get("id"): item for item in opf.iter(f"{{{OPF_NS}}}item") if item.get("id")}
        manifest_items = list(opf.iter(f"{{{OPF_NS}}}item"))
        if len(items) != len(manifest_items):
            errors.append("the manifest has missing or duplicate item ids")
        manifested: dict[str, str] = {}
        for item in items.values():
            href = item.get("href", "")
            key = href if is_remote_url(href) else resolve_zip_href(opf_path, href)
            manifested[key] = item.get("media-type", "")
        spine = [ref.get("idref") for ref in opf.iter(f"{{{OPF_NS}}}itemref") if ref.get("idref")]
        for idref in spine:
            if idref not in items:
                errors.append(f"spine itemref '{idref}' has no manifest item")
        durations, total_meta = _overlay_durations(opf, OPF_NS, errors)

        fragments: dict[str, set[str]] = {}
        max_clip_end: dict[str, float] = {}
        overlays = 0
        pars = 0
        text_targets: set[tuple[str, str]] = set()
        last_clip_end: dict[str, float] = {}
        gaps: dict[str, float] = {}
        backward_jumps: dict[str, float] = {}
        clip_total = 0.0

        for idref in spine:
            item = items.get(idref)
            overlay_id = item.get("media-overlay") if item is not None else None
            if not overlay_id:
                continue
            overlays += 1
            overlay = items.get(overlay_id)
            if overlay is None:
                errors.append(
                    f"'{idref}' points at media-overlay '{overlay_id}', which is not in the "
                    "manifest"
                )
                continue
            if overlay.get("media-type") != "application/smil+xml":
                errors.append(
                    f"overlay '{overlay_id}' is declared as {overlay.get('media-type')}, not "
                    "application/smil+xml"
                )
            smil_path = resolve_zip_href(opf_path, overlay.get("href", ""))
            if smil_path not in names:
                errors.append(f"overlay '{overlay_id}' is missing from the archive: {smil_path}")
                continue
            if overlay_id not in durations:
                warnings.append(f"overlay '{overlay_id}' has no media:duration metadata")
            try:
                smil = etree.fromstring(archive.read(smil_path),
                                         etree.XMLParser(resolve_entities=False))
            except etree.XMLSyntaxError as exc:
                errors.append(f"{smil_path}: the overlay is not well-formed XML: {exc}")
                continue
            overlay_clip = 0.0
            overlay_pars = list(smil.iter(f"{{{SMIL_NS}}}par"))
            overlay_props = set((overlay.get("properties") or "").split())
            overlay_uses_remote = False
            if smil.tag != f"{{{SMIL_NS}}}smil" or not overlay_pars:
                errors.append(f"{smil_path}: overlay has no SMIL par elements")
            expected_document = resolve_zip_href(opf_path, item.get("href", ""))
            for par in overlay_pars:
                pars += 1
                text = par.find(f"{{{SMIL_NS}}}text")
                audio = par.find(f"{{{SMIL_NS}}}audio")
                if text is None or not text.get("src"):
                    errors.append(f"{smil_path}: a par has no text src")
                    continue
                src = text.get("src")
                doc_path = resolve_zip_href(smil_path, src)
                fragment = unquote(src.split("#", 1)[1]) if "#" in src else ""
                text_targets.add((doc_path, fragment))
                if doc_path != expected_document:
                    errors.append(f"{smil_path}: text points outside its associated document")
                if manifested.get(doc_path) not in {"application/xhtml+xml", "image/svg+xml"}:
                    errors.append(f"{smil_path}: text target is not a manifested content document")
                if doc_path not in names:
                    errors.append(f"{smil_path}: text points at a missing document {doc_path}")
                elif fragment:
                    ids = _fragment_ids(archive, doc_path, fragments, errors)
                    if ids is not None and fragment not in ids:
                        errors.append(f"{smil_path}: no element '{fragment}' in {doc_path}")
                if audio is None or not audio.get("src"):
                    errors.append(f"{smil_path}: a par has no audio src")
                    continue
                raw_audio_src = audio.get("src")
                remote_audio = is_remote_url(raw_audio_src)
                audio_path = (
                    raw_audio_src if remote_audio else resolve_zip_href(smil_path, raw_audio_src)
                )
                if not manifested.get(audio_path, "").startswith("audio/"):
                    errors.append(f"{smil_path}: audio target is not a manifested audio file")
                if remote_audio:
                    overlay_uses_remote = True
                elif audio_path not in names:
                    errors.append(f"{smil_path}: audio points at a missing file {audio_path}")
                    continue
                try:
                    begin = parse_clock(audio.get("clipBegin", "0s"))
                    end = parse_clock(audio.get("clipEnd", "0s"))
                except ValueError as exc:
                    errors.append(f"{smil_path}: {exc}")
                    continue
                if end <= begin:
                    errors.append(f"{smil_path}: clipEnd {end} is not after clipBegin {begin}")
                else:
                    previous_end = last_clip_end.get(audio_path)
                    if previous_end is not None:
                        delta = begin - previous_end
                        if delta > 0.0005:
                            gaps[audio_path] = gaps.get(audio_path, 0.0) + delta
                        elif delta < -0.0005:
                            backward_jumps[audio_path] = backward_jumps.get(audio_path, 0.0) - delta
                    last_clip_end[audio_path] = end
                overlay_clip += max(0.0, end - begin)
                if not remote_audio:
                    max_clip_end[audio_path] = max(max_clip_end.get(audio_path, 0.0), end)
            if overlay_uses_remote and "remote-resources" not in overlay_props:
                errors.append(
                    f"overlay '{overlay_id}' references remote audio without "
                    "properties=\"remote-resources\" in the manifest"
                )
            clip_total += overlay_clip
            declared = durations.get(overlay_id)
            if declared is not None and abs(declared - overlay_clip) > 1.0:
                errors.append(
                    f"overlay '{overlay_id}' declares {declared:.3f}s but its clips total "
                    f"{overlay_clip:.3f}s"
                )

        # Third-party overlays may intentionally skip or replay audio. Diagnose
        # discontinuities in spine order, including chapter boundaries, as warnings.
        for audio_path, seconds in gaps.items():
            warnings.append(f"{audio_path}: {seconds:.3f}s of unreferenced audio between clips")
        for audio_path, seconds in backward_jumps.items():
            warnings.append(
                f"{audio_path}: backward jumps total {seconds:.3f}s; audio may be replayed"
            )
        audio_durations = (
            _probe_clip_ends(archive, max_clip_end, errors, warnings)
            if probe_audio and max_clip_end
            else {}
        )
        if overlays == 0:
            errors.append("no spine document has a media-overlay attribute")
        if total_meta is None and overlays:
            warnings.append("the package has no unrefined media:duration for the whole book")
        elif total_meta is not None and abs(total_meta - clip_total) > 1.0:
            errors.append(
                f"package media:duration declares {total_meta:.3f}s but its clips total "
                f"{clip_total:.3f}s"
            )

    return {
        "epub": os.path.abspath(path),
        "overlays": overlays,
        "sentences": len(text_targets),
        "clips": pars,
        "clip_seconds": round(clip_total, 3),
        "declared_total": round(total_meta, 3) if total_meta is not None else None,
        "audio_durations": audio_durations,
        "errors": errors,
        "warnings": warnings,
        "ok": not errors,
    }


def check_epub_with_options(
    path: str,
    *,
    probe_audio: bool = True,
    accessibility: bool = False,
    preset: str | None = None,
) -> dict:
    """Validate media overlays and optionally merge accessibility and preset audit findings."""
    findings = check_epub(path, probe_audio=probe_audio)
    if accessibility:
        from .a11y import check_accessibility

        a11y = check_accessibility(path)
        findings["accessibility"] = a11y
        findings["errors"].extend(f"[a11y] {msg}" for msg in a11y["errors"])
        findings["warnings"].extend(f"[a11y] {msg}" for msg in a11y["warnings"])
    if preset is not None:
        if preset != "apple-books":
            raise InputError(f"unknown preset '{preset}': expected apple-books")
        from .a11y import check_apple_books

        preset_result = check_apple_books(path)
        findings["preset"] = preset_result
        findings["preset_name"] = preset
        findings["errors"].extend(f"[{preset}] {msg}" for msg in preset_result["errors"])
        findings["warnings"].extend(f"[{preset}] {msg}" for msg in preset_result["warnings"])
    findings["ok"] = not findings["errors"]
    return findings


def run_check(args) -> int:
    findings = check_epub_with_options(
        args.epub,
        probe_audio=args.probe,
        accessibility=bool(getattr(args, "accessibility", False)),
        preset=getattr(args, "preset", None),
    )
    if args.json:
        print(json.dumps(findings, ensure_ascii=False, indent=2))
        return 0 if findings["ok"] else 1

    print(f"checking {findings['epub']}")
    print(f"  overlays       {findings['overlays']}")
    print(f"  sentences      {findings['sentences']}")
    print(f"  audio clips    {findings['clips']}")
    print(f"  clip time      {findings['clip_seconds'] / 3600:.2f} hours")
    if findings["declared_total"] is not None:
        print(f"  media:duration {findings['declared_total'] / 3600:.2f} hours declared")
    if "accessibility" in findings:
        state = "ok" if findings["accessibility"]["ok"] else "failed"
        print(f"  accessibility  {state}")
    if "preset" in findings:
        state = "ok" if findings["preset"]["ok"] else "failed"
        print(f"  preset         {findings['preset_name']} ({state})")
    for warning in findings["warnings"][:20]:
        print(f"  warning        {warning}")
    hidden_warnings = len(findings["warnings"]) - 20
    if hidden_warnings > 0:
        print(f"  warning        and {hidden_warnings} more")
    for error in findings["errors"][:20]:
        print(f"  error          {error}", file=sys.stderr)
    hidden = len(findings["errors"]) - 20
    if hidden > 0:
        print(f"  error          and {hidden} more", file=sys.stderr)
    print("  result         " + ("ok" if findings["ok"] else "failed"))
    return 0 if findings["ok"] else 1


def run_patch(args) -> int:
    from .patch import patch_epub

    log = (lambda *_: None) if args.quiet else print
    if not args.out:
        args.out = _default_output_path(args.epub, "-patched.epub")
    highlight_css = _read_highlight_css(getattr(args, "highlight_css", None))
    summary = patch_epub(
        args.epub,
        args.audio,
        args.align,
        args.out,
        audio_format=args.audio_format,
        audio_bitrate=args.audio_bitrate,
        split_chapters=args.split_chapters,
        max_track_minutes=args.max_track_minutes,
        granularity=args.granularity,
        narrator=args.narrator,
        external_audio_base=args.external_audio_base,
        highlight_color=getattr(args, "highlight_color", None),
        highlight_css=highlight_css,
        accessibility_metadata=bool(getattr(args, "accessibility_metadata", False)),
        preset=getattr(args, "preset", None),
        skip_docs=tuple(getattr(args, "skip_doc", None) or ()),
        language=getattr(args, "language", None),
        prefer_clip_times=bool(getattr(args, "prefer_clip_times", False)),
        upgrade_epub2=args.upgrade_epub2,
        work_dir=args.work_dir,
        log=log,
    )
    log(
        f"patched {summary['out']} "
        f"({summary['matched_sentences']}/{summary['total_sentences']} sentences, "
        f"{summary['overlays']} overlays, ASR skipped)"
    )
    return 0


def run_proof(args) -> int:
    from .audio import discover_inputs, plan_tracks, prepare_tracks, require_ffmpeg
    from .proofing import analyze_narration, write_proof_bundle
    from .report import build_report, document_stats

    log = (lambda *_: None) if args.quiet else print
    _validate_asr_args(args)
    if not math.isfinite(args.long_pause_seconds) or args.long_pause_seconds <= 0:
        raise InputError("--long-pause-seconds must be a finite positive number")
    if not math.isfinite(args.min_confidence) or not 0 <= args.min_confidence <= 1:
        raise InputError("--min-confidence must be a finite fraction between 0 and 1")
    chapter_map = _load_chapter_map(getattr(args, "chapters", None))

    epub_path, _ = _resolve_epub_audio(args, command="proof")
    if not args.out_dir:
        args.out_dir = _default_output_path(epub_path, "-proof")
    out_dir = os.path.abspath(args.out_dir)
    if os.path.isfile(out_dir):
        raise InputError(f"--out-dir points at an existing file: {out_dir}")

    require_ffmpeg()
    package, sentences = _load_book_package(args, log)
    sources = discover_inputs(args.audio)
    warnings: list[str] = [
        f"--skip-doc pattern matched no spine document: {pattern}"
        for pattern in getattr(package, "unmatched_skip_docs", ())
    ]
    work_dir = tempfile.mkdtemp(prefix="readalign-proof-")
    try:
        protected = [args.epub, *sources]
        reserve_work_paths(work_dir, len(sources), protected)
        allow_opus = not (
            getattr(args, "preset", None) == "apple-books"
            and getattr(args, "audio_format", "auto") == "auto"
        )
        planned = plan_tracks(sources, allow_opus=allow_opus)
        reserve_work_paths(work_dir, len(planned), protected)
        tracks = prepare_tracks(
            sources, work_dir, "96k", log=log, allow_opus=allow_opus, planned=planned
        )
        words, asr_info, result, doc_hrefs, effective_language = _transcribe_and_align(
            args, package, sentences, tracks, work_dir, chapter_map=chapter_map, log=log
        )
        warnings.extend(getattr(result, "warnings", ()))
        stats = document_stats(package, result)
        report = build_report(
            package,
            result,
            tracks,
            stats,
            output=out_dir,
            asr_info=asr_info,
            drift_threshold=DEFAULT_DRIFT,
            warnings=warnings,
            extras={
                "asr_backend": asr_info.get("backend", getattr(args, "asr_backend", "auto")),
                "batch_size": asr_info.get("batch_size", getattr(args, "batch_size", 1)),
                **({"skipped_docs": list(package.skipped_docs)} if package.skipped_docs else {}),
            },
        )
        analysis = analyze_narration(
            sentences,
            words,
            result,
            tracks,
            long_pause_seconds=args.long_pause_seconds,
            min_confidence=args.min_confidence,
            doc_hrefs=doc_hrefs,
            language=effective_language,
            granularity="word",
        )
        bundle = write_proof_bundle(
            out_dir,
            analysis,
            report=report,
            daw=args.daw,
            include_low_confidence=bool(getattr(args, "include_low_confidence", False)),
        )
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)

    summary = analysis["summary"]
    log(
        f"wrote proof bundle to {out_dir} "
        f"({summary['total_issues']} issue(s): {summary['omission']} omission, "
        f"{summary['substitution']} substitution, {summary['insertion']} insertion, "
        f"{summary['long_pause']} long pause)"
    )
    log(f"  html           {bundle['html']}")
    log(f"  markers        {bundle['markers']}")
    if getattr(args, "open", False):
        from .webui import serve_proof_report

        extra_roots = tuple(sorted({os.path.dirname(os.path.abspath(s)) for s in sources}))
        serve_proof_report(bundle["html"], extra_roots=extra_roots, open_browser=True)
    return 0


def _build_fn_from_args(args, log):
    from .api import BuildOptions, build_book

    verify_opt: str | bool | None = args.verify
    proof_opt: str | bool | None = args.proof_report
    skip_docs = tuple(args.skip_doc or ())

    def _run_job(job):
        options = BuildOptions(
            epub=job.epub,
            audio=job.audio,
            out=job.out,
            report=job.report,
            model=args.model,
            language=args.language,
            asr_backend=args.asr_backend,
            batch_size=args.batch_size,
            drift_threshold=args.drift_threshold,
            min_token_match=args.min_token_match,
            sidecars=args.sidecars,
            narrator=args.narrator,
            refine=args.refine,
            aligner=args.aligner,
            granularity=args.granularity,
            external_audio_base=args.external_audio_base,
            highlight_color=args.highlight_color,
            highlight_css=args.highlight_css,
            accessibility_metadata=args.accessibility_metadata,
            preset=args.preset,
            skip_doc=skip_docs,
            chapters=args.chapters,
            proof_report=proof_opt,
            device=args.device,
            beam_size=args.beam_size,
            vad=args.vad,
            audio_bitrate=args.audio_bitrate,
            audio_format=args.audio_format,
            split_chapters=args.split_chapters,
            max_track_minutes=args.max_track_minutes,
            verify=verify_opt,
            work_dir=args.work_dir,
            cache_dir=args.cache_dir,
            cache=args.cache,
            upgrade_epub2=args.upgrade_epub2,
            quiet=args.quiet,
        )
        return build_book(options, log=log)

    return _run_job


def _validate_multi_book_proof_report(args, command: str) -> None:
    proof_opt = getattr(args, "proof_report", None)
    if proof_opt is not None and proof_opt != "auto":
        raise InputError(
            f"{command} only accepts bare --proof-report (auto per-book report), "
            f"not an explicit path '{proof_opt}', to avoid overwriting one HTML file across books"
        )


def run_batch_cmd(args) -> int:
    from .batch import discover_pairs, run_batch

    _validate_multi_book_proof_report(args, "batch")
    log = (lambda *_: None) if args.quiet else print
    jobs = discover_pairs(
        library_dir=args.library,
        ebooks_dir=args.ebooks,
        audiobooks_dir=args.audiobooks,
        manifest_path=args.manifest,
        out_dir=args.out,
    )
    summary_path = args.summary or os.path.join(os.path.abspath(args.out), "batch-summary.json")
    summary = run_batch(
        jobs,
        resume=args.resume,
        fail_fast=args.fail_fast,
        build_fn=_build_fn_from_args(args, log),
        summary_path=summary_path,
        log=log,
    )
    return 0 if summary["failed"] == 0 else 1


def run_watch_cmd(args) -> int:
    from .watch import run_watch

    _validate_multi_book_proof_report(args, "watch")
    log = (lambda *_: None) if args.quiet else print
    result = run_watch(
        args.in_dir,
        args.out_dir,
        poll_seconds=args.poll,
        settle_seconds=args.settle,
        once=args.once,
        max_retries=getattr(args, "max_retries", 2),
        retry_failed=bool(getattr(args, "retry_failed", False)),
        build_fn=_build_fn_from_args(args, log),
        state_path=args.state,
        log=log,
    )
    return 0 if result["ok"] else 1


def _validate_port(port: int) -> None:
    if isinstance(port, bool) or not 0 <= port <= 65535:
        raise InputError(f"--port must be between 0 and 65535 (got {port})")


def run_ui(args) -> int:
    from .webui import serve_studio

    _validate_port(args.port)
    serve_studio(
        port=args.port,
        open_browser=bool(getattr(args, "open", True)),
        workspace_dir=args.work_dir,
    )
    return 0


def run_doctor(args) -> int:
    from .doctor import diagnose_environment, format_doctor_report

    info = diagnose_environment()
    if getattr(args, "json", False):
        print(json.dumps(info, ensure_ascii=False, indent=2))
    else:
        print(format_doctor_report(info))
    return 0 if info.get("ok") else 1


def run_view(args) -> int:
    from .webui import serve_proof_report

    _validate_port(args.port)
    serve_proof_report(
        args.html_path,
        port=args.port,
        open_browser=bool(getattr(args, "open", True)),
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
