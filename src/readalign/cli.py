"""Command line entry point: ``readalign build`` and ``readalign check``.

Everything below argparse is imported inside the function that needs it. Pulling in lxml and the
rest of the package costs 80ms, which is more than ``readalign --version`` should ever take.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import posixpath
import shutil
import sys
import tempfile
import time
import zipfile
import zlib
from urllib.parse import unquote

from . import __version__
from .errors import InputError, ReadAlignError
from .fs import ensure_directory, is_within, same_path
from .members import open_archive

DEFAULT_MODEL = "large-v3-turbo"
DEFAULT_DRIFT = 2.5


def _cache_root() -> str:
    if os.name == "nt":
        base = os.environ.get("LOCALAPPDATA") or os.path.expanduser("~")
        return os.path.join(base, "readalign", "cache")
    base = os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache")
    return os.path.join(base, "readalign")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="readalign",
        description="Turn a DRM-free audiobook and its ebook into one EPUB 3 with media overlays.",
    )
    parser.add_argument("--version", action="version", version=f"readalign {__version__}")
    subparsers = parser.add_subparsers(dest="command", required=True)

    build = subparsers.add_parser("build", help="align an audiobook to an ebook and write an EPUB")
    build.add_argument("--audio", required=True,
                       help="audio file, or a directory of numbered files, or a glob")
    build.add_argument("--epub", required=True, help="the matching DRM-free EPUB")
    build.add_argument("--out", required=True, help="path of the EPUB to write")
    build.add_argument("--report", default=None, metavar="PATH",
                       help="JSON report path (default: readalign-report.json beside --out)")
    build.add_argument("--model", default=DEFAULT_MODEL,
                       help=f"faster-whisper model (default: {DEFAULT_MODEL})")
    build.add_argument("--language", default=None,
                       help="ISO language code of the narration (default: detect)")
    build.add_argument("--drift-threshold", type=float, default=DEFAULT_DRIFT, metavar="SECONDS",
                       help="fail if any sentence drifts more than this "
                            f"(default: {DEFAULT_DRIFT})")
    build.add_argument("--min-token-match", type=float, default=0.0, metavar="FRACTION",
                       help="exit 5 if the matched book-token fraction is below this "
                            "(0 to 1, default: 0, disabled)")
    sidecars = build.add_mutually_exclusive_group()
    sidecars.add_argument("--sidecars", dest="sidecars", action="store_true", default=True,
                          help="write WebVTT and align.json next to the output (default)")
    sidecars.add_argument("--no-sidecars", dest="sidecars", action="store_false",
                          help="write only the EPUB and the report")
    build.add_argument("--dry-run", action="store_true",
                       help="probe the inputs and print the plan without transcribing")
    build.add_argument("--narrator", default=None, help="value for the media:narrator metadata")
    build.add_argument("--refine", action="store_true",
                       help="sharpen boundaries with a forced aligner "
                            "(defaults to MMS_FA, CC BY-NC 4.0, unless --aligner qwen3 is set)")
    build.add_argument("--aligner", choices=["mms", "qwen3"], default=None,
                       help="forced-alignment backend: qwen3 (Apache-2.0, needs readalign[qwen3]) "
                            "or mms (CC BY-NC 4.0, needs readalign[refine]). "
                            "Passing --aligner enables refinement automatically")
    build.add_argument("--granularity", choices=["sentence", "word"], default="sentence",
                       help="SMIL highlight granularity: sentence (default) or word")
    build.add_argument("--external-audio-base", default=None, metavar="URL",
                       help="host audio remotely under this http:// or https:// base URL instead "
                            "of embedding audio in the EPUB")
    build.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"],
                       help="where to run the recogniser (default: auto)")
    build.add_argument("--beam-size", type=int, default=5, help="whisper beam size (default: 5)")
    build.add_argument("--no-vad", dest="vad", action="store_false", default=True,
                       help="disable the voice-activity filter")
    build.add_argument("--audio-bitrate", default="96k",
                       help="bitrate used when audio has to be transcoded (default: 96k)")
    build.add_argument("--audio-format", choices=["auto", "mp3"], default="auto",
                       help="embedded audio format: auto preserves supported codecs; mp3 avoids "
                            "AAC/Opus decoder limitations (default: auto)")
    build.add_argument("--split-chapters", choices=["auto", "always", "never"], default="auto",
                       help="split monolithic audio by embedded chapters or max duration "
                            "(default: auto)")
    build.add_argument("--max-track-minutes", type=float, default=45, metavar="MINUTES",
                       help="maximum track length before splitting on silence; 0 disables "
                            "duration splitting (default: 45)")
    build.add_argument("--verify", nargs="?", const="auto", default=None, metavar="EPUBCHECK",
                       help="validate the result with epubcheck after writing it (needs Java). "
                            "Pass its jar path, or leave the value off to search PATH, "
                            "EPUBCHECK_HOME and JAVA_HOME for one")
    build.add_argument("--work-dir", default=None,
                       help="scratch directory to use instead of a temporary one")
    build.add_argument("--cache-dir", default=None,
                       help=f"transcript cache (default: {_cache_root()})")
    build.add_argument("--no-cache", dest="cache", action="store_false", default=True,
                       help="do not read or write the transcript cache")
    build.add_argument("--no-upgrade-epub2", dest="upgrade_epub2", action="store_false",
                       default=True,
                       help="refuse EPUB 2 input instead of upgrading it to EPUB 3 in memory")
    build.add_argument("--quiet", action="store_true", help="only print errors and the summary")

    check = subparsers.add_parser("check", help="validate the media overlays in an EPUB")
    check.add_argument("epub", help="the EPUB to inspect")
    check.add_argument("--json", action="store_true", help="print the findings as JSON")
    check.add_argument("--no-audio-probe", dest="probe", action="store_false", default=True,
                       help="skip the ffprobe duration check")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "build":
            return run_build(args)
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


def _reserve_work_paths(work_dir: str, count: int, protected: list[str]) -> None:
    """Reserve all prepared audio and WAV paths before ffmpeg can modify any protected file."""
    for index in range(1, count + 1):
        scratch_paths = [os.path.join(work_dir, "audio", f"part{index:03d}{suffix}")
                         for suffix in (".mp3", ".m4a", ".opus")]
        scratch_paths.append(os.path.join(work_dir, "wav", f"part{index:03d}.wav"))
        for path in scratch_paths:
            if any(same_path(path, target) for target in protected):
                raise InputError(f"the work directory would overwrite an input or output: {path}")


def run_build(args) -> int:
    from .align import align
    from .audio import (
        decode_wav,
        discover_inputs,
        plan_tracks,
        prepare_tracks,
        require_ffmpeg,
    )
    from .epub import load_epub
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
    if args.beam_size < 1:
        raise InputError("--beam-size must be a positive integer")
    if not math.isfinite(args.max_track_minutes) or args.max_track_minutes < 0:
        raise InputError("--max-track-minutes must be a finite non-negative number of minutes")
    external_audio_base = (
        validate_external_audio_base(args.external_audio_base)
        if args.external_audio_base is not None
        else None
    )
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

    verification_tool = None
    if args.verify and not args.dry_run:
        from .verify import find_epubcheck

        verification_tool = find_epubcheck(args.verify)

    require_ffmpeg()
    log(f"readalign {__version__}")
    log(f"reading {args.epub}")
    package = load_epub(args.epub, upgrade_epub2=args.upgrade_epub2)
    if package.upgraded_from_epub2:
        log(f"  upgraded EPUB {package.source_epub_version} to EPUB {package.version} in memory")
    sentences = [sentence for doc in package.docs for sentence in doc.sentences]
    if not sentences:
        raise InputError(
            f"{args.epub} has spine documents but no sentences in them. It may be a "
            "fixed-layout or image-only EPUB, which readalign cannot narrate."
        )
    log(f"  {len(package.docs)} content documents, {len(sentences)} sentences")

    sources = discover_inputs(args.audio)
    for source in sources:
        if same_path(out_path, source) or same_path(report_path, source):
            raise InputError(f"an output path would overwrite source audio: {source}")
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
        _reserve_work_paths(work_dir, len(sources), protected)
        planned = plan_tracks(
            sources,
            audio_format=args.audio_format,
            split_chapters=args.split_chapters,
            max_track_minutes=args.max_track_minutes,
        )
        _reserve_work_paths(work_dir, len(planned), protected)
        tracks = prepare_tracks(
            sources, work_dir, args.audio_bitrate, log=log,
            audio_format=args.audio_format, planned=planned,
        )
        if args.dry_run:
            return _dry_run_plan(package, tracks, log)

        for track in tracks:
            decode_wav(track, work_dir)

        cache_dir = None
        if args.cache:
            cache_dir = args.cache_dir or _cache_root()
        log("transcribing")
        from .asr import transcribe_tracks

        words, asr_info = transcribe_tracks(
            tracks,
            model_name=args.model,
            device=args.device,
            language=args.language,
            vad=args.vad,
            beam_size=args.beam_size,
            cache_dir=cache_dir,
            log=log,
        )
        if asr_info["cached_tracks"] == len(tracks):
            log(f"  {len(words)} words from cache in {asr_info['seconds']}s")
        else:
            log(f"  {len(words)} words in {asr_info['seconds']}s on {asr_info['device']}")

        log("aligning")
        result = align(sentences, words, tracks, log=log)
        effective_aligner = args.aligner or ("mms" if args.refine else None)
        if effective_aligner is not None:
            from .refine import refine

            asr_info["refine"] = refine(
                result,
                tracks,
                device=args.device,
                aligner=effective_aligner,
                language=args.language or asr_info.get("language"),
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
        report = build_report(
            package, result, tracks, stats,
            output=out_path,
            asr_info=asr_info,
            drift_threshold=args.drift_threshold,
            warnings=warnings,
            split_chapters=args.split_chapters,
            extras={"elapsed_seconds": round(time.monotonic() - started, 1),
                    "audio_format": args.audio_format,
                    "split_chapters": args.split_chapters,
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
                    **({"verify": verification} if verification is not None else {})},
        )
        write_report(report_path, report)

        if args.sidecars:
            from .sidecar import write_sidecars

            written = write_sidecars(
                directory, result, tracks,
                {index: doc.href for index, doc in enumerate(package.docs)},
                summary["audio_hrefs"],
                title=package.title(),
            )
            log(f"wrote {len(written)} sidecar file(s) to {directory}")
    finally:
        if temporary:
            shutil.rmtree(work_dir, ignore_errors=True)

    print(format_summary(report))
    print(f"  report         {report_path}")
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
        return 3
    if verification is not None and not verification["ok"]:
        print(
            "readalign: epubcheck reported problems with the output; the lines above are its "
            f"own. See the verify section of {report_path}.",
            file=sys.stderr,
        )
        return 4
    if not report["token_match_gate"]["passed"]:
        print(
            f"readalign: token match {report['coverage']['token_match_rate']:.1%} is below "
            f"--min-token-match {args.min_token_match:.1%}. The EPUB was still written; "
            f"inspect {report_path} for unmatched regions.",
            file=sys.stderr,
        )
        return 5
    return 0


def _resolve(base: str, href: str) -> str:
    target = unquote(href.split("#", 1)[0])
    return posixpath.normpath(posixpath.join(posixpath.dirname(base), target))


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
    from .smil import SMIL_NS, is_remote_url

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
            key = href if is_remote_url(href) else _resolve(opf_path, href)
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
            smil_path = _resolve(opf_path, overlay.get("href", ""))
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
            expected_document = _resolve(opf_path, item.get("href", ""))
            for par in overlay_pars:
                pars += 1
                text = par.find(f"{{{SMIL_NS}}}text")
                audio = par.find(f"{{{SMIL_NS}}}audio")
                if text is None or not text.get("src"):
                    errors.append(f"{smil_path}: a par has no text src")
                    continue
                src = text.get("src")
                doc_path = _resolve(smil_path, src)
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
                audio_path = raw_audio_src if remote_audio else _resolve(smil_path, raw_audio_src)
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


def run_check(args) -> int:
    findings = check_epub(args.epub, probe_audio=args.probe)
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


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
