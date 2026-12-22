"""Batch discovery and resumable execution for libraries of ebooks and audiobooks."""

from __future__ import annotations

import csv
import json
import os
import re
import time
import unicodedata
from collections.abc import Callable
from dataclasses import dataclass

from .api import BuildOptions, BuildResult, build_book
from .audio import AUDIO_EXTENSIONS, natural_key
from .errors import InputError
from .fs import ensure_directory, write_text

SUPPORTED_AUDIO_EXTENSIONS = frozenset(AUDIO_EXTENSIONS)
MIN_TOKEN_OVERLAP = 0.8

_PUNCT_RE = re.compile(r"[\W_]+", flags=re.UNICODE)
_SLUG_RE = re.compile(r"[^\w.-]+", flags=re.UNICODE)


@dataclass(slots=True)
class BatchJob:
    """One ebook/audiobook pair queued for alignment."""

    book_id: str
    epub: str
    audio: str
    out: str
    report: str


def normalize_stem(name: str) -> str:
    """Normalize a file stem or folder name for matching."""
    text = unicodedata.normalize("NFKC", name).casefold()
    text = _PUNCT_RE.sub(" ", text).strip()
    return text


def make_book_id(stem: str) -> str:
    """Create a filesystem-safe identifier while preserving Unicode letters and digits."""
    cleaned = _SLUG_RE.sub("-", stem.strip()).strip("-._").lower()
    return cleaned or "book"


def _unique_id(base: str, used: set[str]) -> str:
    candidate = base
    suffix = 2
    while candidate.casefold() in used:
        candidate = f"{base}-{suffix}"
        suffix += 1
    used.add(candidate.casefold())
    return candidate


def _token_overlap(first_norm: str, second_norm: str) -> float:
    first_tokens = set(first_norm.split())
    second_tokens = set(second_norm.split())
    if not first_tokens or not second_tokens:
        return 0.0
    return len(first_tokens & second_tokens) / max(len(first_tokens), len(second_tokens))


def is_audio_file(path: str) -> bool:
    """Return True when ``path`` has a supported batch/watch audiobook extension."""
    return os.path.splitext(path)[1].lower() in SUPPORTED_AUDIO_EXTENSIONS


def pick_audio_target(folder: str) -> str | None:
    """Return the audio input path for a folder: a single file or the containing directory."""
    if not os.path.isdir(folder):
        return None
    direct_audio = sorted(
        (
            os.path.join(folder, entry)
            for entry in os.listdir(folder)
            if os.path.isfile(os.path.join(folder, entry)) and is_audio_file(entry)
        ),
        key=natural_key,
    )
    if len(direct_audio) == 1:
        return direct_audio[0]
    if len(direct_audio) > 1:
        return folder

    nested: list[str] = []
    for root, dirs, files in os.walk(folder):
        dirs[:] = sorted((name for name in dirs if not name.startswith(".")), key=natural_key)
        for name in files:
            if not name.startswith(".") and is_audio_file(name):
                nested.append(os.path.join(root, name))
    nested.sort(key=natural_key)
    if len(nested) == 1:
        return nested[0]
    if len(nested) > 1:
        parents = {os.path.dirname(item) for item in nested}
        if len(parents) == 1:
            return next(iter(parents))
        return folder
    return None


def _make_job(
    stem: str,
    epub: str,
    audio: str,
    out_dir: str,
    used_ids: set[str],
    *,
    out_override: str | None = None,
    report_override: str | None = None,
    book_id_override: str | None = None,
) -> BatchJob:
    book_id = _unique_id(make_book_id(book_id_override or stem), used_ids)
    out_path = os.path.abspath(out_override) if out_override else os.path.abspath(
        os.path.join(out_dir, f"{book_id}-readalong.epub")
    )
    report_path = os.path.abspath(report_override) if report_override else os.path.abspath(
        os.path.join(out_dir, f"{book_id}-report.json")
    )
    return BatchJob(
        book_id=book_id,
        epub=os.path.abspath(epub),
        audio=os.path.abspath(audio),
        out=out_path,
        report=report_path,
    )


def _discover_from_manifest(manifest_path: str, out_dir: str) -> list[BatchJob]:
    if not os.path.isfile(manifest_path):
        raise InputError(f"manifest file not found: {manifest_path}")
    base_dir = os.path.dirname(os.path.abspath(manifest_path))
    ext = os.path.splitext(manifest_path)[1].lower()

    if ext == ".json":
        try:
            with open(manifest_path, encoding="utf-8") as handle:
                raw = json.load(handle)
        except (json.JSONDecodeError, UnicodeDecodeError, OSError) as exc:
            raise InputError(f"failed to read JSON manifest {manifest_path}: {exc}") from exc
        if isinstance(raw, dict):
            if "jobs" in raw:
                rows = raw["jobs"]
            elif "books" in raw:
                rows = raw["books"]
            else:
                rows = None
            if not isinstance(rows, list):
                raise InputError(
                    "JSON manifest must be a list or contain a 'jobs'/'books' list: "
                    f"{manifest_path}"
                )
        elif isinstance(raw, list):
            rows = raw
        else:
            raise InputError(f"JSON manifest must contain a list of book entries: {manifest_path}")
    elif ext == ".csv":
        try:
            with open(manifest_path, encoding="utf-8", newline="") as handle:
                rows = list(csv.DictReader(handle))
        except (csv.Error, UnicodeDecodeError, OSError) as exc:
            raise InputError(f"failed to read CSV manifest {manifest_path}: {exc}") from exc
    else:
        raise InputError(f"manifest must be a .csv or .json file: {manifest_path}")

    def resolve(value: str | None) -> str | None:
        if not value:
            return None
        text = str(value).strip()
        if not text:
            return None
        return text if os.path.isabs(text) else os.path.join(base_dir, text)

    jobs: list[BatchJob] = []
    used_ids: set[str] = set()
    for index, row in enumerate(rows, start=1):
        if not isinstance(row, dict):
            raise InputError(f"manifest entry {index} is not a mapping")
        epub = resolve(row.get("epub"))
        audio = resolve(row.get("audio"))
        if not epub or not audio:
            raise InputError(f"manifest entry {index} must define both 'epub' and 'audio'")
        stem = os.path.splitext(os.path.basename(epub))[0]
        jobs.append(
            _make_job(
                stem,
                epub,
                audio,
                out_dir,
                used_ids,
                out_override=resolve(row.get("out")),
                report_override=resolve(row.get("report")),
                book_id_override=(str(row["book_id"]).strip() if row.get("book_id") else None),
            )
        )
    return jobs


def pair_stem_files(epubs: list[str], audios: list[str]) -> list[tuple[str, str, str]]:
    """Pair EPUB and audio files in the same directory by exact or normalized stem."""
    ordered_epubs = sorted(epubs, key=natural_key)
    ordered_audios = sorted(audios, key=natural_key)
    audio_by_key: dict[str, list[int]] = {}
    audio_by_norm: dict[str, list[int]] = {}
    for a_idx, audio in enumerate(ordered_audios):
        stem = os.path.splitext(os.path.basename(audio))[0]
        audio_by_key.setdefault(stem.casefold(), []).append(a_idx)
        audio_by_norm.setdefault(normalize_stem(stem), []).append(a_idx)

    matched_epubs: dict[int, int] = {}
    matched_audios: set[int] = set()
    for lookup, key_fn in (
        (audio_by_key, lambda s: s.casefold()),
        (audio_by_norm, normalize_stem),
    ):
        for e_idx, epub in enumerate(ordered_epubs):
            if e_idx in matched_epubs:
                continue
            key = key_fn(os.path.splitext(os.path.basename(epub))[0])
            for a_idx in lookup.get(key, ()):
                if a_idx not in matched_audios:
                    matched_epubs[e_idx] = a_idx
                    matched_audios.add(a_idx)
                    break

    return [
        (
            os.path.splitext(os.path.basename(ordered_epubs[e_idx]))[0],
            ordered_epubs[e_idx],
            ordered_audios[matched_epubs[e_idx]],
        )
        for e_idx in sorted(matched_epubs)
    ]


def _dir_has_epub(folder: str) -> bool:
    """Return True when ``folder`` or any non-hidden descendant contains an EPUB."""
    for _root, dirs, files in os.walk(folder):
        dirs[:] = [name for name in dirs if not name.startswith(".")]
        if any(not name.startswith(".") and name.lower().endswith(".epub") for name in files):
            return True
    return False


def resolve_folder_audio(root: str, dirs: list[str], direct_audio: list[str]) -> str | None:
    """Choose the audio target for a book folder without claiming child book folders."""
    if len(direct_audio) == 1:
        return direct_audio[0]
    if len(direct_audio) > 1:
        return root

    child_audio_dirs: list[str] = []
    for child in dirs:
        if child.startswith("."):
            continue
        child_path = os.path.join(root, child)
        if not _dir_has_epub(child_path) and pick_audio_target(child_path):
            child_audio_dirs.append(child_path)
    if len(child_audio_dirs) == 1:
        return pick_audio_target(child_audio_dirs[0])
    return None


def _discover_from_library(library_dir: str, out_dir: str) -> list[BatchJob]:
    if not os.path.isdir(library_dir):
        raise InputError(f"library directory not found: {library_dir}")

    jobs: list[BatchJob] = []
    used_ids: set[str] = set()
    for root, dirs, files in os.walk(library_dir):
        dirs[:] = sorted((name for name in dirs if not name.startswith(".")), key=natural_key)
        epubs = sorted(
            (
                os.path.join(root, name)
                for name in files
                if not name.startswith(".") and name.lower().endswith(".epub")
            ),
            key=natural_key,
        )
        if not epubs:
            continue
        direct_audio = sorted(
            (
                os.path.join(root, name)
                for name in files
                if not name.startswith(".") and is_audio_file(name)
            ),
            key=natural_key,
        )
        if len(epubs) >= 2 and direct_audio:
            flat_pairs = pair_stem_files(epubs, direct_audio)
            if flat_pairs:
                for stem, epub_path, audio_path in flat_pairs:
                    jobs.append(_make_job(stem, epub_path, audio_path, out_dir, used_ids))
                continue
            if os.path.abspath(root) == os.path.abspath(library_dir):
                continue

        audio_target = resolve_folder_audio(root, dirs, direct_audio)
        if audio_target is None:
            continue

        chosen_epub = _prefer_folder_epub(epubs, os.path.basename(root))
        if os.path.abspath(root) != os.path.abspath(library_dir):
            stem = os.path.basename(root)
        else:
            stem = os.path.splitext(os.path.basename(chosen_epub))[0]
        jobs.append(_make_job(stem, chosen_epub, audio_target, out_dir, used_ids))
    return jobs


def _prefer_folder_epub(epubs: list[str], folder_name: str) -> str:
    if len(epubs) == 1:
        return epubs[0]
    folder_norm = normalize_stem(folder_name)
    for epub in epubs:
        if normalize_stem(os.path.splitext(os.path.basename(epub))[0]) == folder_norm:
            return epub
    return epubs[0]


def _collect_ebooks(ebooks_dir: str) -> list[tuple[str, str]]:
    entries: list[tuple[str, str]] = []
    for root, dirs, files in os.walk(ebooks_dir):
        dirs.sort(key=natural_key)
        for name in sorted(files, key=natural_key):
            if name.lower().endswith(".epub"):
                stem = os.path.splitext(name)[0]
                entries.append((stem, os.path.join(root, name)))
    return entries


def _collect_audiobooks(audiobooks_dir: str) -> list[tuple[str, str]]:
    entries: list[tuple[str, str]] = []
    for name in sorted(os.listdir(audiobooks_dir), key=natural_key):
        full = os.path.join(audiobooks_dir, name)
        if os.path.isfile(full) and is_audio_file(name):
            entries.append((os.path.splitext(name)[0], full))
        elif os.path.isdir(full):
            target = pick_audio_target(full)
            if target is not None:
                entries.append((name, target))
    return entries


def _discover_from_separate_dirs(
    ebooks_dir: str, audiobooks_dir: str, out_dir: str
) -> list[BatchJob]:
    if not os.path.isdir(ebooks_dir):
        raise InputError(f"ebooks directory not found: {ebooks_dir}")
    if not os.path.isdir(audiobooks_dir):
        raise InputError(f"audiobooks directory not found: {audiobooks_dir}")

    ebooks = _collect_ebooks(ebooks_dir)
    audios = _collect_audiobooks(audiobooks_dir)
    matched_epub_indices: set[int] = set()
    matched_audio_indices: set[int] = set()
    pairs: list[tuple[str, str, str]] = []

    audio_by_norm: dict[str, list[int]] = {}
    audio_norms: list[str] = []
    for idx, (stem, _path) in enumerate(audios):
        norm = normalize_stem(stem)
        audio_norms.append(norm)
        audio_by_norm.setdefault(norm, []).append(idx)

    # Pass 1: exact normalized stem matches.
    ebook_norms: list[str] = []
    for e_idx, (e_stem, e_path) in enumerate(ebooks):
        e_norm = normalize_stem(e_stem)
        ebook_norms.append(e_norm)
        candidates = [
            a_idx for a_idx in audio_by_norm.get(e_norm, ()) if a_idx not in matched_audio_indices
        ]
        if candidates:
            a_idx = candidates[0]
            matched_epub_indices.add(e_idx)
            matched_audio_indices.add(a_idx)
            pairs.append((e_stem, e_path, audios[a_idx][1]))

    # Pass 2: token overlap >= MIN_TOKEN_OVERLAP, highest score first.
    scored: list[tuple[float, int, int]] = []
    for e_idx, e_norm in enumerate(ebook_norms):
        if e_idx in matched_epub_indices:
            continue
        for a_idx, a_norm in enumerate(audio_norms):
            if a_idx in matched_audio_indices:
                continue
            score = _token_overlap(e_norm, a_norm)
            if score >= MIN_TOKEN_OVERLAP:
                scored.append((score, e_idx, a_idx))
    scored.sort(key=lambda item: (-item[0], item[1], item[2]))
    for _score, e_idx, a_idx in scored:
        if e_idx in matched_epub_indices or a_idx in matched_audio_indices:
            continue
        matched_epub_indices.add(e_idx)
        matched_audio_indices.add(a_idx)
        pairs.append((ebooks[e_idx][0], ebooks[e_idx][1], audios[a_idx][1]))

    jobs: list[BatchJob] = []
    used_ids: set[str] = set()
    for stem, epub, audio in pairs:
        jobs.append(_make_job(stem, epub, audio, out_dir, used_ids))
    return jobs


def discover_pairs(
    *,
    ebooks_dir: str | None = None,
    audiobooks_dir: str | None = None,
    library_dir: str | None = None,
    manifest_path: str | None = None,
    out_dir: str,
) -> list[BatchJob]:
    """Discover ebook/audiobook pairs from a library root, separate folders, or a manifest."""
    has_separate = ebooks_dir is not None or audiobooks_dir is not None
    selected = sum(bool(flag) for flag in (manifest_path is not None, library_dir is not None,
                                           has_separate))
    if selected != 1:
        raise InputError(
            "specify exactly one discovery source: manifest_path, library_dir, "
            "or both ebooks_dir and audiobooks_dir"
        )
    if manifest_path is not None:
        return _discover_from_manifest(manifest_path, out_dir)
    if library_dir is not None:
        return _discover_from_library(library_dir, out_dir)
    if not ebooks_dir or not audiobooks_dir:
        raise InputError("both ebooks_dir and audiobooks_dir are required together")
    return _discover_from_separate_dirs(ebooks_dir, audiobooks_dir, out_dir)


def invoke_build(
    job: BatchJob,
    build_fn: Callable[[BatchJob], object] | None,
    *,
    log: Callable[..., object] | None = print,
) -> tuple[bool, int, str | None]:
    """Run one job via ``build_fn`` or the public Python API and normalize the result."""
    if build_fn is None:
        result = build_book(
            BuildOptions(epub=job.epub, audio=job.audio, out=job.out, report=job.report),
            log=log,
        )
    else:
        result = build_fn(job)

    if isinstance(result, BuildResult):
        return result.ok, result.exit_code, None if result.ok else f"exit code {result.exit_code}"
    if isinstance(result, dict):
        code = int(result.get("exit_code", 0 if result.get("ok", True) else 1))
        ok = bool(result.get("ok", code == 0))
        error = result.get("error")
        return ok, code, str(error) if error else (None if ok else f"exit code {code}")
    if isinstance(result, int):
        return result == 0, result, None if result == 0 else f"exit code {result}"
    return True, 0, None


def format_batch_summary(summary: dict) -> str:
    """Format a compact fixed-width summary table for a completed batch run."""
    lines = [
        f"{'BOOK':<28} {'STATUS':<9} {'CODE':>4} {'TIME':>7}  DETAIL",
        "-" * 74,
    ]
    for entry in summary.get("jobs", []):
        book_id = str(entry.get("book_id", ""))[:28]
        status = str(entry.get("status", ""))
        code = entry.get("exit_code")
        code_text = "-" if code is None else str(code)
        elapsed = f"{float(entry.get('elapsed_seconds', 0.0)):.1f}s"
        detail = entry.get("error") or entry.get("reason") or entry.get("out", "")
        lines.append(f"{book_id:<28} {status:<9} {code_text:>4} {elapsed:>7}  {detail}")
    lines.append("-" * 74)
    lines.append(
        f"total={summary.get('total', 0)} ok={summary.get('succeeded', 0)} "
        f"skipped={summary.get('skipped', 0)} failed={summary.get('failed', 0)} "
        f"elapsed={float(summary.get('elapsed_seconds', 0.0)):.1f}s"
    )
    return "\n".join(lines)


def run_batch(
    jobs: list[BatchJob],
    *,
    resume: bool = True,
    fail_fast: bool = False,
    build_fn: Callable[[BatchJob], object] | None = None,
    summary_path: str | None = None,
    log: Callable[..., object] | None = print,
) -> dict:
    """Execute batch jobs with resume support, error isolation, and JSON summary output."""
    started = time.monotonic()
    records: list[dict] = []
    succeeded = 0
    skipped = 0
    failed = 0

    for job in jobs:
        if resume and os.path.isfile(job.out):
            skipped += 1
            records.append(
                {
                    "book_id": job.book_id,
                    "epub": job.epub,
                    "audio": job.audio,
                    "out": job.out,
                    "report": job.report,
                    "status": "skipped",
                    "exit_code": 0,
                    "elapsed_seconds": 0.0,
                    "reason": "output already exists",
                }
            )
            continue

        ensure_directory(os.path.dirname(job.out), "output directory")
        ensure_directory(os.path.dirname(job.report), "report directory")
        job_started = time.monotonic()
        try:
            ok, code, error = invoke_build(job, build_fn, log=log)
        except Exception as exc:
            ok, code, error = False, 1, str(exc) or exc.__class__.__name__
        elapsed = round(time.monotonic() - job_started, 3)

        if ok:
            succeeded += 1
            status = "ok"
        else:
            failed += 1
            status = "failed"
        record: dict = {
            "book_id": job.book_id,
            "epub": job.epub,
            "audio": job.audio,
            "out": job.out,
            "report": job.report,
            "status": status,
            "exit_code": code,
            "elapsed_seconds": elapsed,
        }
        if error:
            record["error"] = error
        records.append(record)
        if not ok and fail_fast:
            break

    resolved_summary = (
        os.path.abspath(summary_path)
        if summary_path is not None
        else (
            os.path.abspath(os.path.join(os.path.dirname(jobs[0].out), "batch-summary.json"))
            if jobs
            else None
        )
    )
    summary = {
        "generated": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "total": len(jobs),
        "processed": len(records),
        "succeeded": succeeded,
        "skipped": skipped,
        "failed": failed,
        "elapsed_seconds": round(time.monotonic() - started, 3),
        "summary_path": resolved_summary,
        "jobs": records,
    }
    if resolved_summary is not None:
        ensure_directory(os.path.dirname(resolved_summary), "summary directory")
        write_text(resolved_summary, json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    if log is not None:
        log(format_batch_summary(summary))
    return summary
