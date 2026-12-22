"""Watch-folder runner that detects paired EPUB and audio arrivals and builds Read-Along EPUBs."""

from __future__ import annotations

import hashlib
import json
import os
import time
from collections.abc import Callable
from contextlib import suppress
from dataclasses import dataclass

from .audio import natural_key
from .batch import (
    BatchJob,
    _prefer_folder_epub,
    invoke_build,
    is_audio_file,
    make_book_id,
    pair_stem_files,
    resolve_folder_audio,
)
from .errors import InputError
from .fs import ensure_directory, write_text

STATE_VERSION = 1
DEFAULT_STATE_NAME = ".readalign-watch-state.json"


@dataclass(slots=True)
class _Candidate:
    job: BatchJob
    files: list[str]
    fingerprint: str
    latest_mtime: float


def _load_state(path: str, *, log: Callable[..., object] | None = None) -> dict:
    if not os.path.isfile(path):
        return {"version": STATE_VERSION, "processed": {}}
    try:
        with open(path, encoding="utf-8") as handle:
            data = json.load(handle)
    except (json.JSONDecodeError, UnicodeDecodeError, OSError) as exc:
        if log is not None:
            log(f"watch: warning: ignoring corrupt state file {path}: {exc}")
        return {"version": STATE_VERSION, "processed": {}}
    if not isinstance(data, dict) or not isinstance(data.get("processed"), dict):
        if log is not None:
            log(f"watch: warning: resetting invalid state file {path}")
        return {"version": STATE_VERSION, "processed": {}}
    return data


def _save_state(path: str, state: dict) -> None:
    ensure_directory(os.path.dirname(os.path.abspath(path)), "watch state directory")
    write_text(path, json.dumps(state, ensure_ascii=False, indent=2) + "\n")


def _files_for_target(epub: str, audio_target: str) -> list[str]:
    paths = [epub]
    if os.path.isfile(audio_target):
        paths.append(audio_target)
    elif os.path.isdir(audio_target):
        for root, dirs, files in os.walk(audio_target):
            dirs[:] = sorted(name for name in dirs if not name.startswith("."))
            for name in files:
                if not name.startswith(".") and is_audio_file(name):
                    paths.append(os.path.join(root, name))
    return sorted(paths)


def _fingerprint(base_dir: str, files: list[str]) -> tuple[str, float]:
    digest = hashlib.sha256()
    latest_mtime = 0.0
    for path in files:
        stat = os.stat(path)
        rel = os.path.relpath(path, base_dir).replace("\\", "/")
        digest.update(f"{rel}|{stat.st_size}|{stat.st_mtime_ns}\n".encode())
        latest_mtime = max(latest_mtime, stat.st_mtime)
    return digest.hexdigest(), latest_mtime


def _scan_candidates(in_dir: str, out_dir: str) -> list[_Candidate]:
    in_root = os.path.abspath(in_dir)
    flat_epubs: list[str] = []
    flat_audios: list[str] = []
    candidates: list[_Candidate] = []
    used_ids: set[str] = set()

    def build_candidate(stem: str, epub: str, audio: str) -> _Candidate:
        book_id = make_book_id(stem)
        candidate_id = book_id
        suffix = 2
        while candidate_id.casefold() in used_ids:
            candidate_id = f"{book_id}-{suffix}"
            suffix += 1
        used_ids.add(candidate_id.casefold())
        files = _files_for_target(epub, audio)
        fp, latest_mtime = _fingerprint(in_dir, files)
        out_path = os.path.abspath(os.path.join(out_dir, f"{candidate_id}-readalong.epub"))
        report_path = os.path.abspath(os.path.join(out_dir, f"{candidate_id}-report.json"))
        job = BatchJob(
            book_id=candidate_id,
            epub=os.path.abspath(epub),
            audio=os.path.abspath(audio),
            out=out_path,
            report=report_path,
        )
        return _Candidate(job=job, files=files, fingerprint=fp, latest_mtime=latest_mtime)

    for root, dirs, files in os.walk(in_dir):
        dirs[:] = sorted((name for name in dirs if not name.startswith(".")), key=natural_key)
        visible_files = sorted(
            (name for name in files if not name.startswith(".")),
            key=natural_key,
        )
        if os.path.abspath(root) == in_root:
            for name in visible_files:
                full = os.path.join(root, name)
                if name.lower().endswith(".epub"):
                    flat_epubs.append(full)
                elif is_audio_file(name):
                    flat_audios.append(full)
            continue

        sub_epubs = [
            os.path.join(root, name) for name in visible_files if name.lower().endswith(".epub")
        ]
        if not sub_epubs:
            continue
        direct_audio = [os.path.join(root, name) for name in visible_files if is_audio_file(name)]
        if len(sub_epubs) >= 2 and direct_audio:
            flat_pairs = pair_stem_files(sub_epubs, direct_audio)
            if flat_pairs:
                for stem, epub_path, audio_path in flat_pairs:
                    candidates.append(build_candidate(stem, epub_path, audio_path))
                continue

        audio_target = resolve_folder_audio(root, dirs, direct_audio)
        if audio_target is None:
            continue
        chosen_epub = _prefer_folder_epub(sub_epubs, os.path.basename(root))
        candidates.append(build_candidate(os.path.basename(root), chosen_epub, audio_target))

    for stem, epub, audio in pair_stem_files(flat_epubs, flat_audios):
        candidates.append(build_candidate(stem, epub, audio))

    return candidates


def _is_settled(
    candidate: _Candidate,
    seen: dict[str, tuple[str, float]],
    settle_seconds: float,
    *,
    now_mono: float,
    now_wall: float,
    once: bool,
) -> bool:
    if settle_seconds <= 0:
        return True
    key = candidate.job.book_id
    prev = seen.get(key)
    if prev is None or prev[0] != candidate.fingerprint:
        seen[key] = (candidate.fingerprint, now_mono)
        return once and (now_wall - candidate.latest_mtime >= settle_seconds)
    return (now_mono - prev[1]) >= settle_seconds


def run_watch(
    in_dir: str,
    out_dir: str,
    *,
    poll_seconds: float = 5.0,
    settle_seconds: float = 3.0,
    once: bool = False,
    build_fn: Callable[[BatchJob], object] | None = None,
    state_path: str | None = None,
    log: Callable[..., object] | None = print,
) -> dict:
    """Poll ``in_dir`` for settled EPUB + audio pairs and build them into ``out_dir``."""
    if not os.path.isdir(in_dir):
        raise InputError(f"watch input directory not found: {in_dir}")
    if poll_seconds <= 0:
        raise InputError("poll_seconds must be positive")
    if settle_seconds < 0:
        raise InputError("settle_seconds must be non-negative")

    ensure_directory(out_dir, "output directory")
    resolved_state = (
        os.path.abspath(state_path)
        if state_path is not None
        else os.path.abspath(os.path.join(out_dir, DEFAULT_STATE_NAME))
    )
    def emit(message: str) -> None:
        if log is not None:
            log(message)

    state = _load_state(resolved_state, log=emit)
    processed_map: dict = state["processed"]
    seen: dict[str, tuple[str, float]] = {}

    processed: list[str] = []
    skipped: list[str] = []
    failed: list[dict] = []
    pending: list[str] = []

    with suppress(KeyboardInterrupt):
        while True:
            pending = []
            candidates = _scan_candidates(in_dir, out_dir)
            now_mono = time.monotonic()
            now_wall = time.time()

            for candidate in candidates:
                book_id = candidate.job.book_id
                existing = processed_map.get(book_id)
                if isinstance(existing, dict) and existing.get("fingerprint") == (
                    candidate.fingerprint
                ):
                    if once:
                        skipped.append(book_id)
                    continue

                if not _is_settled(
                    candidate,
                    seen,
                    settle_seconds,
                    now_mono=now_mono,
                    now_wall=now_wall,
                    once=once,
                ):
                    pending.append(book_id)
                    continue

                emit(f"watch: building {book_id}")
                try:
                    ok, code, error = invoke_build(candidate.job, build_fn, log=log)
                except Exception as exc:
                    ok, code, error = False, 1, str(exc) or exc.__class__.__name__

                timestamp = time.strftime("%Y-%m-%dT%H:%M:%S%z")
                if ok:
                    processed.append(book_id)
                    processed_map[book_id] = {
                        "fingerprint": candidate.fingerprint,
                        "out": candidate.job.out,
                        "report": candidate.job.report,
                        "status": "ok",
                        "exit_code": code,
                        "timestamp": timestamp,
                    }
                    _save_state(resolved_state, state)
                    seen.pop(book_id, None)
                    emit(f"watch: built {candidate.job.out}")
                else:
                    entry = {
                        "book_id": book_id,
                        "exit_code": code,
                        "error": error or f"exit code {code}",
                    }
                    failed.append(entry)
                    processed_map[book_id] = {
                        "fingerprint": candidate.fingerprint,
                        "out": candidate.job.out,
                        "report": candidate.job.report,
                        "status": "failed",
                        "exit_code": code,
                        "error": entry["error"],
                        "timestamp": timestamp,
                    }
                    _save_state(resolved_state, state)
                    seen.pop(book_id, None)
                    emit(f"watch: failed {book_id}: {entry['error']}")

            if once:
                break
            time.sleep(poll_seconds)

    return {
        "in_dir": os.path.abspath(in_dir),
        "out_dir": os.path.abspath(out_dir),
        "state_path": resolved_state,
        "processed": processed,
        "skipped": skipped,
        "failed": failed,
        "pending": pending,
        "ok": len(failed) == 0,
    }
