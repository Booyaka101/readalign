"""Zero-dependency local Studio Web Workbench and Range-capable proof report server.

Serves a self-contained Booyaka Instrument (Warm Stone / Matte Carbon + Signal Terracotta)
workbench strictly on loopback (``127.0.0.1``) with CSRF token protection, streaming binary
uploads, background job execution, and full HTTP ``206 Partial Content`` byte-range support so
HTML5 ``<audio>`` seeking works on every OS and browser.
"""

from __future__ import annotations

import contextlib
import hmac
import html
import json
import mimetypes
import os
import re
import secrets
import shutil
import tempfile
import threading
import time
import webbrowser
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, quote, unquote, urlparse
from urllib.request import url2pathname

from . import __version__
from .api import BuildOptions, ProofOptions, build_book, proof_book
from .audio import AUDIO_EXTENSIONS, DRM_EXTENSIONS, natural_key
from .doctor import diagnose_environment, format_doctor_report
from .errors import InputError, ReadAlignError
from .fs import atomic_output, ensure_directory, is_within

DEFAULT_HOST = "127.0.0.1"
DEFAULT_STUDIO_PORT = 8780
DEFAULT_MAX_UPLOAD_BYTES = 4 * 1024 * 1024 * 1024  # 4 GiB

_CHUNK_SIZE = 65536
_MAX_JSON_BODY_BYTES = 256 * 1024
_LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}
_SESSION_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_JOB_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_SAFE_NAME_RE = re.compile(r'[<>:"/\\|?*\x00-\x1f]+')
_AUDIO_SRC_RE = re.compile(
    r'(<audio\b[^>]*?\bsrc=")([^"]*)(")',
    re.IGNORECASE,
)
_DATA_SCRIPT_RE = re.compile(
    r'(<script\s+id="readalign-data"\s+type="application/json">)(.*?)(</script>)',
    re.IGNORECASE | re.DOTALL,
)

_CONTENT_TYPES: dict[str, str] = {
    ".html": "text/html; charset=utf-8",
    ".htm": "text/html; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".md": "text/markdown; charset=utf-8",
    ".csv": "text/csv; charset=utf-8",
    ".txt": "text/plain; charset=utf-8",
    ".vtt": "text/vtt; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".epub": "application/epub+zip",
    ".mp3": "audio/mpeg",
    ".m4a": "audio/mp4",
    ".m4b": "audio/mp4",
    ".mp4": "audio/mp4",
    ".aac": "audio/aac",
    ".opus": "audio/ogg",
    ".ogg": "audio/ogg",
    ".oga": "audio/ogg",
    ".wav": "audio/wav",
    ".flac": "audio/flac",
    ".aiff": "audio/aiff",
    ".aif": "audio/aiff",
    ".wma": "audio/x-ms-wma",
}

_DISCONNECT_ERRORS = (BrokenPipeError, ConnectionResetError, ConnectionAbortedError)


class _InvalidRangeError(Exception):
    """Raised when an HTTP Range header cannot be satisfied for the target file."""


def _format_size(num_bytes: int) -> str:
    if num_bytes < 1024:
        unit = "byte" if num_bytes == 1 else "bytes"
        return f"{num_bytes} {unit}"
    if num_bytes < 1024 * 1024:
        return f"{num_bytes / 1024:.1f} KB"
    if num_bytes < 1024 * 1024 * 1024:
        return f"{num_bytes / (1024 * 1024):.1f} MB"
    return f"{num_bytes / (1024 * 1024 * 1024):.2f} GB"


def _validate_loopback_host(host: str) -> str:
    cleaned = (host or DEFAULT_HOST).strip()
    if cleaned not in _LOOPBACK_HOSTS:
        raise ValueError(
            f"readalign web server only binds to loopback addresses (got '{cleaned}')"
        )
    return cleaned


def _guess_content_type(path: str) -> str:
    ext = os.path.splitext(path)[1].lower()
    if ext in _CONTENT_TYPES:
        return _CONTENT_TYPES[ext]
    guessed, _ = mimetypes.guess_type(path)
    return guessed or "application/octet-stream"


def _json_for_script(payload: object) -> str:
    return (
        json.dumps(payload, ensure_ascii=False)
        .replace("&", "\\u0026")
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


def _resolve_safe_path(root: str, raw_rel_path: str) -> str | None:
    """Resolve a URL relative path safely inside ``root``, or return None if unsafe."""
    decoded = unquote(raw_rel_path)
    if "\x00" in decoded:
        return None
    normalized = decoded.replace("\\", "/").lstrip("/")
    if not normalized:
        return None
    parts = [part for part in normalized.split("/") if part and part != "."]
    if not parts:
        return None
    for part in parts:
        if part == ".." or ":" in part:
            return None
    real_root = os.path.realpath(root)
    candidate = os.path.realpath(os.path.join(real_root, *parts))
    if not is_within(candidate, real_root):
        return None
    return candidate


def _sanitize_upload_filename(raw_name: str) -> str:
    base = os.path.basename(unquote(raw_name).replace("\\", "/")).strip()
    cleaned = _SAFE_NAME_RE.sub("_", base).strip(". ")
    return cleaned


def parse_byte_range(range_header: str, file_size: int) -> tuple[int, int] | None:
    """Parse a single HTTP ``Range: bytes=...`` header into inclusive ``(start, end)``.

    Returns ``None`` if the header is absent or does not specify ``bytes=``.
    Raises :class:`_InvalidRangeError` when the range cannot be satisfied.
    """
    value = (range_header or "").strip()
    if not value:
        return None
    if not value.lower().startswith("bytes="):
        return None
    spec = value[6:].strip()
    if not spec or "," in spec:
        raise _InvalidRangeError("multi-range or empty byte range not supported")
    if "-" not in spec:
        raise _InvalidRangeError("missing hyphen in byte range")
    if file_size <= 0:
        raise _InvalidRangeError("cannot satisfy range on empty file")

    start_text, end_text = spec.split("-", 1)
    start_text = start_text.strip()
    end_text = end_text.strip()
    try:
        if not start_text:
            suffix = int(end_text)
            if suffix <= 0:
                raise _InvalidRangeError("suffix byte length must be positive")
            start = max(0, file_size - suffix)
            end = file_size - 1
            return start, end
        start = int(start_text)
        if start < 0 or start >= file_size:
            raise _InvalidRangeError("range start out of bounds")
        if not end_text:
            return start, file_size - 1
        end = int(end_text)
        if end < start:
            raise _InvalidRangeError("range end precedes start")
        return start, min(end, file_size - 1)
    except ValueError as exc:
        raise _InvalidRangeError("non-integer byte range") from exc


def _normalize_roots(roots: Sequence[str]) -> list[str]:
    normalized: list[str] = []
    seen: set[str] = set()
    for raw in roots:
        if not raw:
            continue
        abs_path = os.path.abspath(raw)
        target = os.path.dirname(abs_path) if os.path.isfile(abs_path) else abs_path
        real_target = os.path.realpath(target)
        key = os.path.normcase(real_target)
        if key not in seen:
            seen.add(key)
            normalized.append(real_target)
    return normalized


def _file_uri_to_path(uri: str) -> str | None:
    parsed = urlparse(uri)
    if parsed.scheme.lower() != "file":
        return None
    raw = parsed.path or ""
    if parsed.netloc and parsed.netloc.lower() != "localhost":
        raw = f"//{parsed.netloc}{raw}"
    try:
        return os.path.abspath(url2pathname(raw))
    except OSError:
        return None


def _map_audio_uri_for_server(
    uri: str,
    *,
    html_dir: str,
    extra_roots: Sequence[str],
    media_prefix: str,
) -> str:
    cleaned = (uri or "").strip()
    if not cleaned:
        return uri
    lowered = cleaned.lower()
    if lowered.startswith(("http://", "https://", "/")):
        return cleaned

    resolved: str | None = None
    is_file_uri = lowered.startswith("file:")
    if is_file_uri:
        resolved = _file_uri_to_path(cleaned)
    else:
        rel_path = unquote(cleaned)
        resolved = os.path.abspath(os.path.join(html_dir, rel_path))

    if not resolved:
        return cleaned

    if is_within(resolved, html_dir) and os.path.isfile(resolved):
        if is_file_uri:
            rel = Path(os.path.relpath(resolved, html_dir)).as_posix()
            return quote(rel, safe="/")
        return cleaned

    for idx, root in enumerate(extra_roots):
        if is_within(resolved, root) and os.path.isfile(resolved):
            rel = Path(os.path.relpath(resolved, root)).as_posix()
            return f"{media_prefix}/{idx}/{quote(rel, safe='/')}"

    return cleaned


def _rewrite_proof_html_audio(
    html_text: str,
    *,
    html_dir: str,
    extra_roots: Sequence[str],
    media_prefix: str,
) -> str:
    """Rewrite local/file:// audio URIs inside ``proof.html`` to server-scoped ``/media`` URLs."""
    if not extra_roots and "file:" not in html_text.lower():
        return html_text

    def _replace_audio_src(match: re.Match[str]) -> str:
        raw_uri = html.unescape(match.group(2))
        mapped = _map_audio_uri_for_server(
            raw_uri, html_dir=html_dir, extra_roots=extra_roots, media_prefix=media_prefix
        )
        return f"{match.group(1)}{html.escape(mapped, quote=True)}{match.group(3)}"

    updated = _AUDIO_SRC_RE.sub(_replace_audio_src, html_text)

    def _replace_data_script(match: re.Match[str]) -> str:
        try:
            payload = json.loads(match.group(2))
        except (ValueError, TypeError):
            return match.group(0)
        if isinstance(payload, dict) and isinstance(payload.get("tracks"), list):
            changed = False
            for track in payload["tracks"]:
                if isinstance(track, dict) and isinstance(track.get("uri"), str):
                    mapped = _map_audio_uri_for_server(
                        track["uri"],
                        html_dir=html_dir,
                        extra_roots=extra_roots,
                        media_prefix=media_prefix,
                    )
                    if mapped != track["uri"]:
                        track["uri"] = mapped
                        changed = True
            if changed:
                return f"{match.group(1)}{_json_for_script(payload)}{match.group(3)}"
        return match.group(0)

    return _DATA_SCRIPT_RE.sub(_replace_data_script, updated, count=1)


class RangeFileMixin:
    """Reusable HTTP ``206 Partial Content`` and security-header mixin for HTTP handlers."""

    def _send_security_headers(self) -> None:
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "same-origin")
        self.send_header("X-Frame-Options", "SAMEORIGIN")

    def send_bytes(
        self,
        body: bytes,
        content_type: str,
        *,
        status: int = HTTPStatus.OK,
        extra_headers: dict[str, str] | None = None,
        head_only: bool = False,
    ) -> None:
        try:
            self.send_response(int(status))
            self._send_security_headers()
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            if extra_headers:
                for key, value in extra_headers.items():
                    self.send_header(key, value)
            self.end_headers()
            if not head_only and body:
                self.wfile.write(body)
        except _DISCONNECT_ERRORS:
            return

    def send_json(self, payload: Any, *, status: int = HTTPStatus.OK) -> None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_bytes(
            data,
            "application/json; charset=utf-8",
            status=status,
            extra_headers={"Cache-Control": "no-store"},
        )

    def send_text_error(self, status: int, message: str) -> None:
        self.send_bytes(
            (message + "\n").encode("utf-8"),
            "text/plain; charset=utf-8",
            status=status,
            extra_headers={"Cache-Control": "no-store"},
        )

    def send_file_with_range(
        self,
        file_path: str,
        *,
        head_only: bool = False,
        download_name: str | None = None,
    ) -> None:
        if not os.path.isfile(file_path):
            self.send_text_error(HTTPStatus.NOT_FOUND, "File not found")
            return
        try:
            file_size = os.path.getsize(file_path)
        except OSError:
            self.send_text_error(HTTPStatus.NOT_FOUND, "File unavailable")
            return

        content_type = _guess_content_type(file_path)
        range_header = self.headers.get("Range")
        byte_range: tuple[int, int] | None = None
        if range_header:
            try:
                byte_range = parse_byte_range(range_header, file_size)
            except _InvalidRangeError:
                try:
                    self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                    self._send_security_headers()
                    self.send_header("Accept-Ranges", "bytes")
                    self.send_header("Content-Range", f"bytes */{file_size}")
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                except _DISCONNECT_ERRORS:
                    return
                return

        if byte_range is not None:
            start, end = byte_range
            length = end - start + 1
            status = HTTPStatus.PARTIAL_CONTENT
        else:
            start = 0
            length = file_size
            status = HTTPStatus.OK

        try:
            with open(file_path, "rb") as handle:
                if start:
                    handle.seek(start)
                self.send_response(int(status))
                self._send_security_headers()
                self.send_header("Content-Type", content_type)
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("Cache-Control", "no-cache")
                if byte_range is not None:
                    self.send_header("Content-Range", f"bytes {start}-{end}/{file_size}")
                self.send_header("Content-Length", str(length))
                if download_name:
                    safe_dl = _sanitize_upload_filename(download_name) or "download"
                    self.send_header(
                        "Content-Disposition",
                        f'attachment; filename="{safe_dl}"',
                    )
                self.end_headers()
                if head_only or length == 0:
                    return
                remaining = length
                while remaining > 0:
                    chunk = handle.read(min(_CHUNK_SIZE, remaining))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    remaining -= len(chunk)
        except _DISCONNECT_ERRORS:
            return
        except OSError:
            return


def _bind_with_fallback(factory: Callable[[tuple[str, int]], Any], *, host: str, port: int) -> Any:
    safe_host = _validate_loopback_host(host)
    if port < 0 or port > 65535:
        raise ValueError(f"port must be between 0 and 65535 (got {port})")
    try:
        return factory((safe_host, port))
    except OSError:
        if port == 0:
            raise
        return factory((safe_host, 0))


# ---------------------------------------------------------------------------
# Standalone Range-capable Proof Report Viewer
# ---------------------------------------------------------------------------


class _ProofReportHandler(RangeFileMixin, BaseHTTPRequestHandler):
    server: ProofReportServer

    def log_message(self, format: str, *args: object) -> None:
        return

    def do_HEAD(self) -> None:
        self._handle_get(head_only=True)

    def do_GET(self) -> None:
        self._handle_get(head_only=False)

    def _handle_get(self, *, head_only: bool) -> None:
        parsed = urlparse(self.path)
        req_path = parsed.path or "/"
        query = parse_qs(parsed.query)
        download = query.get("download", ["0"])[0] == "1"

        if req_path == "/":
            target = f"/{quote(self.server.html_name)}"
            self.send_response(HTTPStatus.FOUND)
            self._send_security_headers()
            self.send_header("Location", target)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return

        if req_path.startswith("/media/"):
            parts = req_path[len("/media/") :].split("/", 1)
            if len(parts) != 2 or not parts[0].isdigit():
                self.send_text_error(HTTPStatus.NOT_FOUND, "Media file not found")
                return
            root_idx = int(parts[0])
            if not (0 <= root_idx < len(self.server.extra_roots)):
                self.send_text_error(HTTPStatus.NOT_FOUND, "Media root not found")
                return
            resolved = _resolve_safe_path(self.server.extra_roots[root_idx], parts[1])
            if resolved is None:
                self.send_text_error(HTTPStatus.FORBIDDEN, "Path outside allowed media root")
                return
            self.send_file_with_range(
                resolved,
                head_only=head_only,
                download_name=os.path.basename(resolved) if download else None,
            )
            return

        rel = req_path.lstrip("/")
        resolved = _resolve_safe_path(self.server.html_dir, rel)
        if resolved is None:
            self.send_text_error(HTTPStatus.FORBIDDEN, "Path outside report directory")
            return

        if (
            os.path.normcase(resolved) == os.path.normcase(self.server.html_path)
            and not download
        ):
            try:
                with open(self.server.html_path, encoding="utf-8") as handle:
                    content = handle.read()
            except OSError:
                self.send_text_error(HTTPStatus.NOT_FOUND, "Proof report not found")
                return
            rewritten = _rewrite_proof_html_audio(
                content,
                html_dir=self.server.html_dir,
                extra_roots=self.server.extra_roots,
                media_prefix="/media",
            )
            self.send_bytes(
                rewritten.encode("utf-8"),
                "text/html; charset=utf-8",
                extra_headers={"Cache-Control": "no-cache"},
                head_only=head_only,
            )
            return

        self.send_file_with_range(
            resolved,
            head_only=head_only,
            download_name=os.path.basename(resolved) if download else None,
        )


class ProofReportServer(ThreadingHTTPServer):
    """Loopback ``ThreadingHTTPServer`` serving a proof report and its audio with Range support."""

    daemon_threads = True
    allow_reuse_address = os.name != "nt"

    def __init__(
        self,
        server_address: tuple[str, int],
        handler_cls: type[BaseHTTPRequestHandler],
        *,
        html_path: str,
        extra_roots: Sequence[str] = (),
    ) -> None:
        self.html_path = os.path.realpath(html_path)
        self.html_dir = os.path.dirname(self.html_path)
        self.html_name = os.path.basename(self.html_path)
        self.extra_roots = _normalize_roots(extra_roots)
        super().__init__(server_address, handler_cls)

    @property
    def bound_host(self) -> str:
        return str(self.server_address[0])

    @property
    def bound_port(self) -> int:
        return int(self.server_address[1])

    @property
    def url(self) -> str:
        return f"http://{self.bound_host}:{self.bound_port}/{quote(self.html_name)}"


def create_proof_server(
    html_path: str,
    *,
    extra_roots: Sequence[str] = (),
    host: str = DEFAULT_HOST,
    port: int = 0,
) -> ProofReportServer:
    """Create a Range-capable localhost server for an existing ``proof.html`` file."""
    resolved = os.path.abspath(html_path)
    if not os.path.isfile(resolved):
        raise InputError(f"proof report not found: {html_path}")
    return _bind_with_fallback(
        lambda addr: ProofReportServer(
            addr,
            _ProofReportHandler,
            html_path=resolved,
            extra_roots=extra_roots,
        ),
        host=host,
        port=port,
    )


def serve_proof_report(
    html_path: str,
    *,
    extra_roots: Sequence[str] = (),
    host: str = DEFAULT_HOST,
    port: int = 0,
    open_browser: bool = True,
    log: Callable[..., object] = print,
    block: bool = True,
) -> str | ProofReportServer:
    """Serve ``proof.html`` over a Range-capable localhost HTTP server.

    When ``block=True`` (default for CLI ``--open``), blocks until ``KeyboardInterrupt`` and
    returns the served URL. When ``block=False``, starts a background daemon thread and returns
    the running :class:`ProofReportServer` instance.
    """
    server = create_proof_server(
        html_path,
        extra_roots=extra_roots,
        host=host,
        port=port,
    )
    url = server.url
    log(f"serving proof report at {url} (press Ctrl+C to stop)")
    if open_browser:
        with contextlib.suppress(Exception):
            webbrowser.open(url)
    if not block:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        return server
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return url


# ---------------------------------------------------------------------------
# Studio Web Workbench (Job Manager + HTTP Server)
# ---------------------------------------------------------------------------


@dataclass
class StudioJob:
    """State and outputs of one Studio build or proof run."""

    job_id: str
    mode: str
    input_mode: str
    epub_path: str
    audio_path: str
    out_dir: str
    media_roots: list[str]
    options: dict[str, Any]
    status: str = "queued"
    created_at: float = field(default_factory=time.time)
    started_at: float | None = None
    finished_at: float | None = None
    exit_code: int | None = None
    error: str | None = None
    warning: str | None = None
    logs: list[str] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)
    artifacts: list[dict[str, Any]] = field(default_factory=list)
    proof_url: str | None = None

    def to_dict(self, *, log_since: int = 0) -> dict[str, Any]:
        now = time.time()
        if self.started_at is None:
            elapsed = 0.0
        elif self.finished_at is not None:
            elapsed = max(0.0, self.finished_at - self.started_at)
        else:
            elapsed = max(0.0, now - self.started_at)
        start_idx = max(0, min(log_since, len(self.logs)))
        return {
            "id": self.job_id,
            "mode": self.mode,
            "input_mode": self.input_mode,
            "status": self.status,
            "created_at": self.created_at,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "elapsed_seconds": round(elapsed, 1),
            "exit_code": self.exit_code,
            "error": self.error,
            "warning": self.warning,
            "logs": self.logs[start_idx:],
            "log_offset": start_idx,
            "log_total": len(self.logs),
            "metrics": self.metrics,
            "artifacts": self.artifacts,
            "proof_url": self.proof_url,
            "options": self.options,
        }


class _DualLogWriter:
    """Line-buffered stream writer capturing stdout/stderr into a job's live log."""

    def __init__(self, emit: Callable[[str], None]) -> None:
        self._emit = emit
        self._buffer = ""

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


def _parse_skip_docs(raw: Any) -> list[str]:
    if raw is None:
        return []
    if isinstance(raw, list):
        items = [str(item).strip() for item in raw]
    else:
        items = [part.strip() for part in re.split(r"[\n,]+", str(raw))]
    return [item for item in items if item]


def _extract_build_metrics(report: dict[str, Any] | None) -> dict[str, Any]:
    if not isinstance(report, dict):
        return {}
    cov = report.get("coverage") or {}
    drift = report.get("drift") or {}
    asr = report.get("asr") or {}
    inp = report.get("input") or {}
    return {
        "title": inp.get("title") or "",
        "coverage_rate": cov.get("coverage_rate"),
        "aligned": cov.get("aligned"),
        "sentences": cov.get("sentences"),
        "token_match_rate": cov.get("token_match_rate"),
        "max_drift": drift.get("max"),
        "p95_drift": drift.get("p95"),
        "within_threshold": drift.get("within_threshold"),
        "device": asr.get("device"),
        "model": asr.get("model"),
        "elapsed_seconds": report.get("elapsed_seconds"),
    }


def _extract_proof_metrics(report_payload: dict[str, Any] | None) -> dict[str, Any]:
    if not isinstance(report_payload, dict):
        return {}
    analysis = report_payload.get("analysis") or {}
    summary = analysis.get("summary") or {}
    report = report_payload.get("report") or {}
    cov = report.get("coverage") or {}
    drift = report.get("drift") or {}
    inp = report.get("input") or {}
    return {
        "title": inp.get("title") or "",
        "total_issues": summary.get("total_issues", 0),
        "omission": summary.get("omission", 0),
        "substitution": summary.get("substitution", 0),
        "insertion": summary.get("insertion", 0),
        "long_pause": summary.get("long_pause", 0),
        "low_asr_confidence": summary.get("low_asr_confidence", 0),
        "coverage_rate": cov.get("coverage_rate"),
        "token_match_rate": cov.get("token_match_rate"),
        "max_drift": drift.get("max"),
    }


def _artifact_entry(
    job_id: str,
    out_dir: str,
    path: str,
    *,
    kind: str,
    label: str,
) -> dict[str, Any] | None:
    if not path or not os.path.isfile(path) or not is_within(path, out_dir):
        return None
    rel = Path(os.path.relpath(path, out_dir)).as_posix()
    url = f"/jobs/{job_id}/files/{quote(rel, safe='/')}"
    try:
        size = os.path.getsize(path)
    except OSError:
        size = 0
    return {
        "kind": kind,
        "label": label,
        "filename": os.path.basename(path),
        "url": url,
        "download_url": f"{url}?download=1",
        "size": size,
    }


class StudioState:
    """Thread-safe workspace, upload registry, and serialized background job runner."""

    def __init__(
        self,
        *,
        workspace_dir: str | None = None,
        max_upload_bytes: int = DEFAULT_MAX_UPLOAD_BYTES,
        doctor_fn: Callable[[], dict[str, Any]] = diagnose_environment,
        build_runner: Callable[..., Any] = build_book,
        proof_runner: Callable[..., Any] = proof_book,
    ) -> None:
        self._owns_workspace = workspace_dir is None
        self.workspace_dir = os.path.realpath(
            workspace_dir or tempfile.mkdtemp(prefix="readalign-studio-")
        )
        ensure_directory(self.workspace_dir, "studio workspace")
        self.uploads_root = os.path.join(self.workspace_dir, "uploads")
        self.jobs_root = os.path.join(self.workspace_dir, "jobs")
        ensure_directory(self.uploads_root, "studio uploads directory")
        ensure_directory(self.jobs_root, "studio jobs directory")

        self.max_upload_bytes = max_upload_bytes
        self.doctor_fn = doctor_fn
        self.build_runner = build_runner
        self.proof_runner = proof_runner
        self.session_token = secrets.token_urlsafe(24)

        self._lock = threading.Lock()
        self._run_lock = threading.Lock()
        self._jobs: dict[str, StudioJob] = {}
        self._job_order: list[str] = []

    def cleanup(self) -> None:
        if self._owns_workspace:
            shutil.rmtree(self.workspace_dir, ignore_errors=True)

    def _session_kind_dir(self, session: str, kind: str) -> str:
        if not _SESSION_RE.match(session):
            raise InputError("Invalid upload session id.")
        if kind not in {"epub", "audio"}:
            raise InputError("Upload kind must be 'epub' or 'audio'.")
        target = os.path.realpath(os.path.join(self.uploads_root, session, kind))
        if not is_within(target, self.uploads_root):
            raise InputError("Invalid upload session path.")
        ensure_directory(target, "upload directory")
        return target

    def list_uploads(self, session: str) -> dict[str, Any]:
        if not _SESSION_RE.match(session):
            raise InputError("Invalid upload session id.")
        result: dict[str, Any] = {"session": session, "epub": None, "audio": []}
        epub_dir = os.path.join(self.uploads_root, session, "epub")
        if os.path.isdir(epub_dir):
            epubs = sorted(
                (
                    name
                    for name in os.listdir(epub_dir)
                    if os.path.isfile(os.path.join(epub_dir, name))
                ),
                key=natural_key,
            )
            if epubs:
                name = epubs[0]
                result["epub"] = {
                    "name": name,
                    "size": os.path.getsize(os.path.join(epub_dir, name)),
                }
        audio_dir = os.path.join(self.uploads_root, session, "audio")
        if os.path.isdir(audio_dir):
            audio_names = sorted(
                (
                    name
                    for name in os.listdir(audio_dir)
                    if os.path.isfile(os.path.join(audio_dir, name))
                ),
                key=natural_key,
            )
            result["audio"] = [
                {"name": name, "size": os.path.getsize(os.path.join(audio_dir, name))}
                for name in audio_names
            ]
        return result

    def prepare_upload_target(self, session: str, kind: str, raw_name: str) -> tuple[str, str]:
        cleaned = _sanitize_upload_filename(raw_name)
        if not cleaned:
            raise InputError("Upload filename is missing or invalid.")
        ext = os.path.splitext(cleaned)[1].lower()
        if kind == "epub":
            if ext != ".epub":
                raise InputError(f"Expected an .epub file, got '{cleaned}'.")
        elif ext in DRM_EXTENSIONS:
            raise InputError(f"readalign does not handle DRM-protected files: {cleaned}")
        elif ext not in AUDIO_EXTENSIONS:
            supported = ", ".join(sorted(AUDIO_EXTENSIONS))
            raise InputError(f"Unsupported audio format '{cleaned}' (supported: {supported}).")

        dest_dir = self._session_kind_dir(session, kind)
        if kind == "epub":
            for existing in os.listdir(dest_dir):
                existing_path = os.path.join(dest_dir, existing)
                if os.path.isfile(existing_path):
                    with contextlib.suppress(OSError):
                        os.unlink(existing_path)
        target = os.path.join(dest_dir, cleaned)
        if not is_within(target, dest_dir):
            raise InputError("Upload target path is outside the session directory.")
        return target, cleaned

    def remove_upload(self, session: str, kind: str, name: str | None = None) -> dict[str, Any]:
        dest_dir = self._session_kind_dir(session, kind)
        if name:
            cleaned = _sanitize_upload_filename(name)
            target = os.path.join(dest_dir, cleaned)
            if is_within(target, dest_dir) and os.path.isfile(target):
                with contextlib.suppress(OSError):
                    os.unlink(target)
        else:
            for existing in os.listdir(dest_dir):
                path = os.path.join(dest_dir, existing)
                if os.path.isfile(path):
                    with contextlib.suppress(OSError):
                        os.unlink(path)
        return self.list_uploads(session)

    def start_job(self, payload: dict[str, Any]) -> StudioJob:
        mode = str(payload.get("mode") or "build").strip().lower()
        if mode not in {"build", "proof"}:
            raise InputError(f"Unsupported mode '{mode}' (expected 'build' or 'proof').")

        input_mode = str(payload.get("input_mode") or "upload").strip().lower()
        if input_mode not in {"upload", "local"}:
            raise InputError("input_mode must be 'upload' or 'local'.")

        if input_mode == "upload":
            session = str(payload.get("session") or "").strip()
            uploads = self.list_uploads(session)
            if not uploads["epub"]:
                raise InputError("Upload an EPUB file before starting.")
            if not uploads["audio"]:
                raise InputError("Upload at least one audio file before starting.")
            epub_path = os.path.join(
                self.uploads_root, session, "epub", uploads["epub"]["name"]
            )
            audio_path = os.path.join(self.uploads_root, session, "audio")
            media_roots = _normalize_roots([audio_path])
        else:
            epub_raw = str(payload.get("epub_path") or "").strip()
            audio_raw = str(payload.get("audio_path") or "").strip()
            if not epub_raw:
                raise InputError("Enter the local path to an EPUB file.")
            if not audio_raw:
                raise InputError("Enter the local path to an audio file or folder.")
            epub_path = os.path.abspath(os.path.expanduser(epub_raw))
            audio_path = os.path.abspath(os.path.expanduser(audio_raw))
            if not os.path.isfile(epub_path):
                raise InputError(f"EPUB file not found: {epub_path}")
            if not os.path.exists(audio_path):
                raise InputError(f"Audio path not found: {audio_path}")
            media_roots = _normalize_roots([audio_path])

        model = str(payload.get("model") or "large-v3-turbo").strip() or "large-v3-turbo"
        granularity = str(payload.get("granularity") or "sentence").strip().lower()
        if granularity not in {"sentence", "word"}:
            raise InputError("granularity must be 'sentence' or 'word'.")

        preset_raw = str(payload.get("preset") or "standard").strip().lower()
        if preset_raw in {"standard", "", "none"}:
            preset: str | None = None
            a11y = False
        elif preset_raw == "apple-books":
            preset = "apple-books"
            a11y = True
        else:
            raise InputError(f"Unsupported format preset '{preset_raw}'.")

        proof_report = bool(payload.get("proof_report", True))
        language_raw = str(payload.get("language") or "").strip()
        language = language_raw or None

        daw = str(payload.get("daw") or "reaper").strip().lower()
        if daw not in {"reaper", "audition", "protools"}:
            raise InputError("daw must be 'reaper', 'audition', or 'protools'.")

        try:
            long_pause_seconds = float(payload.get("long_pause_seconds", 2.5))
        except (TypeError, ValueError) as exc:
            raise InputError("long_pause_seconds must be a number.") from exc
        if long_pause_seconds <= 0:
            raise InputError("long_pause_seconds must be positive.")

        include_low_conf = bool(payload.get("include_low_confidence", False))
        if include_low_conf:
            min_confidence = 0.0
        else:
            try:
                min_confidence = float(payload.get("min_confidence", 0.75))
            except (TypeError, ValueError) as exc:
                raise InputError("min_confidence must be a number between 0 and 1.") from exc
            if not 0.0 <= min_confidence <= 1.0:
                raise InputError("min_confidence must be between 0 and 1.")

        try:
            batch_size = int(payload.get("batch_size", 1))
        except (TypeError, ValueError) as exc:
            raise InputError("batch_size must be a positive integer.") from exc
        if batch_size < 1:
            raise InputError("batch_size must be a positive integer.")

        skip_doc = _parse_skip_docs(payload.get("skip_doc"))

        job_id = secrets.token_hex(6)
        job_dir = os.path.join(self.jobs_root, job_id)
        out_override = str(payload.get("out_dir") or "").strip() if input_mode == "local" else ""
        if out_override:
            out_dir = os.path.abspath(os.path.expanduser(out_override))
        else:
            out_dir = os.path.join(job_dir, "out")
        ensure_directory(out_dir, "job output directory")

        job = StudioJob(
            job_id=job_id,
            mode=mode,
            input_mode=input_mode,
            epub_path=epub_path,
            audio_path=audio_path,
            out_dir=os.path.realpath(out_dir),
            media_roots=media_roots,
            options={
                "model": model,
                "granularity": granularity,
                "preset": preset or "standard",
                "accessibility_metadata": a11y,
                "proof_report": proof_report,
                "language": language,
                "daw": daw,
                "long_pause_seconds": long_pause_seconds,
                "min_confidence": min_confidence,
                "include_low_confidence": include_low_conf,
                "skip_doc": skip_doc,
                "batch_size": batch_size,
            },
        )
        with self._lock:
            self._jobs[job_id] = job
            self._job_order.insert(0, job_id)

        thread = threading.Thread(target=self._execute_job, args=(job,), daemon=True)
        thread.start()
        return job

    def get_job(self, job_id: str) -> StudioJob | None:
        if not _JOB_ID_RE.match(job_id):
            return None
        with self._lock:
            return self._jobs.get(job_id)

    def list_jobs(self) -> list[dict[str, Any]]:
        with self._lock:
            jobs = [self._jobs[jid] for jid in self._job_order if jid in self._jobs]
            return [job.to_dict(log_since=len(job.logs)) for job in jobs]

    def _append_log(self, job: StudioJob, line: str) -> None:
        text = str(line).rstrip("\r\n")
        if not text:
            return
        with self._lock:
            job.logs.append(text)

    def _execute_job(self, job: StudioJob) -> None:
        def _log(message: object = "") -> None:
            self._append_log(job, str(message))

        with self._run_lock:
            with self._lock:
                job.status = "running"
                job.started_at = time.time()
            _log(f"starting {job.mode} job {job.job_id}")
            try:
                if job.mode == "build":
                    self._run_build_job(job, _log)
                else:
                    self._run_proof_job(job, _log)
            except ReadAlignError as exc:
                _log(f"error: {exc}")
                with self._lock:
                    job.status = "failed"
                    job.exit_code = exc.exit_code
                    job.error = str(exc)
                    job.finished_at = time.time()
            except Exception as exc:
                _log(f"unexpected error: {exc}")
                with self._lock:
                    job.status = "failed"
                    job.exit_code = 1
                    job.error = str(exc)
                    job.finished_at = time.time()

    def _run_build_job(self, job: StudioJob, log: Callable[[object], None]) -> None:
        opts = job.options
        stem = _sanitize_upload_filename(os.path.splitext(os.path.basename(job.epub_path))[0])
        stem = stem or "book"
        out_epub = os.path.join(job.out_dir, f"{stem}-readalong.epub")
        report_path = os.path.join(job.out_dir, "readalign-report.json")
        proof_html_path = (
            os.path.join(job.out_dir, f"{stem}-readalong-proof.html")
            if opts["proof_report"]
            else None
        )
        build_options = BuildOptions(
            epub=job.epub_path,
            audio=job.audio_path,
            out=out_epub,
            report=report_path,
            model=opts["model"],
            language=opts["language"],
            batch_size=opts["batch_size"],
            granularity=opts["granularity"],
            accessibility_metadata=opts["accessibility_metadata"],
            preset=None if opts["preset"] == "standard" else opts["preset"],
            skip_doc=tuple(opts["skip_doc"]),
            proof_report=proof_html_path,
        )
        err_writer = _DualLogWriter(lambda line: log(line))
        with contextlib.redirect_stderr(err_writer):
            result = self.build_runner(build_options, log=log)
        err_writer.flush()

        exit_code = int(getattr(result, "exit_code", 0))
        report = getattr(result, "report", None)
        artifacts: list[dict[str, Any]] = []
        proof_url: str | None = None

        if proof_html_path:
            entry = _artifact_entry(
                job.job_id,
                job.out_dir,
                proof_html_path,
                kind="proof_html",
                label="Proofing & Read-Along Workbench",
            )
            if entry:
                artifacts.append(entry)
                proof_url = entry["url"]

        epub_entry = _artifact_entry(
            job.job_id,
            job.out_dir,
            out_epub,
            kind="epub",
            label="Read-Along EPUB",
        )
        if epub_entry:
            artifacts.append(epub_entry)

        report_entry = _artifact_entry(
            job.job_id,
            job.out_dir,
            report_path,
            kind="report_json",
            label="Alignment Report JSON",
        )
        if report_entry:
            artifacts.append(report_entry)

        warning: str | None = None
        if exit_code == 0:
            status = "succeeded"
        elif exit_code in {3, 4, 5} and os.path.isfile(out_epub):
            status = "completed_with_warnings"
            warning = (
                "The EPUB was written, but alignment checks raised a warning "
                f"(exit code {exit_code}). Open the proofing report to inspect."
            )
        else:
            status = "failed"

        with self._lock:
            job.status = status
            job.exit_code = exit_code
            job.warning = warning
            if status == "failed" and not job.error:
                job.error = f"Build exited with code {exit_code}."
            job.metrics = _extract_build_metrics(report)
            job.artifacts = artifacts
            job.proof_url = proof_url
            job.finished_at = time.time()

    def _run_proof_job(self, job: StudioJob, log: Callable[[object], None]) -> None:
        opts = job.options
        proof_options = ProofOptions(
            epub=job.epub_path,
            audio=job.audio_path,
            out_dir=job.out_dir,
            model=opts["model"],
            language=opts["language"],
            batch_size=opts["batch_size"],
            skip_doc=tuple(opts["skip_doc"]),
            long_pause_seconds=opts["long_pause_seconds"],
            min_confidence=opts["min_confidence"],
            daw=opts["daw"],
            include_low_confidence=bool(opts.get("include_low_confidence", False)),
        )
        err_writer = _DualLogWriter(lambda line: log(line))
        with contextlib.redirect_stderr(err_writer):
            result = self.proof_runner(proof_options, log=log)
        err_writer.flush()

        exit_code = int(result.get("exit_code", 0)) if isinstance(result, dict) else 0
        report_payload = result.get("report") if isinstance(result, dict) else None
        daw = opts["daw"]
        marker_ext = "txt" if daw == "protools" else "csv"

        candidates = [
            ("proof_html", "Proofing & Read-Along Workbench", "proof.html"),
            ("pickups_md", "Pickup Sheet (Markdown)", "pickups.md"),
            ("pickups_csv", "Pickup Sheet (CSV)", "pickups.csv"),
            ("markers", f"DAW Markers ({daw})", f"markers-{daw}.{marker_ext}"),
            ("report_json", "Proof Report JSON", "proof-report.json"),
        ]
        artifacts: list[dict[str, Any]] = []
        proof_url: str | None = None
        for kind, label, filename in candidates:
            entry = _artifact_entry(
                job.job_id,
                job.out_dir,
                os.path.join(job.out_dir, filename),
                kind=kind,
                label=label,
            )
            if entry:
                artifacts.append(entry)
                if kind == "proof_html":
                    proof_url = entry["url"]

        with self._lock:
            job.status = "succeeded" if exit_code == 0 else "failed"
            job.exit_code = exit_code
            if exit_code != 0 and not job.error:
                job.error = f"Proof run exited with code {exit_code}."
            job.metrics = _extract_proof_metrics(report_payload)
            job.artifacts = artifacts
            job.proof_url = proof_url
            job.finished_at = time.time()


class _StudioHandler(RangeFileMixin, BaseHTTPRequestHandler):
    server: StudioServer

    def log_message(self, format: str, *args: object) -> None:
        return

    def _verify_csrf(self) -> bool:
        origin = self.headers.get("Origin")
        if origin:
            parsed_origin = urlparse(origin)
            allowed_hosts = {"127.0.0.1", "localhost", "[::1]"}
            if parsed_origin.scheme != "http" or parsed_origin.hostname not in allowed_hosts:
                self.send_json(
                    {"error": "Cross-origin POST rejected."}, status=HTTPStatus.FORBIDDEN
                )
                return False
            if parsed_origin.port and parsed_origin.port != self.server.bound_port:
                self.send_json({"error": "Origin port mismatch."}, status=HTTPStatus.FORBIDDEN)
                return False

        token = self.headers.get("X-ReadAlign-Token") or ""
        if not token or not hmac.compare_digest(token, self.server.state.session_token):
            self.send_json(
                {"error": "Missing or invalid X-ReadAlign-Token header."},
                status=HTTPStatus.FORBIDDEN,
            )
            return False
        return True

    def _read_json_body(self) -> dict[str, Any] | None:
        raw_len = self.headers.get("Content-Length")
        if raw_len is None:
            self.send_json(
                {"error": "Missing Content-Length header."}, status=HTTPStatus.LENGTH_REQUIRED
            )
            return None
        try:
            length = int(raw_len)
        except ValueError:
            self.send_json(
                {"error": "Invalid Content-Length header."}, status=HTTPStatus.BAD_REQUEST
            )
            return None
        if length < 0 or length > _MAX_JSON_BODY_BYTES:
            self.send_json(
                {"error": "JSON body too large."}, status=HTTPStatus.REQUEST_ENTITY_TOO_LARGE
            )
            return None
        raw = self.rfile.read(length) if length else b"{}"
        try:
            data = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            self.send_json({"error": "Malformed JSON request body."}, status=HTTPStatus.BAD_REQUEST)
            return None
        if not isinstance(data, dict):
            self.send_json({"error": "Expected a JSON object."}, status=HTTPStatus.BAD_REQUEST)
            return None
        return data

    def do_HEAD(self) -> None:
        self._handle_get(head_only=True)

    def do_GET(self) -> None:
        self._handle_get(head_only=False)

    def do_POST(self) -> None:
        if not self._verify_csrf():
            return
        parsed = urlparse(self.path)
        req_path = parsed.path
        query = parse_qs(parsed.query)

        if req_path == "/api/upload":
            self._handle_upload(query)
            return
        if req_path == "/api/upload/remove":
            body = self._read_json_body()
            if body is None:
                return
            try:
                uploads = self.server.state.remove_upload(
                    str(body.get("session") or ""),
                    str(body.get("kind") or ""),
                    str(body.get("name") or "") or None,
                )
            except InputError as exc:
                self.send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
                return
            self.send_json({"ok": True, **uploads})
            return
        if req_path == "/api/jobs":
            body = self._read_json_body()
            if body is None:
                return
            try:
                job = self.server.state.start_job(body)
            except InputError as exc:
                self.send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
                return
            self.send_json(job.to_dict(), status=HTTPStatus.ACCEPTED)
            return

        self.send_json({"error": "Endpoint not found."}, status=HTTPStatus.NOT_FOUND)

    def _handle_upload(self, query: dict[str, list[str]]) -> None:
        session = (query.get("session") or [""])[0]
        kind = (query.get("kind") or [""])[0]
        name = (query.get("name") or [""])[0]

        raw_len = self.headers.get("Content-Length")
        if raw_len is None:
            self.send_json(
                {"error": "Content-Length header is required for uploads."},
                status=HTTPStatus.LENGTH_REQUIRED,
            )
            return
        try:
            content_length = int(raw_len)
        except ValueError:
            self.send_json(
                {"error": "Invalid Content-Length header."}, status=HTTPStatus.BAD_REQUEST
            )
            return
        if content_length < 0:
            self.send_json(
                {"error": "Invalid Content-Length header."}, status=HTTPStatus.BAD_REQUEST
            )
            return
        if content_length > self.server.state.max_upload_bytes:
            limit_text = _format_size(self.server.state.max_upload_bytes)
            self.send_json(
                {"error": f"Upload exceeds maximum allowed size ({limit_text})."},
                status=HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
            )
            return

        try:
            target_path, safe_name = self.server.state.prepare_upload_target(session, kind, name)
        except InputError as exc:
            self.send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
            return

        written = 0
        try:
            with atomic_output(target_path) as temp_path, open(temp_path, "wb") as out_handle:
                remaining = content_length
                while remaining > 0:
                    chunk = self.rfile.read(min(_CHUNK_SIZE, remaining))
                    if not chunk:
                        break
                    out_handle.write(chunk)
                    written += len(chunk)
                    remaining -= len(chunk)
        except OSError as exc:
            self.send_json(
                {"error": f"Failed to write uploaded file: {exc}"},
                status=HTTPStatus.INTERNAL_SERVER_ERROR,
            )
            return

        uploads = self.server.state.list_uploads(session)
        self.send_json(
            {
                "ok": True,
                "kind": kind,
                "name": safe_name,
                "size": written,
                **uploads,
            }
        )

    def _handle_get(self, *, head_only: bool) -> None:
        parsed = urlparse(self.path)
        req_path = parsed.path or "/"
        query = parse_qs(parsed.query)
        download = (query.get("download") or ["0"])[0] == "1"

        if req_path == "/":
            doctor_info = self.server.state.doctor_fn()
            page = render_studio_html(
                session_token=self.server.state.session_token,
                doctor_info=doctor_info,
                max_upload_bytes=self.server.state.max_upload_bytes,
            )
            self.send_bytes(
                page.encode("utf-8"),
                "text/html; charset=utf-8",
                extra_headers={"Cache-Control": "no-store"},
                head_only=head_only,
            )
            return

        if req_path == "/api/doctor":
            info = self.server.state.doctor_fn()
            self.send_json({"doctor": info, "text": format_doctor_report(info)})
            return

        if req_path == "/api/uploads":
            session = (query.get("session") or [""])[0]
            try:
                uploads = self.server.state.list_uploads(session)
            except InputError as exc:
                self.send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
                return
            self.send_json(uploads)
            return

        if req_path == "/api/jobs":
            self.send_json({"jobs": self.server.state.list_jobs()})
            return

        if req_path.startswith("/api/jobs/"):
            job_id = req_path[len("/api/jobs/") :].strip("/")
            job = self.server.state.get_job(job_id)
            if job is None:
                self.send_json({"error": "Job not found."}, status=HTTPStatus.NOT_FOUND)
                return
            since_raw = (query.get("since") or ["0"])[0]
            try:
                since = max(0, int(since_raw))
            except ValueError:
                since = 0
            self.send_json(job.to_dict(log_since=since))
            return

        if req_path.startswith("/jobs/"):
            self._handle_job_file(req_path[len("/jobs/") :], head_only=head_only, download=download)
            return

        self.send_text_error(HTTPStatus.NOT_FOUND, "Not found")

    def _handle_job_file(self, tail: str, *, head_only: bool, download: bool) -> None:
        parts = tail.split("/", 2)
        if len(parts) < 3:
            self.send_text_error(HTTPStatus.NOT_FOUND, "Job file not found")
            return
        job_id, bucket, rel = parts
        job = self.server.state.get_job(job_id)
        if job is None:
            self.send_text_error(HTTPStatus.NOT_FOUND, "Job not found")
            return

        if bucket == "files":
            resolved = _resolve_safe_path(job.out_dir, rel)
            if resolved is None:
                self.send_text_error(HTTPStatus.FORBIDDEN, "Path outside job output directory")
                return
            if not download and os.path.splitext(resolved)[1].lower() in {".html", ".htm"}:
                if not os.path.isfile(resolved):
                    self.send_text_error(HTTPStatus.NOT_FOUND, "HTML file not found")
                    return
                try:
                    with open(resolved, encoding="utf-8") as handle:
                        raw_html = handle.read()
                except OSError:
                    self.send_text_error(HTTPStatus.NOT_FOUND, "HTML file unreadable")
                    return
                rewritten = _rewrite_proof_html_audio(
                    raw_html,
                    html_dir=os.path.dirname(resolved),
                    extra_roots=job.media_roots,
                    media_prefix=f"/jobs/{job_id}/media",
                )
                self.send_bytes(
                    rewritten.encode("utf-8"),
                    "text/html; charset=utf-8",
                    extra_headers={"Cache-Control": "no-cache"},
                    head_only=head_only,
                )
                return
            self.send_file_with_range(
                resolved,
                head_only=head_only,
                download_name=os.path.basename(resolved) if download else None,
            )
            return

        if bucket == "media":
            media_parts = rel.split("/", 1)
            if len(media_parts) != 2 or not media_parts[0].isdigit():
                self.send_text_error(HTTPStatus.NOT_FOUND, "Media file not found")
                return
            idx = int(media_parts[0])
            if not (0 <= idx < len(job.media_roots)):
                self.send_text_error(HTTPStatus.NOT_FOUND, "Media root not found")
                return
            resolved = _resolve_safe_path(job.media_roots[idx], media_parts[1])
            if resolved is None:
                self.send_text_error(HTTPStatus.FORBIDDEN, "Path outside job media directory")
                return
            self.send_file_with_range(
                resolved,
                head_only=head_only,
                download_name=os.path.basename(resolved) if download else None,
            )
            return

        self.send_text_error(HTTPStatus.NOT_FOUND, "Unknown job route")


class StudioServer(ThreadingHTTPServer):
    """Loopback ``ThreadingHTTPServer`` hosting the readalign Studio Web Workbench."""

    daemon_threads = True
    allow_reuse_address = os.name != "nt"

    def __init__(
        self,
        server_address: tuple[str, int],
        handler_cls: type[BaseHTTPRequestHandler],
        *,
        state: StudioState,
    ) -> None:
        self.state = state
        super().__init__(server_address, handler_cls)

    @property
    def bound_host(self) -> str:
        return str(self.server_address[0])

    @property
    def bound_port(self) -> int:
        return int(self.server_address[1])

    @property
    def url(self) -> str:
        return f"http://{self.bound_host}:{self.bound_port}/"

    @property
    def session_token(self) -> str:
        return self.state.session_token

    def server_close(self) -> None:
        super().server_close()
        self.state.cleanup()


def create_studio_server(
    *,
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_STUDIO_PORT,
    workspace_dir: str | None = None,
    max_upload_bytes: int = DEFAULT_MAX_UPLOAD_BYTES,
    doctor_fn: Callable[[], dict[str, Any]] = diagnose_environment,
    build_runner: Callable[..., Any] = build_book,
    proof_runner: Callable[..., Any] = proof_book,
) -> StudioServer:
    """Create a local-only Studio Web Workbench server with automatic free-port fallback."""
    _validate_loopback_host(host)
    if port < 0 or port > 65535:
        raise ValueError(f"port must be between 0 and 65535 (got {port})")
    state = StudioState(
        workspace_dir=workspace_dir,
        max_upload_bytes=max_upload_bytes,
        doctor_fn=doctor_fn,
        build_runner=build_runner,
        proof_runner=proof_runner,
    )
    try:
        return _bind_with_fallback(
            lambda addr: StudioServer(addr, _StudioHandler, state=state),
            host=host,
            port=port,
        )
    except Exception:
        state.cleanup()
        raise


def serve_studio(
    *,
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_STUDIO_PORT,
    open_browser: bool = True,
    workspace_dir: str | None = None,
    log: Callable[..., object] = print,
    block: bool = True,
) -> str | StudioServer:
    """Launch the local readalign Studio Web Workbench on ``127.0.0.1``."""
    server = create_studio_server(host=host, port=port, workspace_dir=workspace_dir)
    url = server.url
    log(f"readalign Studio running at {url} (press Ctrl+C to stop)")
    if open_browser:
        with contextlib.suppress(Exception):
            webbrowser.open(url)
    if not block:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        return server
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return url


# ---------------------------------------------------------------------------
# Booyaka Instrument Studio UI (Warm Stone / Matte Carbon + Signal Terracotta)
# ---------------------------------------------------------------------------

_STUDIO_CSS = """
:root {
  --bg: #f6f5f0;
  --surface: #ffffff;
  --surface-subtle: #eeece5;
  --border: #dfddd4;
  --border-strong: #c8c5b9;
  --ink: #161614;
  --ink-2: #5c5a54;
  --ink-3: #838077;
  --accent: #c24d2c;
  --accent-hover: #a83f21;
  --accent-soft: #f7e6e0;
  --accent-ink: #7d2c15;
  --on-accent: #ffffff;
  --forest: #1f6f4a;
  --forest-soft: #e4f2eb;
  --forest-ink: #144a31;
  --ochre: #a16207;
  --ochre-soft: #f6edd6;
  --ochre-ink: #6b4104;
  --crimson: #b42318;
  --crimson-soft: #fae7e5;
  --crimson-ink: #7a1710;
  --steel: #2a5d8a;
  --steel-soft: #e6eff7;
  --steel-ink: #1c3f5e;
  --pause: #5c5a54;
  --pause-soft: #eeece5;
  --pause-ink: #383632;
  --radius-sm: 4px;
  --radius: 6px;
  --font-ui: system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
  --font-prose: ui-serif, Georgia, "Iowan Old Style", Cambria, serif;
  --font-mono: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
}
@media (prefers-color-scheme: dark) {
  :root:not([data-theme="light"]) {
    --bg: #111110;
    --surface: #181816;
    --surface-subtle: #22221f;
    --border: #2c2b27;
    --border-strong: #3d3b35;
    --ink: #efede8;
    --ink-2: #9a968c;
    --ink-3: #6e6b63;
    --accent: #e06c47;
    --accent-hover: #ec7f5b;
    --accent-soft: #2e1d17;
    --accent-ink: #f7c4b3;
    --on-accent: #111110;
    --forest: #4eb882;
    --forest-soft: #162a20;
    --forest-ink: #b5e4cb;
    --ochre: #e0a93b;
    --ochre-soft: #2c2313;
    --ochre-ink: #f3d9a1;
    --crimson: #ea635b;
    --crimson-soft: #301918;
    --crimson-ink: #f9c0bc;
    --steel: #6aa6d8;
    --steel-soft: #182430;
    --steel-ink: #c3ddf4;
    --pause: #9a968c;
    --pause-soft: #22221f;
    --pause-ink: #d5d2ca;
  }
}
html[data-theme="dark"] {
  --bg: #111110;
  --surface: #181816;
  --surface-subtle: #22221f;
  --border: #2c2b27;
  --border-strong: #3d3b35;
  --ink: #efede8;
  --ink-2: #9a968c;
  --ink-3: #6e6b63;
  --accent: #e06c47;
  --accent-hover: #ec7f5b;
  --accent-soft: #2e1d17;
  --accent-ink: #f7c4b3;
  --on-accent: #111110;
  --forest: #4eb882;
  --forest-soft: #162a20;
  --forest-ink: #b5e4cb;
  --ochre: #e0a93b;
  --ochre-soft: #2c2313;
  --ochre-ink: #f3d9a1;
  --crimson: #ea635b;
  --crimson-soft: #301918;
  --crimson-ink: #f9c0bc;
  --steel: #6aa6d8;
  --steel-soft: #182430;
  --steel-ink: #c3ddf4;
  --pause: #9a968c;
  --pause-soft: #22221f;
  --pause-ink: #d5d2ca;
}
* { box-sizing: border-box; }
html, body { margin: 0; padding: 0; }
body {
  font: 14px/1.5 var(--font-ui);
  background: var(--bg);
  color: var(--ink);
  min-height: 100vh;
  -webkit-font-smoothing: antialiased;
}
button, input, select, textarea { font: inherit; color: inherit; }
.hidden { display: none !important; }
.studio-header {
  position: sticky;
  top: 0;
  z-index: 20;
  background: var(--surface);
  border-bottom: 1px solid var(--border);
}
.header-inner {
  max-width: 980px;
  margin: 0 auto;
  padding: 11px 20px;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  flex-wrap: wrap;
}
.brand {
  display: flex;
  align-items: center;
  gap: 9px;
}
.brand-mark {
  display: inline-block;
  width: 6px;
  height: 6px;
  background: var(--accent);
  flex-shrink: 0;
}
.brand h1 {
  margin: 0;
  font-family: var(--font-ui);
  font-size: 1.02rem;
  font-weight: 650;
  letter-spacing: -0.015em;
  line-height: 1.2;
}
.brand-ver {
  font-family: var(--font-mono);
  font-variant-numeric: tabular-nums;
  font-size: 0.72rem;
  color: var(--ink-3);
  padding: 1px 6px;
  border: 1px solid var(--border);
  border-radius: var(--radius-sm);
  background: var(--surface-subtle);
}
.header-right {
  display: flex;
  align-items: center;
  gap: 6px;
  flex-wrap: wrap;
}
.pill {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  padding: 3px 8px;
  border-radius: var(--radius-sm);
  font-family: var(--font-mono);
  font-variant-numeric: tabular-nums;
  font-size: 0.73rem;
  font-weight: 600;
  border: 1px solid var(--border);
  background: var(--surface-subtle);
  color: var(--ink-2);
}
.pill-ok {
  background: var(--forest-soft);
  color: var(--forest-ink);
  border-color: var(--border);
}
.pill-warn {
  background: var(--ochre-soft);
  color: var(--ochre-ink);
  border-color: var(--border);
}
.pill-err {
  background: var(--crimson-soft);
  color: var(--crimson-ink);
  border-color: var(--border);
}
.pill-info {
  background: var(--steel-soft);
  color: var(--steel-ink);
  border-color: var(--border);
}
.pill-dot {
  width: 6px;
  height: 6px;
  border-radius: 50%;
  background: currentColor;
  flex-shrink: 0;
}
.hdr-btn {
  border: 1px solid var(--border);
  background: var(--surface);
  color: var(--ink);
  border-radius: var(--radius-sm);
  padding: 4px 10px;
  font-size: 0.78rem;
  font-weight: 500;
  cursor: pointer;
}
.hdr-btn:hover { background: var(--surface-subtle); border-color: var(--border-strong); }
.main-wrap {
  max-width: 980px;
  margin: 0 auto;
  padding: 18px 20px 44px;
  display: flex;
  flex-direction: column;
  gap: 14px;
}
.doctor-panel {
  background: var(--surface);
  border: 1px solid var(--border);
  border-left: 2px solid var(--steel);
  border-radius: var(--radius);
  padding: 14px 16px;
}
.doctor-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
  padding-bottom: 9px;
  margin-bottom: 10px;
  border-bottom: 1px solid var(--border);
}
.doctor-head h2 {
  margin: 0;
  font-family: var(--font-mono);
  font-size: 11px;
  font-weight: 600;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  color: var(--ink-2);
}
.doctor-pre {
  margin: 0;
  padding: 10px 12px;
  background: var(--surface-subtle);
  border: 1px solid var(--border);
  border-radius: var(--radius-sm);
  font-family: var(--font-mono);
  font-variant-numeric: tabular-nums;
  font-size: 0.78rem;
  line-height: 1.5;
  overflow-x: auto;
  white-space: pre;
}
.mode-bar {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  flex-wrap: wrap;
}
.seg-tabs {
  display: inline-flex;
  border: 1px solid var(--border);
  border-radius: var(--radius);
  background: var(--surface-subtle);
  padding: 2px;
  gap: 2px;
}
.seg-tab {
  border: 1px solid transparent;
  background: transparent;
  color: var(--ink-2);
  padding: 5px 12px;
  border-radius: var(--radius-sm);
  font-size: 0.82rem;
  font-weight: 600;
  cursor: pointer;
}
.seg-tab:hover { color: var(--ink); }
.seg-tab.active {
  background: var(--surface);
  color: var(--ink);
  border-color: var(--border);
}
.mode-subtitle {
  margin: 0;
  font-size: 0.82rem;
  color: var(--ink-2);
}
.card {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: var(--radius);
  padding: 16px 18px;
}
.card-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  flex-wrap: wrap;
  padding-bottom: 10px;
  margin-bottom: 14px;
  border-bottom: 1px solid var(--border);
}
.card-title {
  margin: 0;
  font-family: var(--font-mono);
  font-size: 11px;
  font-weight: 600;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  color: var(--ink-2);
}
.input-mode-toggle {
  display: inline-flex;
  border: 1px solid var(--border);
  border-radius: var(--radius-sm);
  background: var(--surface-subtle);
  padding: 2px;
  gap: 2px;
}
.input-mode-btn {
  border: 1px solid transparent;
  background: transparent;
  color: var(--ink-2);
  padding: 3px 9px;
  border-radius: var(--radius-sm);
  font-size: 0.76rem;
  font-weight: 600;
  cursor: pointer;
}
.input-mode-btn.active {
  background: var(--surface);
  color: var(--ink);
  border-color: var(--border);
}
.drop-grid {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 12px;
}
@media (max-width: 720px) {
  .drop-grid { grid-template-columns: 1fr; }
}
.drop-zone {
  border: 1px dashed var(--border-strong);
  border-radius: var(--radius);
  background: var(--bg);
  padding: 16px;
  display: flex;
  flex-direction: column;
  gap: 8px;
  transition: border-color 0.12s ease, background 0.12s ease;
  cursor: pointer;
}
.drop-zone:hover, .drop-zone.drag-over {
  border-color: var(--accent);
  background: var(--accent-soft);
}
.drop-label {
  font-weight: 650;
  font-size: 0.88rem;
}
.drop-hint {
  font-size: 0.79rem;
  color: var(--ink-2);
}
.drop-actions {
  display: flex;
  align-items: center;
  gap: 8px;
}
.btn-secondary {
  border: 1px solid var(--border-strong);
  background: var(--surface);
  color: var(--ink);
  border-radius: var(--radius-sm);
  padding: 5px 11px;
  font-size: 0.8rem;
  font-weight: 600;
  cursor: pointer;
}
.btn-secondary:hover { background: var(--surface-subtle); }
.file-list {
  display: flex;
  flex-direction: column;
  gap: 6px;
  margin-top: 2px;
}
.file-chip {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  padding: 5px 9px;
  border-radius: var(--radius-sm);
  background: var(--surface);
  border: 1px solid var(--border);
  font-size: 0.79rem;
}
.file-name {
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
  font-weight: 500;
}
.file-meta {
  display: inline-flex;
  align-items: center;
  gap: 8px;
  flex-shrink: 0;
  color: var(--ink-3);
  font-family: var(--font-mono);
  font-variant-numeric: tabular-nums;
  font-size: 0.73rem;
}
.chip-remove {
  border: 0;
  background: transparent;
  color: var(--ink-3);
  cursor: pointer;
  padding: 0 4px;
  font-size: 0.85rem;
}
.chip-remove:hover { color: var(--crimson); }
.progress-track {
  height: 4px;
  border-radius: 2px;
  background: var(--border);
  overflow: hidden;
}
.progress-fill {
  height: 100%;
  width: 0%;
  background: var(--accent);
  transition: width 0.12s linear;
}
.local-grid {
  display: grid;
  grid-template-columns: 1fr;
  gap: 12px;
}
.field {
  display: flex;
  flex-direction: column;
  gap: 5px;
}
.field label {
  font-family: var(--font-mono);
  font-size: 11px;
  font-weight: 600;
  letter-spacing: 0.05em;
  text-transform: uppercase;
  color: var(--ink-2);
}
.text-input, .select-input {
  width: 100%;
  border: 1px solid var(--border-strong);
  background: var(--bg);
  color: var(--ink);
  border-radius: var(--radius-sm);
  padding: 7px 10px;
  font-size: 0.84rem;
}
.text-input:focus, .select-input:focus {
  outline: 2px solid var(--accent);
  outline-offset: -1px;
}
.field-help {
  font-size: 0.76rem;
  color: var(--ink-3);
}
.preset-grid {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 14px;
}
@media (max-width: 720px) {
  .preset-grid { grid-template-columns: 1fr; }
}
.choice-row {
  display: flex;
  gap: 6px;
  flex-wrap: wrap;
}
.choice-btn {
  border: 1px solid var(--border-strong);
  background: var(--bg);
  color: var(--ink-2);
  border-radius: var(--radius-sm);
  padding: 6px 12px;
  font-size: 0.8rem;
  font-weight: 600;
  cursor: pointer;
}
.choice-btn:hover { border-color: var(--ink-3); color: var(--ink); }
.choice-btn.active {
  background: var(--accent);
  border-color: var(--accent);
  color: var(--on-accent);
}
.check-row {
  display: flex;
  align-items: center;
  gap: 8px;
  font-size: 0.83rem;
  cursor: pointer;
  user-select: none;
  margin-top: 12px;
  text-transform: none;
  letter-spacing: normal;
  font-family: var(--font-ui);
}
.check-row-tight { margin-top: 4px; }
details.advanced {
  margin-top: 14px;
  border-top: 1px solid var(--border);
  padding-top: 12px;
}
details.advanced summary {
  cursor: pointer;
  font-family: var(--font-mono);
  font-size: 11px;
  font-weight: 600;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  color: var(--ink-2);
  user-select: none;
}
.adv-grid {
  margin-top: 12px;
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 12px;
}
@media (max-width: 720px) {
  .adv-grid { grid-template-columns: 1fr; }
}
.action-row {
  margin-top: 16px;
  padding-top: 14px;
  border-top: 1px solid var(--border);
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  flex-wrap: wrap;
}
.btn-primary {
  border: 1px solid var(--accent);
  background: var(--accent);
  color: var(--on-accent);
  border-radius: var(--radius);
  padding: 8px 16px;
  font-size: 0.86rem;
  font-weight: 650;
  cursor: pointer;
  text-decoration: none;
  display: inline-flex;
  align-items: center;
  gap: 8px;
}
.btn-primary:hover:not(:disabled) {
  background: var(--accent-hover);
  border-color: var(--accent-hover);
}
.btn-primary:disabled {
  opacity: 0.45;
  cursor: not-allowed;
}
.inline-alert {
  padding: 8px 12px;
  border-radius: var(--radius-sm);
  border: 1px solid var(--border);
  border-left: 2px solid var(--accent);
  background: var(--accent-soft);
  color: var(--accent-ink);
  font-size: 0.81rem;
  margin-top: 10px;
}
.alert-err {
  background: var(--crimson-soft);
  color: var(--crimson-ink);
  border-color: var(--border);
  border-left: 2px solid var(--crimson);
}
.alert-warn {
  background: var(--ochre-soft);
  color: var(--ochre-ink);
  border-color: var(--border);
  border-left: 2px solid var(--ochre);
}
.status-callout {
  padding: 7px 11px;
  border: 1px solid var(--border);
  border-left: 2px solid var(--accent);
  border-radius: var(--radius-sm);
  background: var(--surface-subtle);
  font-size: 0.8rem;
  color: var(--ink-2);
  margin-bottom: 10px;
}
.status-callout.callout-ok {
  border-left-color: var(--forest);
  background: var(--forest-soft);
  color: var(--forest-ink);
}
.status-callout.callout-warn {
  border-left-color: var(--ochre);
  background: var(--ochre-soft);
  color: var(--ochre-ink);
}
.status-callout.callout-err {
  border-left-color: var(--crimson);
  background: var(--crimson-soft);
  color: var(--crimson-ink);
}
.job-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
  flex-wrap: wrap;
  padding-bottom: 10px;
  margin-bottom: 12px;
  border-bottom: 1px solid var(--border);
}
.job-head-left {
  display: flex;
  align-items: center;
  gap: 10px;
}
.job-meta {
  font-family: var(--font-mono);
  font-variant-numeric: tabular-nums;
  font-size: 0.76rem;
  color: var(--ink-3);
}
.log-box {
  margin: 0;
  padding: 11px 12px;
  background: var(--surface-subtle);
  border: 1px solid var(--border);
  border-radius: var(--radius-sm);
  font-family: var(--font-mono);
  font-variant-numeric: tabular-nums;
  font-size: 0.77rem;
  line-height: 1.5;
  max-height: 240px;
  overflow-y: auto;
  white-space: pre-wrap;
  word-break: break-word;
}
.metric-bar {
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 6px 0;
  padding: 9px 12px;
  background: var(--surface-subtle);
  border: 1px solid var(--border);
  border-radius: var(--radius-sm);
  margin: 12px 0 14px;
  font-family: var(--font-mono);
  font-variant-numeric: tabular-nums;
  font-size: 0.8rem;
}
.metric-seg {
  display: inline-flex;
  align-items: baseline;
  gap: 6px;
  padding-right: 14px;
  white-space: nowrap;
}
.metric-seg + .metric-seg {
  padding-left: 14px;
  border-left: 1px solid var(--border-strong);
}
.metric-k {
  font-size: 10.5px;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  color: var(--ink-3);
  font-weight: 600;
}
.metric-v {
  font-weight: 650;
  color: var(--ink);
}
.metric-ok { color: var(--forest); }
.metric-warn { color: var(--crimson); }
.metric-info { color: var(--steel); }
.result-actions {
  display: flex;
  align-items: center;
  gap: 8px;
  flex-wrap: wrap;
}
.dl-link {
  border: 1px solid var(--border-strong);
  background: var(--surface);
  color: var(--ink);
  border-radius: var(--radius-sm);
  padding: 7px 12px;
  font-size: 0.8rem;
  font-weight: 600;
  text-decoration: none;
  display: inline-flex;
  align-items: center;
  gap: 7px;
}
.dl-link:hover { background: var(--surface-subtle); border-color: var(--accent); }
.dl-size {
  font-family: var(--font-mono);
  font-variant-numeric: tabular-nums;
  font-size: 0.72rem;
  color: var(--ink-3);
}
.studio-footer {
  max-width: 980px;
  margin: 0 auto;
  padding: 12px 20px 28px;
  border-top: 1px solid var(--border);
  font-family: var(--font-mono);
  font-size: 11px;
  letter-spacing: 0.04em;
  color: var(--ink-3);
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 10px;
  flex-wrap: wrap;
}
"""

_STUDIO_JS = r"""
(function () {
  "use strict";

  var cfgEl = document.getElementById("studio-config");
  var CONFIG = cfgEl ? JSON.parse(cfgEl.textContent || "{}") : {};
  var TOKEN = CONFIG.token || "";
  var MAX_UPLOAD_BYTES = Number(CONFIG.maxUploadBytes || 0);

  // Theme handling (shared key with proof.html so themes stay in sync on localhost)
  var themeBtn = document.getElementById("theme-toggle");
  function readStorage(key) {
    try { return window.localStorage.getItem(key); } catch (e) { return null; }
  }
  function writeStorage(key, val) {
    try { window.localStorage.setItem(key, val); } catch (e) {}
  }
  function currentTheme() {
    var explicit = document.documentElement.dataset.theme;
    if (explicit === "dark" || explicit === "light") { return explicit; }
    var dark = window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches;
    return dark ? "dark" : "light";
  }
  function syncThemeLabel() {
    if (!themeBtn) { return; }
    themeBtn.textContent = currentTheme() === "dark" ? "Light" : "Dark";
  }
  var savedTheme = readStorage("booyaka:theme") || readStorage("readalign:theme");
  if (savedTheme === "dark" || savedTheme === "light") {
    document.documentElement.dataset.theme = savedTheme;
  }
  syncThemeLabel();
  if (themeBtn) {
    themeBtn.addEventListener("click", function () {
      var next = currentTheme() === "dark" ? "light" : "dark";
      document.documentElement.dataset.theme = next;
      writeStorage("booyaka:theme", next);
      syncThemeLabel();
    });
  }

  // Session id for uploaded files
  function makeSessionId() {
    var chars = "abcdefghijklmnopqrstuvwxyz0123456789";
    var out = "s";
    for (var i = 0; i < 12; i += 1) {
      out += chars.charAt(Math.floor(Math.random() * chars.length));
    }
    return out;
  }
  var uploadSession = makeSessionId();
  var state = {
    mode: "build",
    inputMode: "upload",
    granularity: "sentence",
    uploads: { epub: null, audio: [] },
    uploading: false,
    activeJobId: null,
    logOffset: 0,
    pollTimer: null
  };

  function formatBytes(bytes) {
    var n = Number(bytes) || 0;
    if (n < 1024) { return n + " B"; }
    if (n < 1048576) { return (n / 1024).toFixed(1) + " KB"; }
    if (n < 1073741824) { return (n / 1048576).toFixed(1) + " MB"; }
    return (n / 1073741824).toFixed(2) + " GB";
  }

  function formatPct(value) {
    if (value === null || value === undefined || isNaN(Number(value))) { return "-"; }
    return (Number(value) * 100).toFixed(1) + "%";
  }

  function setError(message) {
    var el = document.getElementById("form-error");
    if (!el) { return; }
    if (!message) {
      el.classList.add("hidden");
      el.textContent = "";
      return;
    }
    el.textContent = message;
    el.classList.remove("hidden");
  }

  // Doctor panel toggle
  var doctorToggle = document.getElementById("doctor-toggle");
  var doctorPanel = document.getElementById("doctor-panel");
  var doctorPre = document.getElementById("doctor-pre");
  var doctorRefresh = document.getElementById("doctor-refresh");
  if (doctorToggle && doctorPanel) {
    doctorToggle.addEventListener("click", function () {
      doctorPanel.classList.toggle("hidden");
    });
  }
  if (doctorRefresh && doctorPre) {
    doctorRefresh.addEventListener("click", function () {
      fetch("/api/doctor")
        .then(function (r) { return r.json(); })
        .then(function (data) {
          if (data && data.text) { doctorPre.textContent = data.text; }
        })
        .catch(function () {});
    });
  }

  // Mode switcher (Build vs Proof)
  var modeButtons = Array.prototype.slice.call(document.querySelectorAll("[data-mode]"));
  var buildOnlyEls = Array.prototype.slice.call(document.querySelectorAll(".build-only"));
  var proofOnlyEls = Array.prototype.slice.call(document.querySelectorAll(".proof-only"));
  var modeSubtitle = document.getElementById("mode-subtitle");
  var runBtn = document.getElementById("run-btn");

  function setMode(mode) {
    state.mode = mode;
    modeButtons.forEach(function (btn) {
      var active = btn.dataset.mode === mode;
      btn.classList.toggle("active", active);
      btn.setAttribute("aria-selected", active ? "true" : "false");
    });
    buildOnlyEls.forEach(function (el) { el.classList.toggle("hidden", mode !== "build"); });
    proofOnlyEls.forEach(function (el) { el.classList.toggle("hidden", mode !== "proof"); });
    if (modeSubtitle) {
      modeSubtitle.textContent = mode === "build"
        ? "Align your ebook and audiobook into a single EPUB 3 with Media Overlays."
        : "Compare narration against your ebook and export pickup sheets and DAW markers.";
    }
    if (runBtn) {
      runBtn.textContent = mode === "build" ? "Build Read-Along EPUB" : "Proof Audiobook";
    }
    updateRunReady();
  }
  modeButtons.forEach(function (btn) {
    btn.addEventListener("click", function () { setMode(btn.dataset.mode || "build"); });
  });

  // Input mode switcher (Upload vs Local Paths)
  var inputModeBtns = Array.prototype.slice.call(document.querySelectorAll("[data-input-mode]"));
  var uploadWrap = document.getElementById("input-upload-wrap");
  var localWrap = document.getElementById("input-local-wrap");
  var localEpubInput = document.getElementById("local-epub");
  var localAudioInput = document.getElementById("local-audio");

  function setInputMode(mode) {
    state.inputMode = mode;
    inputModeBtns.forEach(function (btn) {
      btn.classList.toggle("active", btn.dataset.inputMode === mode);
    });
    if (uploadWrap) { uploadWrap.classList.toggle("hidden", mode !== "upload"); }
    if (localWrap) { localWrap.classList.toggle("hidden", mode !== "local"); }
    setError("");
    updateRunReady();
  }
  inputModeBtns.forEach(function (btn) {
    btn.addEventListener("click", function () { setInputMode(btn.dataset.inputMode || "upload"); });
  });
  if (localEpubInput) { localEpubInput.addEventListener("input", updateRunReady); }
  if (localAudioInput) { localAudioInput.addEventListener("input", updateRunReady); }

  // Granularity segmented buttons
  var granBtns = Array.prototype.slice.call(document.querySelectorAll("[data-granularity]"));
  granBtns.forEach(function (btn) {
    btn.addEventListener("click", function () {
      state.granularity = btn.dataset.granularity || "sentence";
      granBtns.forEach(function (other) {
        other.classList.toggle("active", other.dataset.granularity === state.granularity);
      });
    });
  });

  function updateRunReady() {
    if (!runBtn) { return; }
    var ready = false;
    if (state.inputMode === "upload") {
      ready = Boolean(state.uploads.epub) && state.uploads.audio.length > 0 && !state.uploading;
    } else {
      ready = Boolean(
        localEpubInput && localEpubInput.value.trim() &&
        localAudioInput && localAudioInput.value.trim()
      );
    }
    var hintEl = document.getElementById("run-hint");
    if (CONFIG.envReady === false) {
      runBtn.disabled = true;
      if (hintEl) {
        hintEl.textContent = "Install required tools shown in Environment before running.";
      }
      return;
    }
    runBtn.disabled = !ready;
    if (hintEl) {
      if (state.uploading) {
        hintEl.textContent = "Uploading files...";
      } else if (!ready) {
        hintEl.textContent = state.inputMode === "upload"
          ? "Add an EPUB and at least one audio file to begin."
          : "Enter both EPUB and audio paths to begin.";
      } else {
        hintEl.textContent = "Runs locally on this machine. Files never leave your computer.";
      }
    }
  }

  // Upload list rendering
  function renderUploadList(kind) {
    var listEl = document.getElementById(kind === "epub" ? "epub-file-list" : "audio-file-list");
    if (!listEl) { return; }
    listEl.innerHTML = "";
    var items = kind === "epub"
      ? (state.uploads.epub ? [state.uploads.epub] : [])
      : state.uploads.audio;
    items.forEach(function (item) {
      var chip = document.createElement("div");
      chip.className = "file-chip";
      var nameSpan = document.createElement("span");
      nameSpan.className = "file-name";
      nameSpan.textContent = item.name;
      var metaSpan = document.createElement("span");
      metaSpan.className = "file-meta";
      var sizeSpan = document.createElement("span");
      sizeSpan.textContent = formatBytes(item.size);
      var rmBtn = document.createElement("button");
      rmBtn.type = "button";
      rmBtn.className = "chip-remove";
      rmBtn.title = "Remove";
      rmBtn.textContent = "x";
      rmBtn.addEventListener("click", function (ev) {
        ev.stopPropagation();
        removeUpload(kind, item.name);
      });
      metaSpan.appendChild(sizeSpan);
      metaSpan.appendChild(rmBtn);
      chip.appendChild(nameSpan);
      chip.appendChild(metaSpan);
      listEl.appendChild(chip);
    });
  }

  function removeUpload(kind, name) {
    fetch("/api/upload/remove", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        "X-ReadAlign-Token": TOKEN
      },
      body: JSON.stringify({ session: uploadSession, kind: kind, name: name })
    })
      .then(function (r) { return r.json(); })
      .then(function (data) {
        if (data && data.ok) {
          state.uploads.epub = data.epub || null;
          state.uploads.audio = data.audio || [];
          renderUploadList("epub");
          renderUploadList("audio");
          updateRunReady();
        }
      })
      .catch(function () {});
  }

  function uploadSingleFile(kind, file, onProgress) {
    return new Promise(function (resolve, reject) {
      if (MAX_UPLOAD_BYTES && file.size > MAX_UPLOAD_BYTES) {
        var msg = "File exceeds upload size limit (" + formatBytes(MAX_UPLOAD_BYTES) + ").";
        reject(new Error(msg));
        return;
      }
      var xhr = new XMLHttpRequest();
      var url = "/api/upload?session=" + encodeURIComponent(uploadSession) +
        "&kind=" + encodeURIComponent(kind) +
        "&name=" + encodeURIComponent(file.name);
      xhr.open("POST", url, true);
      xhr.setRequestHeader("X-ReadAlign-Token", TOKEN);
      xhr.setRequestHeader("Content-Type", "application/octet-stream");
      xhr.upload.onprogress = function (ev) {
        if (ev.lengthComputable && onProgress) {
          onProgress(ev.loaded / Math.max(ev.total, 1));
        }
      };
      xhr.onload = function () {
        var payload = {};
        try { payload = JSON.parse(xhr.responseText || "{}"); } catch (e) {}
        if (xhr.status >= 200 && xhr.status < 300) {
          resolve(payload);
        } else {
          reject(new Error(payload.error || ("Upload failed (" + xhr.status + ").")));
        }
      };
      xhr.onerror = function () {
        reject(new Error("Network error while uploading " + file.name));
      };
      xhr.send(file);
    });
  }

  function handleSelectedFiles(kind, fileList) {
    var files = Array.prototype.slice.call(fileList || []);
    if (!files.length) { return; }
    if (kind === "epub") { files = [files[0]]; }
    setError("");
    state.uploading = true;
    updateRunReady();
    var barWrap = document.getElementById(kind + "-progress");
    var barFill = document.getElementById(kind + "-progress-fill");
    if (barWrap) { barWrap.classList.remove("hidden"); }

    var idx = 0;
    function next() {
      if (idx >= files.length) {
        state.uploading = false;
        if (barWrap) { barWrap.classList.add("hidden"); }
        if (barFill) { barFill.style.width = "0%"; }
        updateRunReady();
        return;
      }
      var file = files[idx];
      idx += 1;
      uploadSingleFile(kind, file, function (frac) {
        if (barFill) {
          var overall = ((idx - 1 + frac) / files.length) * 100;
          barFill.style.width = overall.toFixed(1) + "%";
        }
      })
        .then(function (data) {
          state.uploads.epub = data.epub || null;
          state.uploads.audio = data.audio || [];
          renderUploadList("epub");
          renderUploadList("audio");
          next();
        })
        .catch(function (err) {
          state.uploading = false;
          if (barWrap) { barWrap.classList.add("hidden"); }
          if (barFill) { barFill.style.width = "0%"; }
          setError(err && err.message ? err.message : "Upload failed.");
          updateRunReady();
        });
    }
    next();
  }

  function wireDropZone(zoneId, inputId, kind) {
    var zone = document.getElementById(zoneId);
    var input = document.getElementById(inputId);
    if (!zone || !input) { return; }
    zone.addEventListener("click", function (ev) {
      if (ev.target && ev.target.closest && ev.target.closest(".chip-remove")) { return; }
      input.click();
    });
    zone.addEventListener("keydown", function (ev) {
      if (ev.key === "Enter" || ev.key === " ") {
        ev.preventDefault();
        input.click();
      }
    });
    input.addEventListener("change", function () {
      if (input.files && input.files.length) {
        handleSelectedFiles(kind, input.files);
        input.value = "";
      }
    });
    ["dragenter", "dragover"].forEach(function (evName) {
      zone.addEventListener(evName, function (ev) {
        ev.preventDefault();
        zone.classList.add("drag-over");
      });
    });
    ["dragleave", "drop"].forEach(function (evName) {
      zone.addEventListener(evName, function (ev) {
        ev.preventDefault();
        zone.classList.remove("drag-over");
      });
    });
    zone.addEventListener("drop", function (ev) {
      if (ev.dataTransfer && ev.dataTransfer.files && ev.dataTransfer.files.length) {
        handleSelectedFiles(kind, ev.dataTransfer.files);
      }
    });
  }
  wireDropZone("drop-epub", "input-epub", "epub");
  wireDropZone("drop-audio", "input-audio", "audio");

  // Job submission & live polling
  var jobCard = document.getElementById("job-card");
  var jobStatusEl = document.getElementById("job-status-pill");
  var jobCalloutEl = document.getElementById("job-callout");
  var jobMetaEl = document.getElementById("job-meta");
  var jobLogEl = document.getElementById("job-log");
  var jobAlertEl = document.getElementById("job-alert");
  var resultPanel = document.getElementById("result-panel");
  var resultMetricsEl = document.getElementById("result-metrics");
  var resultActionsEl = document.getElementById("result-actions");

  function statusClass(status) {
    if (status === "succeeded") { return "pill pill-ok"; }
    if (status === "completed_with_warnings") { return "pill pill-warn"; }
    if (status === "failed") { return "pill pill-err"; }
    if (status === "running") { return "pill pill-info"; }
    return "pill";
  }

  function statusLabel(status) {
    if (status === "queued") { return "Queued"; }
    if (status === "running") { return "Running"; }
    if (status === "succeeded") { return "Complete"; }
    if (status === "completed_with_warnings") { return "Complete with warnings"; }
    if (status === "failed") { return "Failed"; }
    return status || "Unknown";
  }

  function setStatusPill(el, status) {
    if (!el) { return; }
    el.className = statusClass(status);
    el.textContent = "";
    var dot = document.createElement("span");
    dot.className = "pill-dot";
    el.appendChild(dot);
    el.appendChild(document.createTextNode(statusLabel(status)));
  }

  function updateJobCallout(job) {
    if (!jobCalloutEl) { return; }
    if (job.status === "queued") {
      jobCalloutEl.className = "status-callout";
      jobCalloutEl.textContent = "Queued for local execution on this machine.";
    } else if (job.status === "running") {
      jobCalloutEl.className = "status-callout";
      jobCalloutEl.textContent = job.mode === "build"
        ? "Aligning manuscript and narration locally. Live output streams below."
        : "Analyzing narration discrepancies locally. Live output streams below.";
    } else if (job.status === "succeeded") {
      jobCalloutEl.className = "status-callout callout-ok";
      jobCalloutEl.textContent = job.mode === "build"
        ? "Read-Along EPUB built locally. Review metrics and artifacts below."
        : "Proofing bundle ready. Open the workbench or download artifacts below.";
    } else if (job.status === "completed_with_warnings") {
      jobCalloutEl.className = "status-callout callout-warn";
      jobCalloutEl.textContent = "Finished with alignment warnings. Inspect the proofing report.";
    } else if (job.status === "failed") {
      jobCalloutEl.className = "status-callout callout-err";
      jobCalloutEl.textContent = "Execution stopped with an error. Check details below.";
    }
  }

  function addMetric(parent, value, label, cls) {
    var seg = document.createElement("span");
    seg.className = "metric-seg";
    var v = document.createElement("span");
    v.className = "metric-v" + (cls ? " " + cls : "");
    v.textContent = value;
    seg.appendChild(v);
    if (label) {
      var k = document.createElement("span");
      k.className = "metric-k";
      k.textContent = label;
      seg.appendChild(k);
    }
    parent.appendChild(seg);
  }

  function renderResult(job) {
    if (!resultPanel || !resultMetricsEl || !resultActionsEl) { return; }
    resultMetricsEl.innerHTML = "";
    resultActionsEl.innerHTML = "";
    var m = job.metrics || {};
    if (job.mode === "build") {
      if (m.coverage_rate !== undefined && m.coverage_rate !== null) {
        addMetric(resultMetricsEl, formatPct(m.coverage_rate), "TIMED", "metric-ok");
      }
      if (m.token_match_rate !== undefined && m.token_match_rate !== null) {
        addMetric(resultMetricsEl, formatPct(m.token_match_rate), "MATCH", "");
      }
      if (m.max_drift !== undefined && m.max_drift !== null) {
        var driftCls = m.within_threshold === false ? "metric-warn" : "metric-ok";
        addMetric(resultMetricsEl, Number(m.max_drift).toFixed(2) + "s", "MAX DRIFT", driftCls);
      }
      if (m.device) {
        addMetric(resultMetricsEl, String(m.device).toUpperCase(), "", "metric-info");
      }
      addMetric(resultMetricsEl, Number(job.elapsed_seconds || 0).toFixed(1) + "s", "", "");
    } else {
      addMetric(resultMetricsEl, String(m.total_issues || 0), "ISSUES", "");
      addMetric(resultMetricsEl, String(m.omission || 0), "OMISSIONS", "");
      addMetric(resultMetricsEl, String(m.substitution || 0), "SUBSTITUTIONS", "");
      addMetric(resultMetricsEl, String(m.insertion || 0), "INSERTIONS", "");
      addMetric(resultMetricsEl, String(m.long_pause || 0), "PAUSES", "");
      if (m.coverage_rate !== undefined && m.coverage_rate !== null) {
        addMetric(resultMetricsEl, formatPct(m.coverage_rate), "TIMED", "metric-ok");
      }
    }

    if (job.proof_url) {
      var openBtn = document.createElement("a");
      openBtn.href = job.proof_url;
      openBtn.target = "_blank";
      openBtn.rel = "noopener";
      openBtn.className = "btn-primary";
      openBtn.textContent = "Open Proofing & Read-Along Workbench";
      resultActionsEl.appendChild(openBtn);
    }

    (job.artifacts || []).forEach(function (art) {
      if (art.kind === "proof_html") { return; }
      var link = document.createElement("a");
      link.href = art.download_url || art.url;
      link.className = "dl-link";
      link.setAttribute("download", art.filename || "");
      var label = document.createElement("span");
      label.textContent = art.label || art.filename;
      var sz = document.createElement("span");
      sz.className = "dl-size";
      sz.textContent = formatBytes(art.size);
      link.appendChild(label);
      link.appendChild(sz);
      resultActionsEl.appendChild(link);
    });

    resultPanel.classList.remove("hidden");
  }

  function pollJob() {
    if (!state.activeJobId) { return; }
    fetch("/api/jobs/" + encodeURIComponent(state.activeJobId) + "?since=" + state.logOffset)
      .then(function (r) { return r.json(); })
      .then(function (job) {
        if (!job || !job.id) { return; }
        if (jobStatusEl) {
          setStatusPill(jobStatusEl, job.status);
        }
        updateJobCallout(job);
        if (jobMetaEl) {
          jobMetaEl.textContent = job.mode.toUpperCase() + "  |  " +
            Number(job.elapsed_seconds || 0).toFixed(1) + "s";
        }
        if (job.logs && job.logs.length && jobLogEl) {
          var prefix = state.logOffset > 0 ? "\n" : "";
          jobLogEl.textContent += prefix + job.logs.join("\n");
          jobLogEl.scrollTop = jobLogEl.scrollHeight;
          state.logOffset = Number(job.log_total || (state.logOffset + job.logs.length));
        }

        if (job.status === "queued" || job.status === "running") {
          state.pollTimer = window.setTimeout(pollJob, 650);
          return;
        }

        if (jobAlertEl) {
          if (job.error) {
            jobAlertEl.className = "inline-alert alert-err";
            jobAlertEl.textContent = job.error;
            jobAlertEl.classList.remove("hidden");
          } else if (job.warning) {
            jobAlertEl.className = "inline-alert alert-warn";
            jobAlertEl.textContent = job.warning;
            jobAlertEl.classList.remove("hidden");
          } else {
            jobAlertEl.classList.add("hidden");
          }
        }
        if (job.status === "succeeded" || job.status === "completed_with_warnings") {
          renderResult(job);
        }
        updateRunReady();
      })
      .catch(function () {
        state.pollTimer = window.setTimeout(pollJob, 1500);
      });
  }

  function startJob() {
    setError("");
    if (state.pollTimer) {
      window.clearTimeout(state.pollTimer);
      state.pollTimer = null;
    }
    var payload = {
      mode: state.mode,
      input_mode: state.inputMode,
      session: uploadSession,
      epub_path: localEpubInput ? localEpubInput.value.trim() : "",
      audio_path: localAudioInput ? localAudioInput.value.trim() : "",
      out_dir: (document.getElementById("local-out") || {}).value || "",
      model: (document.getElementById("opt-model") || {}).value || "large-v3-turbo",
      granularity: state.granularity,
      preset: (document.getElementById("opt-preset") || {}).value || "standard",
      proof_report: Boolean((document.getElementById("opt-proof-report") || {}).checked),
      language: ((document.getElementById("opt-language") || {}).value || "").trim(),
      daw: (document.getElementById("opt-daw") || {}).value || "reaper",
      long_pause_seconds: Number((document.getElementById("opt-pause") || {}).value || 2.5),
      skip_doc: ((document.getElementById("opt-skip-doc") || {}).value || "").trim(),
      batch_size: Number((document.getElementById("opt-batch-size") || {}).value || 1),
      include_low_confidence: Boolean((document.getElementById("opt-low-conf") || {}).checked)
    };

    if (runBtn) { runBtn.disabled = true; }
    fetch("/api/jobs", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        "X-ReadAlign-Token": TOKEN
      },
      body: JSON.stringify(payload)
    })
      .then(function (r) {
        return r.json().then(function (data) { return { ok: r.ok, data: data }; });
      })
      .then(function (res) {
        if (!res.ok) {
          setError((res.data && res.data.error) || "Could not start job.");
          updateRunReady();
          return;
        }
        state.activeJobId = res.data.id;
        state.logOffset = 0;
        if (jobCard) { jobCard.classList.remove("hidden"); }
        if (resultPanel) { resultPanel.classList.add("hidden"); }
        if (jobAlertEl) { jobAlertEl.classList.add("hidden"); }
        if (jobLogEl) { jobLogEl.textContent = ""; }
        if (jobStatusEl) {
          setStatusPill(jobStatusEl, "queued");
        }
        updateJobCallout({ status: "queued", mode: state.mode });
        pollJob();
      })
      .catch(function (err) {
        setError(err && err.message ? err.message : "Failed to submit job.");
        updateRunReady();
      });
  }

  if (runBtn) {
    runBtn.addEventListener("click", startJob);
  }

  setMode("build");
  setInputMode("upload");
  updateRunReady();
})();
"""


def render_studio_html(
    *,
    session_token: str,
    doctor_info: dict[str, Any],
    max_upload_bytes: int = DEFAULT_MAX_UPLOAD_BYTES,
) -> str:
    """Render the zero-dependency Studio Web Workbench HTML page."""
    accel = doctor_info.get("accelerator") or {}
    accel_device = accel.get("device", "cpu")
    accel_label = accel.get("label") or "CPU mode"
    if accel_device in {"cuda", "mlx"}:
        accel_pill_cls = "pill pill-ok"
    elif accel.get("warning"):
        accel_pill_cls = "pill pill-warn"
    else:
        accel_pill_cls = "pill"

    ffmpeg_ok = bool((doctor_info.get("ffmpeg") or {}).get("ok")) and bool(
        (doctor_info.get("ffprobe") or {}).get("ok")
    )
    ffmpeg_pill_cls = "pill pill-ok" if ffmpeg_ok else "pill pill-err"
    ffmpeg_label = "ffmpeg ok" if ffmpeg_ok else "ffmpeg missing"

    doctor_text = format_doctor_report(doctor_info)
    audio_accept = ",".join(sorted(AUDIO_EXTENSIONS))
    config_payload = {
        "token": session_token,
        "maxUploadBytes": max_upload_bytes,
        "envReady": bool(doctor_info.get("ok")),
    }

    return (
        "<!doctype html>\n"
        '<html lang="en">\n'
        "<head>\n"
        '<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
        "<title>readalign Studio</title>\n"
        f"<style>{_STUDIO_CSS}</style>\n"
        "</head>\n"
        "<body>\n"
        '<header class="studio-header">\n'
        '<div class="header-inner">\n'
        '<div class="brand">'
        '<span class="brand-mark" aria-hidden="true"></span>'
        "<h1>readalign Studio</h1>"
        f'<span class="brand-ver">v{html.escape(__version__)}</span>'
        "</div>\n"
        '<div class="header-right">\n'
        f'<span class="{accel_pill_cls}" title="{html.escape(str(accel.get("detail") or ""))}">'
        f'<span class="pill-dot"></span>{html.escape(str(accel_label))}</span>\n'
        f'<span class="{ffmpeg_pill_cls}">'
        f'<span class="pill-dot"></span>{html.escape(ffmpeg_label)}</span>\n'
        '<button type="button" class="hdr-btn" id="doctor-toggle">Environment</button>\n'
        '<button type="button" class="hdr-btn" id="theme-toggle" '
        'title="Switch light/dark theme">Dark</button>\n'
        "</div>\n"
        "</div>\n"
        "</header>\n"
        '<main class="main-wrap">\n'
        '<section id="doctor-panel" class="doctor-panel hidden" aria-label="Environment check">\n'
        '<div class="doctor-head">'
        "<h2>00 \u00b7 ENVIRONMENT DIAGNOSTICS</h2>"
        '<button type="button" class="hdr-btn" id="doctor-refresh">Re-check</button>'
        "</div>\n"
        f'<pre class="doctor-pre" id="doctor-pre">{html.escape(doctor_text)}</pre>\n'
        "</section>\n"
        '<div class="mode-bar">\n'
        '<div class="seg-tabs" role="tablist" aria-label="Studio workflow">\n'
        '<button type="button" class="seg-tab active" role="tab" aria-selected="true" '
        'data-mode="build">Build Read-Along EPUB</button>\n'
        '<button type="button" class="seg-tab" role="tab" aria-selected="false" '
        'data-mode="proof">Proof Audiobook</button>\n'
        "</div>\n"
        '<p class="mode-subtitle" id="mode-subtitle">'
        "Align your ebook and audiobook into a single EPUB 3 with Media Overlays.</p>\n"
        "</div>\n"
        '<section class="card" aria-label="Book and audio inputs">\n'
        '<div class="card-head">\n'
        '<h2 class="card-title">01 \u00b7 INPUTS</h2>\n'
        '<div class="input-mode-toggle" role="group" aria-label="Input method">\n'
        '<button type="button" class="input-mode-btn active" data-input-mode="upload">'
        "Upload files</button>\n"
        '<button type="button" class="input-mode-btn" data-input-mode="local">'
        "Local paths</button>\n"
        "</div>\n"
        "</div>\n"
        '<div id="input-upload-wrap">\n'
        '<div class="drop-grid">\n'
        '<div class="drop-zone" id="drop-epub" tabindex="0" role="button" '
        'aria-label="Upload EPUB file">\n'
        '<div class="drop-label">Ebook (.epub)</div>\n'
        '<div class="drop-hint">Drag and drop a DRM-free EPUB here, or click to browse.</div>\n'
        '<input type="file" id="input-epub" accept=".epub" class="hidden">\n'
        '<div class="progress-track hidden" id="epub-progress">'
        '<div class="progress-fill" id="epub-progress-fill"></div></div>\n'
        '<div class="file-list" id="epub-file-list"></div>\n'
        "</div>\n"
        '<div class="drop-zone" id="drop-audio" tabindex="0" role="button" '
        'aria-label="Upload audiobook files">\n'
        '<div class="drop-label">Audiobook (.mp3, .m4b, .m4a, .opus, .wav, .flac)</div>\n'
        '<div class="drop-hint">Drop one file or multiple numbered chapter files.</div>\n'
        f'<input type="file" id="input-audio" accept="{html.escape(audio_accept)}" '
        'multiple class="hidden">\n'
        '<div class="progress-track hidden" id="audio-progress">'
        '<div class="progress-fill" id="audio-progress-fill"></div></div>\n'
        '<div class="file-list" id="audio-file-list"></div>\n'
        "</div>\n"
        "</div>\n"
        "</div>\n"
        '<div id="input-local-wrap" class="local-grid hidden">\n'
        '<div class="field">'
        '<label for="local-epub">Local EPUB file path</label>'
        '<input type="text" id="local-epub" class="text-input" '
        'placeholder="e.g. D:\\Books\\my-book.epub or /Users/you/Books/my-book.epub">'
        "</div>\n"
        '<div class="field">'
        '<label for="local-audio">Local audio file or folder path</label>'
        '<input type="text" id="local-audio" class="text-input" '
        'placeholder="e.g. D:\\Audiobooks\\MyBook\\ (folder or single .m4b/.mp3)">'
        '<span class="field-help">Reads directly from disk without copying large files.</span>'
        "</div>\n"
        '<div class="field">'
        '<label for="local-out">Output folder (optional)</label>'
        '<input type="text" id="local-out" class="text-input" '
        'placeholder="Leave blank to save in a temporary Studio job folder">'
        "</div>\n"
        "</div>\n"
        "</section>\n"
        '<section class="card" aria-label="Configuration">\n'
        '<div class="card-head"><h2 class="card-title">02 \u00b7 CONFIGURATION</h2></div>\n'
        '<div class="preset-grid">\n'
        '<div class="field">'
        '<label for="opt-model">Transcription model</label>'
        '<select id="opt-model" class="select-input">'
        '<option value="large-v3-turbo" selected>Recommended (large-v3-turbo)</option>'
        '<option value="small">Fast (small)</option>'
        '<option value="tiny.en">Quick test (tiny.en)</option>'
        "</select>"
        "</div>\n"
        '<div class="field build-only">'
        '<label for="opt-preset">Format preset</label>'
        '<select id="opt-preset" class="select-input">'
        '<option value="standard" selected>Standard EPUB 3.3</option>'
        '<option value="apple-books">Apple Books Read Aloud + Accessibility 1.1</option>'
        "</select>"
        "</div>\n"
        '<div class="field build-only">'
        "<label>Highlighting</label>"
        '<div class="choice-row">'
        '<button type="button" class="choice-btn active" data-granularity="sentence">'
        "Sentence</button>"
        '<button type="button" class="choice-btn" data-granularity="word">'
        "Word-by-word</button>"
        "</div>"
        "</div>\n"
        "</div>\n"
        '<label class="check-row build-only">'
        '<input type="checkbox" id="opt-proof-report" checked>'
        "<span>Generate interactive proofing and read-along report</span>"
        "</label>\n"
        '<details class="advanced">\n'
        "<summary>Advanced options</summary>\n"
        '<div class="adv-grid">\n'
        '<div class="field">'
        '<label for="opt-language">Language (optional)</label>'
        '<input type="text" id="opt-language" class="text-input" '
        'placeholder="Auto-detect (e.g. en, es, fr)">'
        "</div>\n"
        '<div class="field">'
        '<label for="opt-daw">DAW marker format</label>'
        '<select id="opt-daw" class="select-input">'
        '<option value="reaper" selected>Reaper (.csv)</option>'
        '<option value="audition">Adobe Audition (.csv)</option>'
        '<option value="protools">Pro Tools (.txt)</option>'
        "</select>"
        "</div>\n"
        '<div class="field">'
        '<label for="opt-pause">Long-pause threshold (seconds)</label>'
        '<input type="number" id="opt-pause" class="text-input" '
        'value="2.5" min="0.5" max="30" step="0.5">'
        "</div>\n"
        '<div class="field">'
        '<label for="opt-skip-doc">Skip documents (comma-separated globs)</label>'
        '<input type="text" id="opt-skip-doc" class="text-input" '
        'placeholder="e.g. cover.xhtml, toc.xhtml">'
        "</div>\n"
        '<div class="field">'
        '<label for="opt-batch-size">Whisper batch size</label>'
        '<input type="number" id="opt-batch-size" class="text-input" '
        'value="1" min="1" max="32" step="1">'
        "</div>\n"
        '<div class="field">'
        "<label>Confidence filtering</label>"
        '<label class="check-row check-row-tight">'
        '<input type="checkbox" id="opt-low-conf">'
        "<span>Include low-confidence ASR findings</span>"
        "</label>"
        "</div>\n"
        "</div>\n"
        "</details>\n"
        '<div class="inline-alert alert-err hidden" id="form-error" role="alert"></div>\n'
        '<div class="action-row">\n'
        '<button type="button" class="btn-primary" id="run-btn" disabled>'
        "Build Read-Along EPUB</button>\n"
        '<span class="field-help" id="run-hint"></span>\n'
        "</div>\n"
        "</section>\n"
        '<section class="card hidden" id="job-card" aria-label="Execution progress and results">\n'
        '<div class="job-head">\n'
        '<div class="job-head-left">'
        '<h2 class="card-title">03 \u00b7 EXECUTION</h2>'
        '<span class="pill" id="job-status-pill"><span class="pill-dot"></span>Queued</span>'
        "</div>\n"
        '<span class="job-meta" id="job-meta"></span>\n'
        "</div>\n"
        '<div class="status-callout" id="job-callout">Queued for local execution.</div>\n'
        '<pre class="log-box" id="job-log"></pre>\n'
        '<div class="inline-alert hidden" id="job-alert" role="alert"></div>\n'
        '<div id="result-panel" class="hidden">\n'
        '<div class="metric-bar" id="result-metrics" aria-label="Execution metrics"></div>\n'
        '<div class="result-actions" id="result-actions"></div>\n'
        "</div>\n"
        "</section>\n"
        "</main>\n"
        '<footer class="studio-footer">'
        "<span>Booyaka101 \u00b7 Local-first, zero upload</span>"
        f"<span>readalign v{html.escape(__version__)}</span>"
        "</footer>\n"
        '<script id="studio-config" type="application/json">'
        f"{_json_for_script(config_payload)}</script>\n"
        f"<script>{_STUDIO_JS}</script>\n"
        "</body>\n"
        "</html>\n"
    )
