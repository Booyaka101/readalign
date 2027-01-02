"""Zero-dependency local Studio Web Workbench and Range-capable proof report server.

Serves a self-contained Booyaka Instrument v3 (Pure Paper / Crisp Obsidian + Signal Terracotta)
workbench strictly on loopback (``127.0.0.1``) with CSRF token protection, streaming binary
uploads, background job execution, and full HTTP ``206 Partial Content`` byte-range support so
HTML5 ``<audio>`` seeking works on every OS and browser.
"""

from __future__ import annotations

import contextlib
import hmac
import html
import json
import math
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
from .api import (
    BuildOptions,
    PatchOptions,
    ProofOptions,
    build_book,
    check_book,
    patch_book,
    proof_book,
)
from .audio import AUDIO_EXTENSIONS, DRM_EXTENSIONS, natural_key
from .doctor import diagnose_environment, format_doctor_report
from .errors import InputError, ReadAlignError
from .fs import atomic_output, ensure_directory, is_within
from .package import build_highlight_css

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


def _strip_outer_quotes(raw: str) -> str:
    cleaned = raw.strip()
    if len(cleaned) >= 2 and cleaned[0] == cleaned[-1] and cleaned[0] in {'"', "'"}:
        return cleaned[1:-1].strip()
    return cleaned


def _parse_choice(
    payload: dict[str, Any], key: str, allowed: tuple[str, ...], default: str
) -> str:
    raw = str(payload.get(key) or default).strip().lower() or default
    if raw not in allowed:
        choices = ", ".join(allowed)
        raise InputError(f"{key} must be one of: {choices}.")
    return raw


def _parse_bounded_float(
    payload: dict[str, Any],
    key: str,
    default: float,
    *,
    min_value: float | None = None,
    max_value: float | None = None,
    strict_min: bool = False,
) -> float:
    raw = payload.get(key, default)
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return default
    if isinstance(raw, bool):
        raise InputError(f"{key} must be a number.")
    try:
        value = float(raw)
    except (TypeError, ValueError) as exc:
        raise InputError(f"{key} must be a number.") from exc
    if not math.isfinite(value):
        raise InputError(f"{key} must be a finite number.")
    if min_value is not None and (value <= min_value if strict_min else value < min_value):
        qualifier = "positive" if (strict_min and min_value == 0) else f">= {min_value}"
        raise InputError(f"{key} must be {qualifier}.")
    if max_value is not None and value > max_value:
        raise InputError(f"{key} must be <= {max_value}.")
    return value


def _parse_positive_int(payload: dict[str, Any], key: str, default: int) -> int:
    raw = payload.get(key, default)
    if isinstance(raw, bool):
        raise InputError(f"{key} must be a positive integer.")
    try:
        value = int(raw)
    except (TypeError, ValueError) as exc:
        raise InputError(f"{key} must be a positive integer.") from exc
    if isinstance(raw, float) and not raw.is_integer():
        raise InputError(f"{key} must be a positive integer.")
    if value < 1:
        raise InputError(f"{key} must be a positive integer.")
    return value


def _parse_preset(payload: dict[str, Any], *, key: str = "preset") -> tuple[str | None, bool]:
    preset_raw = str(payload.get(key) or "standard").strip().lower()
    if preset_raw in {"standard", "", "none"}:
        return None, bool(payload.get("accessibility_metadata", False))
    if preset_raw == "apple-books":
        return "apple-books", True
    raise InputError(f"Unsupported format preset '{preset_raw}'.")


def _resolve_local_path(
    raw_value: Any,
    label: str,
    *,
    required: bool = True,
    expect_file: bool = False,
    suffix: str | None = None,
) -> str | None:
    cleaned = _strip_outer_quotes(str(raw_value or ""))
    if not cleaned:
        if required:
            raise InputError(f"Enter the local path to {label}.")
        return None
    resolved = os.path.abspath(os.path.expanduser(cleaned))
    if expect_file:
        if not os.path.isfile(resolved):
            raise InputError(f"{label} file not found: {resolved}")
    elif not os.path.exists(resolved):
        raise InputError(f"{label} path not found: {resolved}")
    if suffix and os.path.splitext(resolved)[1].lower() != suffix:
        raise InputError(
            f"Expected a {suffix} file for {label}, got '{os.path.basename(resolved)}'."
        )
    return resolved


def _parse_common_package_options(payload: dict[str, Any]) -> dict[str, Any]:
    granularity = _parse_choice(payload, "granularity", ("sentence", "word"), "sentence")
    preset, a11y = _parse_preset(payload)
    audio_format = _parse_choice(payload, "audio_format", ("auto", "mp3", "aac"), "auto")
    split_chapters = _parse_choice(
        payload, "split_chapters", ("auto", "always", "never"), "auto"
    )
    max_track_minutes = _parse_bounded_float(
        payload, "max_track_minutes", 45.0, min_value=0.0
    )
    highlight_color = str(payload.get("highlight_color") or "").strip() or None
    if highlight_color is not None:
        build_highlight_css(color=highlight_color)
    narrator = str(payload.get("narrator") or "").strip() or None
    language = str(payload.get("language") or "").strip() or None
    raw_skip = payload.get("skip_doc")
    if raw_skip is None:
        raw_skip = payload.get("skip_docs")
    skip_doc = _parse_skip_docs(raw_skip)
    return {
        "granularity": granularity,
        "preset": preset,
        "accessibility_metadata": a11y,
        "audio_format": audio_format,
        "split_chapters": split_chapters,
        "max_track_minutes": max_track_minutes,
        "highlight_color": highlight_color,
        "narrator": narrator,
        "language": language,
        "skip_doc": skip_doc,
    }


def _resolve_coverage_rate(cov: dict[str, Any]) -> float | None:
    rate = cov.get("coverage_rate")
    if rate is not None:
        return rate
    aligned = cov.get("aligned")
    sentences = cov.get("sentences")
    if (
        isinstance(sentences, (int, float))
        and not isinstance(sentences, bool)
        and sentences > 0
        and isinstance(aligned, (int, float))
        and not isinstance(aligned, bool)
    ):
        return aligned / sentences
    return None


def _extract_build_metrics(report: dict[str, Any] | None) -> dict[str, Any]:
    if not isinstance(report, dict):
        return {}
    cov = report.get("coverage") or {}
    drift = report.get("drift") or {}
    asr = report.get("asr") or {}
    inp = report.get("input") or {}
    return {
        "title": inp.get("title") or "",
        "coverage_rate": _resolve_coverage_rate(cov),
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
        "coverage_rate": _resolve_coverage_rate(cov),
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


def _detect_aesop_sample(sample_dir: str | None = None) -> dict[str, Any]:
    """Detect whether the bundled ``examples/aesop`` sample exists on disk."""
    candidates: list[Path] = []
    if sample_dir is not None:
        candidates.append(Path(sample_dir))
    else:
        candidates.append(Path.cwd() / "examples" / "aesop")
        repo_root = Path(__file__).resolve().parents[2]
        candidates.append(repo_root / "examples" / "aesop")

    seen: set[str] = set()
    for base in candidates:
        try:
            resolved = base.resolve()
        except OSError:
            continue
        key = os.path.normcase(str(resolved))
        if key in seen:
            continue
        seen.add(key)
        if not resolved.is_dir():
            continue
        epub_path = resolved / "aesop-two-fables.epub"
        if not epub_path.is_file():
            epubs = sorted(
                p for p in resolved.iterdir() if p.is_file() and p.suffix.lower() == ".epub"
            )
            epub_path = epubs[0] if epubs else None
        audio_path = resolved / "aesop-section-37.mp3"
        if not audio_path.is_file():
            audios = sorted(
                p
                for p in resolved.iterdir()
                if p.is_file() and p.suffix.lower() in AUDIO_EXTENSIONS
            )
            audio_path = audios[0] if audios else None
        if epub_path and epub_path.is_file() and audio_path and audio_path.is_file():
            return {
                "available": True,
                "label": "Aesop's Fables (sample)",
                "epub": str(epub_path),
                "audio": str(audio_path),
            }
    return {"available": False}


def _short_accel_label(accel: dict[str, Any]) -> str:
    device = str(accel.get("device") or "cpu").strip().lower()
    if device == "cuda":
        count = accel.get("cuda_devices")
        if isinstance(count, int) and count > 0:
            unit = "GPU" if count == 1 else "GPUs"
            return f"CUDA \u00b7 {count} {unit}"
        label_text = str(accel.get("label") or "")
        match = re.search(r"(\d+)\s+device", label_text)
        if match:
            cnt = int(match.group(1))
            unit = "GPU" if cnt == 1 else "GPUs"
            return f"CUDA \u00b7 {cnt} {unit}"
        return "CUDA \u00b7 GPU"
    if device == "mlx":
        return "MLX \u00b7 APPLE"
    return "CPU"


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
        check_runner: Callable[..., dict[str, Any]] = check_book,
        patch_runner: Callable[..., dict[str, Any]] = patch_book,
        sample_dir: str | None = None,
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
        self.check_runner = check_runner
        self.patch_runner = patch_runner
        self.sample_dir = sample_dir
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
            epub_path = _resolve_local_path(
                payload.get("epub_path"), "EPUB", expect_file=True
            )
            audio_path = _resolve_local_path(payload.get("audio_path"), "audio")
            assert epub_path is not None and audio_path is not None
            media_roots = _normalize_roots([audio_path])

        model = str(payload.get("model") or "large-v3-turbo").strip() or "large-v3-turbo"
        common = _parse_common_package_options(payload)
        asr_backend = _parse_choice(
            payload, "asr_backend", ("auto", "faster-whisper", "mlx"), "auto"
        )
        device = _parse_choice(payload, "device", ("auto", "cuda", "cpu"), "auto")
        chapters_path = _resolve_local_path(
            payload.get("chapters"), "chapters JSON", required=False, expect_file=True
        )
        proof_report = bool(payload.get("proof_report", True))
        daw = _parse_choice(payload, "daw", ("reaper", "audition", "protools"), "reaper")
        long_pause_seconds = _parse_bounded_float(
            payload, "long_pause_seconds", 2.5, min_value=0.0, strict_min=True
        )
        include_low_conf = bool(payload.get("include_low_confidence", False))
        # Preserve min_confidence even when include_low_confidence is enabled so low-ASR
        # guesses remain tagged in proof.html and pickups.md while included in exports.
        min_confidence = _parse_bounded_float(
            payload, "min_confidence", 0.75, min_value=0.0, max_value=1.0
        )
        batch_size = _parse_positive_int(payload, "batch_size", 1)

        aligner_raw = str(payload.get("aligner") or "").strip().lower()
        if aligner_raw in {"", "none"}:
            aligner: str | None = None
        elif aligner_raw in {"mms", "qwen3"}:
            aligner = aligner_raw
        else:
            raise InputError("aligner must be 'qwen3', 'mms', or empty.")

        job_id = secrets.token_hex(6)
        job_dir = os.path.join(self.jobs_root, job_id)
        raw_out = payload.get("out_dir")
        if raw_out is None:
            raw_out = payload.get("output_dir")
        out_override = _strip_outer_quotes(str(raw_out or "")) if input_mode == "local" else ""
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
                "granularity": common["granularity"],
                "preset": common["preset"] or "standard",
                "accessibility_metadata": common["accessibility_metadata"],
                "audio_format": common["audio_format"],
                "split_chapters": common["split_chapters"],
                "max_track_minutes": common["max_track_minutes"],
                "highlight_color": common["highlight_color"],
                "narrator": common["narrator"],
                "asr_backend": asr_backend,
                "device": device,
                "chapters": chapters_path,
                "proof_report": proof_report,
                "language": common["language"],
                "daw": daw,
                "long_pause_seconds": long_pause_seconds,
                "min_confidence": min_confidence,
                "include_low_confidence": include_low_conf,
                "skip_doc": common["skip_doc"],
                "batch_size": batch_size,
                "aligner": aligner,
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
            asr_backend=opts.get("asr_backend", "auto"),
            device=opts.get("device", "auto"),
            batch_size=opts["batch_size"],
            narrator=opts.get("narrator"),
            aligner=opts.get("aligner"),
            granularity=opts["granularity"],
            highlight_color=opts.get("highlight_color"),
            accessibility_metadata=opts["accessibility_metadata"],
            preset=None if opts["preset"] == "standard" else opts["preset"],
            skip_doc=tuple(opts["skip_doc"]),
            chapters=opts.get("chapters"),
            audio_format=opts.get("audio_format", "auto"),
            split_chapters=opts.get("split_chapters", "auto"),
            max_track_minutes=opts.get("max_track_minutes", 45.0),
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

        sidecars_dir = os.path.join(job.out_dir, f"{stem}-readalong-sidecars")
        if os.path.isdir(sidecars_dir):
            align_entry = _artifact_entry(
                job.job_id,
                job.out_dir,
                os.path.join(sidecars_dir, "align.json"),
                kind="align_json",
                label="Alignment JSON (sidecar)",
            )
            if align_entry:
                artifacts.append(align_entry)
            for name in sorted(os.listdir(sidecars_dir), key=natural_key):
                if name.lower().endswith(".vtt"):
                    vtt_entry = _artifact_entry(
                        job.job_id,
                        job.out_dir,
                        os.path.join(sidecars_dir, name),
                        kind="sidecar_vtt",
                        label=f"WebVTT ({name})",
                    )
                    if vtt_entry:
                        artifacts.append(vtt_entry)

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
            asr_backend=opts.get("asr_backend", "auto"),
            device=opts.get("device", "auto"),
            batch_size=opts["batch_size"],
            skip_doc=tuple(opts["skip_doc"]),
            chapters=opts.get("chapters"),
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

    def run_check(self, payload: dict[str, Any]) -> dict[str, Any]:
        epub_path = _resolve_local_path(
            payload.get("epub_path"), "EPUB", expect_file=True, suffix=".epub"
        )
        assert epub_path is not None
        probe_audio = bool(payload.get("probe_audio", True))
        preset, preset_a11y = _parse_preset(payload)
        accessibility = bool(payload.get("accessibility", False)) or (
            preset_a11y if preset is not None else False
        )
        return self.check_runner(
            epub_path,
            probe_audio=probe_audio,
            accessibility=accessibility,
            preset=preset,
        )

    def run_patch(self, payload: dict[str, Any]) -> dict[str, Any]:
        epub_path = _resolve_local_path(
            payload.get("epub_path"), "EPUB", expect_file=True, suffix=".epub"
        )
        audio_path = _resolve_local_path(payload.get("audio_path"), "audio")
        align_path = _resolve_local_path(
            payload.get("align_path"), "align.json", expect_file=True, suffix=".json"
        )
        assert epub_path is not None and audio_path is not None and align_path is not None
        out_raw = _strip_outer_quotes(str(payload.get("out_path") or ""))
        if out_raw:
            out_path = os.path.abspath(os.path.expanduser(out_raw))
            if os.path.isdir(out_path):
                raise InputError(f"Output path points at a directory: {out_path}")
        else:
            stem = os.path.splitext(os.path.basename(epub_path))[0]
            out_path = os.path.join(os.path.dirname(epub_path), f"{stem}-patched.epub")
        common = _parse_common_package_options(payload)
        options = PatchOptions(
            epub=epub_path,
            audio=audio_path,
            align=align_path,
            out=out_path,
            audio_format=common["audio_format"],
            split_chapters=common["split_chapters"],
            max_track_minutes=common["max_track_minutes"],
            granularity=common["granularity"],
            narrator=common["narrator"],
            highlight_color=common["highlight_color"],
            accessibility_metadata=common["accessibility_metadata"],
            preset=common["preset"],
            skip_doc=tuple(common["skip_doc"]),
            language=common["language"],
            prefer_clip_times=bool(payload.get("prefer_clip_times", False)),
        )
        logs: list[str] = []
        summary = self.patch_runner(options, log=logs.append)
        return {"ok": True, "output": out_path, "summary": summary, "logs": logs}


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

        if req_path == "/api/check":
            self._handle_tool_post(self.server.state.run_check)
            return

        if req_path == "/api/patch":
            self._handle_tool_post(self.server.state.run_patch)
            return

        self.send_json({"error": "Endpoint not found."}, status=HTTPStatus.NOT_FOUND)

    def _handle_tool_post(self, action: Callable[[dict[str, Any]], dict[str, Any]]) -> None:
        body = self._read_json_body()
        if body is None:
            return
        try:
            payload = action(body)
        except ReadAlignError as exc:
            self.send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
            return
        except Exception as exc:
            self.send_json({"error": str(exc)}, status=HTTPStatus.INTERNAL_SERVER_ERROR)
            return
        self.send_json(payload)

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

        if req_path == "/api/sample":
            self.send_json(_detect_aesop_sample(self.server.state.sample_dir))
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
    check_runner: Callable[..., dict[str, Any]] = check_book,
    patch_runner: Callable[..., dict[str, Any]] = patch_book,
    sample_dir: str | None = None,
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
        check_runner=check_runner,
        patch_runner=patch_runner,
        sample_dir=sample_dir,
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
# Booyaka Instrument v3 Studio UI (Pure Paper / Crisp Obsidian + Signal Terracotta)
# ---------------------------------------------------------------------------

_BOOYAKA_EMBLEM_SVG = (
    '<svg class="brand-mark" width="16" height="16" viewBox="0 0 16 16" fill="none" '
    'aria-hidden="true">'
    '<rect x="0.75" y="0.75" width="14.5" height="14.5" rx="2" stroke="currentColor" '
    'stroke-width="1.25"/>'
    '<rect x="3" y="3" width="5.5" height="5.5" rx="0.75" fill="var(--accent)"/>'
    '<line x1="10.25" y1="3.5" x2="13" y2="3.5" stroke="currentColor" stroke-width="1.25" '
    'stroke-linecap="square"/>'
    '<line x1="10.25" y1="6.5" x2="13" y2="6.5" stroke="currentColor" stroke-width="1.25" '
    'stroke-linecap="square"/>'
    '<line x1="3" y1="11.5" x2="13" y2="11.5" stroke="currentColor" stroke-width="1.25" '
    'stroke-linecap="square"/>'
    "</svg>"
)

_STUDIO_CSS = """
:root {
  color-scheme: light;
  --bg: #f8f8f9;
  --surface: #ffffff;
  --surface-2: #ffffff;
  --surface-subtle: #f1f1f3;
  --surface-hover: #e8e8ec;
  --border: rgba(15, 15, 20, 0.08);
  --border-strong: rgba(15, 15, 20, 0.16);
  --ink: #111113;
  --ink-2: #52525b;
  --ink-3: #71717a;
  --accent: #d94e2a;
  --accent-hover: #c2411f;
  --accent-soft: rgba(217, 78, 42, 0.10);
  --accent-ink: #9f3216;
  --on-accent: #ffffff;
  --forest: #15803d;
  --forest-soft: rgba(21, 128, 61, 0.10);
  --forest-ink: #14532d;
  --ochre: #b45309;
  --ochre-soft: rgba(180, 83, 9, 0.11);
  --ochre-ink: #78350f;
  --crimson: #dc2626;
  --crimson-soft: rgba(220, 38, 38, 0.10);
  --crimson-ink: #991b1b;
  --steel: #0369a1;
  --steel-soft: rgba(3, 105, 161, 0.10);
  --steel-ink: #0c4a6e;
  --pause: #52525b;
  --pause-soft: #f1f1f3;
  --pause-ink: #27272a;
  --switch-off: #d4d4d8;
  --switch-thumb: #ffffff;
  --dot-grid: rgba(15, 15, 20, 0.06);
  --scrim: rgba(15, 15, 20, 0.34);
  --shadow-sm: 0 1px 2px rgba(15, 15, 20, 0.05);
  --shadow-md: 0 10px 28px rgba(15, 15, 20, 0.10);
  --radius-sm: 6px;
  --radius: 10px;
  --radius-lg: 12px;
  --font-ui: system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
  --font-prose: ui-serif, Georgia, "Iowan Old Style", Cambria, serif;
  --font-mono: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  accent-color: var(--accent);
}
@media (prefers-color-scheme: dark) {
  :root:not([data-theme="light"]) {
    color-scheme: dark;
    --bg: #0c0c0d;
    --surface: #131315;
    --surface-2: #1a1a1d;
    --surface-subtle: #1f1f23;
    --surface-hover: #27272c;
    --border: rgba(255, 255, 255, 0.08);
    --border-strong: rgba(255, 255, 255, 0.15);
    --ink: #f4f4f6;
    --ink-2: #a1a1aa;
    --ink-3: #7c7c86;
    --accent: #f06a43;
    --accent-hover: #f5805d;
    --accent-soft: rgba(240, 106, 67, 0.14);
    --accent-ink: #ffb39b;
    --on-accent: #0c0c0d;
    --forest: #34d399;
    --forest-soft: rgba(52, 211, 153, 0.13);
    --forest-ink: #a7f3d0;
    --ochre: #fbbf24;
    --ochre-soft: rgba(251, 191, 36, 0.14);
    --ochre-ink: #fde68a;
    --crimson: #f87171;
    --crimson-soft: rgba(248, 113, 113, 0.14);
    --crimson-ink: #fecaca;
    --steel: #60a5fa;
    --steel-soft: rgba(96, 165, 250, 0.14);
    --steel-ink: #bfdbfe;
    --pause: #a1a1aa;
    --pause-soft: #1f1f23;
    --pause-ink: #d4d4d8;
    --switch-off: #323238;
    --switch-thumb: #f4f4f6;
    --dot-grid: rgba(255, 255, 255, 0.06);
    --scrim: rgba(0, 0, 0, 0.56);
    --shadow-sm: 0 1px 2px rgba(0, 0, 0, 0.35), 0 1px 0 rgba(255, 255, 255, 0.04) inset;
    --shadow-md: 0 12px 32px rgba(0, 0, 0, 0.50);
  }
}
html[data-theme="dark"] {
  color-scheme: dark;
  --bg: #0c0c0d;
  --surface: #131315;
  --surface-2: #1a1a1d;
  --surface-subtle: #1f1f23;
  --surface-hover: #27272c;
  --border: rgba(255, 255, 255, 0.08);
  --border-strong: rgba(255, 255, 255, 0.15);
  --ink: #f4f4f6;
  --ink-2: #a1a1aa;
  --ink-3: #7c7c86;
  --accent: #f06a43;
  --accent-hover: #f5805d;
  --accent-soft: rgba(240, 106, 67, 0.14);
  --accent-ink: #ffb39b;
  --on-accent: #0c0c0d;
  --forest: #34d399;
  --forest-soft: rgba(52, 211, 153, 0.13);
  --forest-ink: #a7f3d0;
  --ochre: #fbbf24;
  --ochre-soft: rgba(251, 191, 36, 0.14);
  --ochre-ink: #fde68a;
  --crimson: #f87171;
  --crimson-soft: rgba(248, 113, 113, 0.14);
  --crimson-ink: #fecaca;
  --steel: #60a5fa;
  --steel-soft: rgba(96, 165, 250, 0.14);
  --steel-ink: #bfdbfe;
  --pause: #a1a1aa;
  --pause-soft: #1f1f23;
  --pause-ink: #d4d4d8;
  --switch-off: #323238;
  --switch-thumb: #f4f4f6;
  --dot-grid: rgba(255, 255, 255, 0.06);
  --scrim: rgba(0, 0, 0, 0.56);
  --shadow-sm: 0 1px 2px rgba(0, 0, 0, 0.35), 0 1px 0 rgba(255, 255, 255, 0.04) inset;
  --shadow-md: 0 12px 32px rgba(0, 0, 0, 0.50);
}
* { box-sizing: border-box; }
html, body { margin: 0; padding: 0; height: 100%; }
body {
  font: 13.5px/1.45 var(--font-ui);
  background: var(--bg);
  color: var(--ink);
  -webkit-font-smoothing: antialiased;
  overflow: hidden;
}
button, input, select, textarea { font: inherit; color: inherit; }
:focus-visible {
  outline: 2px solid var(--accent);
  outline-offset: 1px;
}
.hidden { display: none !important; }
.sr-only {
  position: absolute;
  width: 1px;
  height: 1px;
  padding: 0;
  margin: -1px;
  overflow: hidden;
  clip: rect(0, 0, 0, 0);
  white-space: nowrap;
  border: 0;
}

/* Full-Viewport Flush Split-Pane Grid */
.studio-shell {
  display: grid;
  grid-template-rows: 46px minmax(0, 1fr);
  height: 100vh;
  width: 100vw;
  overflow: hidden;
}
.topbar {
  height: 46px;
  display: grid;
  grid-template-columns: 1fr auto 1fr;
  align-items: center;
  padding: 0 14px;
  background: var(--surface);
  border-bottom: 1px solid var(--border);
  z-index: 30;
}
.topbar-left {
  display: flex;
  align-items: center;
  gap: 8px;
  min-width: 0;
}
.brand-mark {
  display: block;
  width: 16px;
  height: 16px;
  color: var(--ink);
  flex-shrink: 0;
}
.brand-name {
  font-size: 14.5px;
  font-weight: 650;
  letter-spacing: -0.025em;
  color: var(--ink);
  line-height: 1;
}
.brand-sep {
  color: var(--border-strong);
  font-family: var(--font-mono);
  font-size: 11px;
}
.brand-sub {
  font-family: var(--font-mono);
  font-size: 10.5px;
  font-weight: 600;
  letter-spacing: 0.1em;
  color: var(--ink-3);
}
.brand-ver {
  font-family: var(--font-mono);
  font-variant-numeric: tabular-nums;
  font-size: 10.5px;
  color: var(--ink-3);
  padding: 1px 5px;
  border: 1px solid var(--border);
  border-radius: var(--radius-sm);
  background: var(--surface-subtle);
}

/* Flush Top-Bar Mode Tabs */
.topbar-tabs {
  display: flex;
  align-items: stretch;
  height: 46px;
  gap: 2px;
}
.mode-tab {
  position: relative;
  border: 0;
  background: transparent;
  color: var(--ink-2);
  padding: 0 16px;
  height: 100%;
  display: inline-flex;
  align-items: center;
  font-size: 13px;
  font-weight: 600;
  letter-spacing: -0.01em;
  cursor: pointer;
  transition: color 0.12s ease, background 0.12s ease;
}
.mode-tab:hover {
  color: var(--ink);
  background: var(--surface-subtle);
}
.mode-tab.active {
  color: var(--ink);
  box-shadow: inset 0 -2px 0 var(--accent);
}

/* Top-Bar Telemetry & Theme Controls */
.topbar-right {
  display: flex;
  align-items: center;
  justify-content: flex-end;
  gap: 8px;
}
.telemetry-btn {
  display: inline-flex;
  align-items: center;
  gap: 0;
  padding: 0;
  height: 28px;
  border: 1px solid var(--border);
  border-radius: var(--radius-sm);
  background: var(--surface-subtle);
  box-shadow: var(--shadow-sm);
  cursor: pointer;
  overflow: hidden;
  transition: border-color 0.12s ease, background 0.12s ease;
}
.telemetry-btn:hover {
  border-color: var(--border-strong);
  background: var(--surface-hover);
}
.telem-seg {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  padding: 0 9px;
  height: 100%;
  font-family: var(--font-mono);
  font-variant-numeric: tabular-nums;
  font-size: 11px;
  font-weight: 600;
  letter-spacing: 0.03em;
  color: var(--ink-2);
  white-space: nowrap;
}
.telem-seg + .telem-seg {
  border-left: 1px solid var(--border);
}
.telem-dot {
  width: 6px;
  height: 6px;
  border-radius: 50%;
  background: var(--ink-3);
  flex-shrink: 0;
}
.telem-ok .telem-dot { background: var(--forest); }
.telem-ok { color: var(--forest-ink); }
.telem-warn .telem-dot { background: var(--ochre); }
.telem-warn { color: var(--ochre-ink); }
.telem-err .telem-dot { background: var(--crimson); }
.telem-err { color: var(--crimson-ink); }
.icon-btn {
  width: 28px;
  height: 28px;
  padding: 0;
  border: 1px solid var(--border);
  border-radius: var(--radius-sm);
  background: var(--surface);
  color: var(--ink-2);
  display: inline-flex;
  align-items: center;
  justify-content: center;
  cursor: pointer;
  transition: color 0.12s ease, border-color 0.12s ease, background 0.12s ease;
}
.icon-btn:hover {
  color: var(--ink);
  border-color: var(--border-strong);
  background: var(--surface-subtle);
}

/* Split-Pane Workspace */
.studio-body {
  display: grid;
  grid-template-columns: 390px minmax(0, 1fr);
  min-height: 0;
  height: 100%;
  overflow: hidden;
}

/* Left Control Rail */
.control-rail {
  display: flex;
  flex-direction: column;
  min-height: 0;
  background: var(--surface);
  border-right: 1px solid var(--border);
}
.rail-scroll {
  flex: 1;
  min-height: 0;
  overflow-y: auto;
  overflow-x: hidden;
}
.rail-sec {
  padding: 14px 16px;
  border-bottom: 1px solid var(--border);
}
.rail-sec:last-child { border-bottom: 0; }
.sec-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  margin-bottom: 11px;
}
.sec-title {
  margin: 0;
  font-family: var(--font-mono);
  font-size: 10.5px;
  font-weight: 700;
  letter-spacing: 0.09em;
  text-transform: uppercase;
  color: var(--ink-3);
}

/* Tactile Segmented Controls */
.seg-bar {
  display: grid;
  grid-auto-flow: column;
  grid-auto-columns: 1fr;
  border: 1px solid var(--border);
  border-radius: var(--radius-sm);
  background: var(--surface-subtle);
  padding: 2px;
  gap: 2px;
}
.seg-bar-compact {
  display: inline-flex;
  padding: 2px;
}
.seg-opt {
  border: 1px solid transparent;
  background: transparent;
  color: var(--ink-2);
  padding: 5px 8px;
  border-radius: calc(var(--radius-sm) - 2px);
  font-size: 12px;
  font-weight: 600;
  cursor: pointer;
  white-space: nowrap;
  text-align: center;
  transition: background 0.1s ease, color 0.1s ease, border-color 0.1s ease;
}
.seg-bar-compact .seg-opt {
  padding: 2px 8px;
  font-size: 11.5px;
}
.seg-opt:hover { color: var(--ink); }
.seg-opt.active {
  background: var(--surface-2);
  color: var(--ink);
  border-color: var(--border-strong);
  box-shadow: var(--shadow-sm);
}

/* Drop Zones */
.drop-stack {
  display: flex;
  flex-direction: column;
  gap: 9px;
}
.drop-zone {
  border: 1px dashed var(--border-strong);
  border-radius: var(--radius);
  background: var(--surface-2);
  box-shadow: var(--shadow-sm);
  padding: 11px 12px;
  display: flex;
  flex-direction: column;
  gap: 7px;
  cursor: pointer;
  transition: border-color 0.12s ease, background 0.12s ease;
}
.drop-zone:hover, .drop-zone.drag-over {
  border-color: var(--accent);
  background: var(--accent-soft);
}
.drop-zone.has-files {
  border-style: solid;
  border-color: var(--border-strong);
}
.drop-top {
  display: flex;
  align-items: center;
  gap: 10px;
}
.drop-icon {
  width: 30px;
  height: 30px;
  border-radius: var(--radius-sm);
  border: 1px solid var(--border);
  background: var(--surface);
  color: var(--ink-2);
  display: inline-flex;
  align-items: center;
  justify-content: center;
  flex-shrink: 0;
}
.drop-zone:hover .drop-icon, .drop-zone.drag-over .drop-icon {
  border-color: var(--accent);
  color: var(--accent);
}
.drop-copy {
  min-width: 0;
  flex: 1;
}
.drop-title-row {
  display: flex;
  align-items: center;
  gap: 6px;
}
.drop-tag {
  font-family: var(--font-mono);
  font-size: 10px;
  font-weight: 700;
  letter-spacing: 0.08em;
  color: var(--accent-ink);
  background: var(--accent-soft);
  padding: 1px 5px;
  border-radius: 3px;
}
.drop-label {
  font-size: 12.5px;
  font-weight: 600;
  color: var(--ink);
}
.drop-hint {
  font-size: 11.5px;
  color: var(--ink-3);
  margin-top: 1px;
}
.progress-track {
  height: 3px;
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
.file-list {
  display: flex;
  flex-direction: column;
  gap: 5px;
}
.file-list:empty { display: none; }
.file-chip {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  padding: 4px 8px;
  border-radius: var(--radius-sm);
  background: var(--surface);
  border: 1px solid var(--border);
  font-size: 12px;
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
  gap: 6px;
  flex-shrink: 0;
  color: var(--ink-3);
  font-family: var(--font-mono);
  font-variant-numeric: tabular-nums;
  font-size: 11px;
}
.chip-remove {
  border: 0;
  background: transparent;
  color: var(--ink-3);
  cursor: pointer;
  padding: 0 3px;
  font-size: 14px;
  line-height: 1;
}
.chip-remove:hover { color: var(--crimson); }

/* Form Fields, Custom Select, Custom Tactile Switch */
.field-stack {
  display: flex;
  flex-direction: column;
  gap: 11px;
}
.field {
  display: flex;
  flex-direction: column;
  gap: 5px;
}
.field-label {
  font-family: var(--font-mono);
  font-size: 10.5px;
  font-weight: 600;
  letter-spacing: 0.06em;
  text-transform: uppercase;
  color: var(--ink-2);
}
.field-hint {
  font-family: var(--font-mono);
  font-variant-numeric: tabular-nums;
  font-size: 11px;
  color: var(--ink-3);
}
.text-input {
  width: 100%;
  border: 1px solid var(--border-strong);
  background: var(--surface-2);
  color: var(--ink);
  border-radius: var(--radius-sm);
  padding: 6px 9px;
  font-size: 12.5px;
}
.text-input-mono {
  font-family: var(--font-mono);
  font-size: 11.5px;
}
.text-input:focus, .custom-select:focus {
  outline: 2px solid var(--accent);
  outline-offset: -1px;
}
.input-unit-wrap {
  position: relative;
  display: flex;
  align-items: center;
}
.input-unit-wrap .text-input {
  padding-right: 28px;
  font-family: var(--font-mono);
  font-variant-numeric: tabular-nums;
}
.input-unit {
  position: absolute;
  right: 9px;
  font-family: var(--font-mono);
  font-size: 11px;
  color: var(--ink-3);
  pointer-events: none;
}
.select-wrap {
  position: relative;
  display: flex;
  align-items: center;
}
.custom-select {
  width: 100%;
  appearance: none;
  -webkit-appearance: none;
  border: 1px solid var(--border-strong);
  background: var(--surface-2);
  color: var(--ink);
  border-radius: var(--radius-sm);
  padding: 6px 28px 6px 9px;
  font-size: 12.5px;
  cursor: pointer;
}
.select-chevron {
  position: absolute;
  right: 9px;
  width: 12px;
  height: 12px;
  color: var(--ink-3);
  pointer-events: none;
}
.ghost-btn {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  gap: 6px;
  border: 1px dashed var(--border-strong);
  background: transparent;
  color: var(--ink-2);
  border-radius: var(--radius-sm);
  padding: 6px 10px;
  font-family: var(--font-mono);
  font-size: 11.5px;
  font-weight: 600;
  cursor: pointer;
  transition: border-color 0.12s ease, color 0.12s ease, background 0.12s ease;
}
.ghost-btn:hover {
  border-style: solid;
  border-color: var(--accent);
  color: var(--accent-ink);
  background: var(--accent-soft);
}

/* Custom-Drawn Tactile Switch (Zero OS Blue) */
.switch-row {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
  padding: 6px 0 2px;
  cursor: pointer;
  user-select: none;
}
.switch-copy {
  display: flex;
  flex-direction: column;
  gap: 1px;
  min-width: 0;
}
.switch-title {
  font-size: 12.5px;
  font-weight: 500;
  color: var(--ink);
}
.switch-sub {
  font-size: 11px;
  color: var(--ink-3);
}
.sw-control {
  position: relative;
  display: inline-flex;
  align-items: center;
  flex-shrink: 0;
}
.sw-input {
  position: absolute;
  opacity: 0;
  width: 34px;
  height: 18px;
  margin: 0;
  cursor: pointer;
}
.sw-track {
  width: 34px;
  height: 18px;
  border-radius: 999px;
  background: var(--switch-off);
  border: 1px solid var(--border-strong);
  position: relative;
  transition: background 0.14s ease, border-color 0.14s ease;
}
.sw-thumb {
  position: absolute;
  top: 1px;
  left: 1px;
  width: 14px;
  height: 14px;
  border-radius: 50%;
  background: var(--switch-thumb);
  transition: transform 0.14s cubic-bezier(0.2, 0.8, 0.2, 1);
}
.sw-input:checked + .sw-track {
  background: var(--accent);
  border-color: var(--accent);
}
.sw-input:checked + .sw-track .sw-thumb {
  transform: translateX(16px);
}
.sw-input:focus-visible + .sw-track {
  outline: 2px solid var(--accent);
  outline-offset: 2px;
}

/* Advanced Collapsible Drawer */
details.adv-drawer summary {
  list-style: none;
  display: flex;
  align-items: center;
  justify-content: space-between;
  cursor: pointer;
  user-select: none;
}
details.adv-drawer summary::-webkit-details-marker { display: none; }
.adv-chevron {
  width: 13px;
  height: 13px;
  color: var(--ink-3);
  transition: transform 0.14s ease;
}
details.adv-drawer[open] .adv-chevron {
  transform: rotate(180deg);
}
.adv-body {
  margin-top: 12px;
  display: flex;
  flex-direction: column;
  gap: 10px;
}
.adv-pair {
  display: grid;
  grid-template-columns: 1fr 96px;
  gap: 9px;
}
.adv-pair-even {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 9px;
}
.tool-divider {
  height: 1px;
  background: var(--border);
  margin: 4px 0;
}
.tool-heading {
  font-family: var(--font-mono);
  font-size: 10px;
  font-weight: 700;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  color: var(--ink-3);
}
.tool-result {
  margin: 0;
  padding: 8px 10px;
  background: var(--bg);
  border: 1px solid var(--border);
  border-radius: var(--radius-sm);
  font-family: var(--font-mono);
  font-size: 11px;
  line-height: 1.45;
  white-space: pre-wrap;
  overflow-wrap: anywhere;
  color: var(--ink-2);
  max-height: 150px;
  overflow-y: auto;
}
.tool-result.is-ok {
  border-left: 2px solid var(--forest);
  background: var(--forest-soft);
  color: var(--forest-ink);
}
.tool-result.is-err {
  border-left: 2px solid var(--crimson);
  background: var(--crimson-soft);
  color: var(--crimson-ink);
}
.sidecars-drawer {
  border-bottom: 1px solid var(--border);
  background: var(--surface-subtle);
  padding: 8px 14px;
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
  align-items: center;
  flex-shrink: 0;
}

/* Sticky Rail Footer */
.rail-footer {
  border-top: 1px solid var(--border);
  padding: 12px 16px 13px;
  background: var(--surface);
  display: flex;
  flex-direction: column;
  gap: 8px;
}
.inline-alert {
  padding: 7px 10px;
  border-radius: var(--radius-sm);
  border: 1px solid var(--border);
  border-left: 2px solid var(--crimson);
  background: var(--crimson-soft);
  color: var(--crimson-ink);
  font-size: 12px;
}
.alert-warn {
  border-left-color: var(--ochre);
  background: var(--ochre-soft);
  color: var(--ochre-ink);
}
.cta-btn {
  width: 100%;
  border: 1px solid var(--accent);
  background: var(--accent);
  color: var(--on-accent);
  border-radius: var(--radius-sm);
  padding: 9px 13px;
  font-size: 13.5px;
  font-weight: 650;
  cursor: pointer;
  display: flex;
  align-items: center;
  justify-content: center;
  gap: 8px;
  transition: background 0.12s ease, border-color 0.12s ease, color 0.12s ease;
}
.cta-btn:hover:not(:disabled) {
  background: var(--accent-hover);
  border-color: var(--accent-hover);
}
.cta-btn:not(:disabled) {
  box-shadow: var(--shadow-sm);
}
.cta-btn:disabled {
  background: var(--surface-subtle);
  color: var(--ink-3);
  border: 1px solid var(--border);
  opacity: 1;
  cursor: not-allowed;
}
.rail-caption {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  font-family: var(--font-mono);
  font-size: 10.5px;
  color: var(--ink-3);
  white-space: nowrap;
}
.rail-status-hint {
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}

/* Right Studio Stage */
.studio-stage {
  position: relative;
  min-width: 0;
  min-height: 0;
  height: 100%;
  display: flex;
  flex-direction: column;
  background: var(--bg);
  overflow: hidden;
}
.stage-view {
  flex: 1;
  min-height: 0;
  display: flex;
  flex-direction: column;
}

/* Idle Stage (Architectural Micro-Dot Grid) */
.stage-dots {
  background-color: var(--bg);
  background-image: radial-gradient(circle, var(--dot-grid) 1px, transparent 1px);
  background-size: 24px 24px;
  overflow-y: auto;
  justify-content: center;
  align-items: center;
  padding: 36px 32px;
}
.idle-wrap {
  width: 100%;
  max-width: 740px;
  display: flex;
  flex-direction: column;
  gap: 26px;
}
.idle-eyebrow {
  font-family: var(--font-mono);
  font-size: 10.5px;
  font-weight: 700;
  letter-spacing: 0.12em;
  text-transform: uppercase;
  color: var(--accent);
}
.idle-hero h2 {
  margin: 7px 0 9px;
  font-size: clamp(1.55rem, 2.3vw, 2.05rem);
  font-weight: 650;
  letter-spacing: -0.03em;
  line-height: 1.15;
  color: var(--ink);
  max-width: 28ch;
  text-wrap: balance;
}
.idle-hero p {
  margin: 0;
  font-size: 14px;
  color: var(--ink-2);
  max-width: 56ch;
}
.pipe-strip {
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  border: 1px solid var(--border);
  border-radius: var(--radius);
  background: var(--surface-2);
  box-shadow: var(--shadow-sm);
  overflow: hidden;
}
.pipe-node {
  padding: 13px 14px;
  display: flex;
  flex-direction: column;
  gap: 3px;
  position: relative;
}
.pipe-node + .pipe-node {
  border-left: 1px solid var(--border);
}
.pipe-num {
  font-family: var(--font-mono);
  font-size: 10.5px;
  font-weight: 700;
  letter-spacing: 0.08em;
  color: var(--accent);
  white-space: nowrap;
}
.pipe-name {
  font-size: 13px;
  font-weight: 650;
  color: var(--ink);
  white-space: nowrap;
}
.pipe-desc {
  font-family: var(--font-mono);
  font-size: 11px;
  color: var(--ink-3);
  white-space: nowrap;
}
.spec-table {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  border-top: 1px solid var(--border);
  border-bottom: 1px solid var(--border);
}
.spec-cell {
  padding: 13px 14px;
  display: flex;
  flex-direction: column;
  gap: 3px;
}
.spec-cell:first-child { padding-left: 0; }
.spec-cell + .spec-cell {
  border-left: 1px solid var(--border);
}
.spec-k {
  font-size: 12.5px;
  font-weight: 650;
  color: var(--ink);
}
.spec-v {
  font-family: var(--font-mono);
  font-size: 11px;
  color: var(--ink-3);
}

/* Running Stage (4-Stage Live Pipeline + Collapsible Console) */
.stage-running {
  padding: 28px 32px;
  overflow-y: auto;
  align-items: center;
}
.run-wrap {
  width: 100%;
  max-width: 760px;
  display: flex;
  flex-direction: column;
  gap: 18px;
}
.run-header {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  padding-bottom: 12px;
  border-bottom: 1px solid var(--border);
}
.run-title-row {
  display: flex;
  align-items: center;
  gap: 9px;
}
.pulse-dot {
  width: 8px;
  height: 8px;
  border-radius: 50%;
  background: var(--accent);
  animation: booyaka-pulse 1.2s ease-in-out infinite;
}
@keyframes booyaka-pulse {
  0%, 100% { opacity: 1; transform: scale(1); }
  50% { opacity: 0.35; transform: scale(0.82); }
}
.run-title {
  margin: 0;
  font-family: var(--font-mono);
  font-size: 11.5px;
  font-weight: 700;
  letter-spacing: 0.09em;
  text-transform: uppercase;
  color: var(--ink);
}
.run-elapsed {
  font-family: var(--font-mono);
  font-variant-numeric: tabular-nums;
  font-size: 12px;
  font-weight: 600;
  color: var(--ink-2);
}
.live-pipeline {
  border: 1px solid var(--border);
  border-radius: var(--radius);
  background: var(--surface-2);
  box-shadow: var(--shadow-sm);
  overflow: hidden;
}
.live-step {
  display: grid;
  grid-template-columns: 28px 136px minmax(0, 1fr);
  align-items: center;
  gap: 10px;
  padding: 12px 14px;
  border-bottom: 1px solid var(--border);
  transition: background 0.14s ease;
}
.live-step:last-child { border-bottom: 0; }
.live-step[data-state="active"] {
  background: var(--accent-soft);
}
.live-step[data-state="pending"] {
  opacity: 0.55;
}
.step-ind {
  width: 20px;
  height: 20px;
  display: inline-flex;
  align-items: center;
  justify-content: center;
}
.step-ring {
  width: 8px;
  height: 8px;
  border-radius: 50%;
  border: 1.5px solid var(--border-strong);
}
.step-check {
  color: var(--forest);
  width: 15px;
  height: 15px;
}
.step-label {
  display: flex;
  align-items: baseline;
  gap: 6px;
}
.step-idx {
  font-family: var(--font-mono);
  font-size: 10.5px;
  font-weight: 700;
  color: var(--ink-3);
}
.live-step[data-state="active"] .step-idx { color: var(--accent); }
.live-step[data-state="done"] .step-idx { color: var(--forest); }
.step-name {
  font-size: 13px;
  font-weight: 650;
  color: var(--ink);
}
.step-snippet {
  font-family: var(--font-mono);
  font-variant-numeric: tabular-nums;
  font-size: 11.5px;
  color: var(--ink-2);
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
  text-align: right;
}
.console-drawer {
  border: 1px solid var(--border);
  border-radius: var(--radius);
  background: var(--surface-2);
  box-shadow: var(--shadow-sm);
  overflow: hidden;
}
.console-drawer summary {
  list-style: none;
  padding: 8px 12px;
  display: flex;
  align-items: center;
  justify-content: space-between;
  font-family: var(--font-mono);
  font-size: 10.5px;
  font-weight: 700;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  color: var(--ink-2);
  cursor: pointer;
  user-select: none;
  background: var(--surface-subtle);
}
.console-drawer summary::-webkit-details-marker { display: none; }
.log-box {
  margin: 0;
  padding: 10px 12px;
  background: var(--surface);
  border-top: 1px solid var(--border);
  font-family: var(--font-mono);
  font-variant-numeric: tabular-nums;
  font-size: 11.5px;
  line-height: 1.5;
  max-height: 220px;
  overflow-y: auto;
  white-space: pre-wrap;
  word-break: break-word;
  color: var(--ink-2);
}

/* Completed Stage (Compact Result Bar + Embedded Workbench Iframe) */
.result-bar {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
  flex-wrap: wrap;
  padding: 7px 14px;
  background: var(--surface);
  border-bottom: 1px solid var(--border);
  flex-shrink: 0;
}
.result-left {
  display: flex;
  align-items: center;
  gap: 10px;
  flex-wrap: wrap;
  min-width: 0;
}
.status-pill {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  padding: 2px 8px;
  border-radius: var(--radius-sm);
  font-family: var(--font-mono);
  font-size: 10.5px;
  font-weight: 700;
  letter-spacing: 0.06em;
  text-transform: uppercase;
  border: 1px solid var(--border);
}
.status-ok { background: var(--forest-soft); color: var(--forest-ink); }
.status-warn { background: var(--ochre-soft); color: var(--ochre-ink); }
.status-err { background: var(--crimson-soft); color: var(--crimson-ink); }
.pill-dot {
  width: 6px;
  height: 6px;
  border-radius: 50%;
  background: currentColor;
  flex-shrink: 0;
}
.metric-ledger {
  display: inline-flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 4px 0;
  font-family: var(--font-mono);
  font-variant-numeric: tabular-nums;
  font-size: 11.5px;
}
.metric-seg {
  display: inline-flex;
  align-items: baseline;
  gap: 4px;
  padding-right: 10px;
  white-space: nowrap;
}
.metric-seg + .metric-seg {
  padding-left: 10px;
  border-left: 1px solid var(--border);
}
.metric-v { font-weight: 700; color: var(--ink); }
.metric-k {
  font-size: 10px;
  letter-spacing: 0.07em;
  text-transform: uppercase;
  color: var(--ink-3);
  font-weight: 600;
}
.metric-ok { color: var(--forest); }
.metric-warn { color: var(--crimson); }
.metric-info { color: var(--steel); }
.result-actions {
  display: flex;
  align-items: center;
  gap: 6px;
  flex-wrap: wrap;
}
.bar-btn {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  padding: 4px 10px;
  border-radius: var(--radius-sm);
  border: 1px solid var(--border-strong);
  background: var(--surface);
  color: var(--ink);
  font-size: 12px;
  font-weight: 600;
  text-decoration: none;
  cursor: pointer;
  white-space: nowrap;
}
.bar-btn:hover:not(:disabled) { background: var(--surface-subtle); border-color: var(--ink-3); }
.bar-btn.is-active {
  border-color: var(--accent);
  color: var(--accent-ink);
  background: var(--accent-soft);
}
.bar-btn-primary {
  background: var(--accent);
  border-color: var(--accent);
  color: var(--on-accent);
}
.bar-btn-primary:hover:not(:disabled) {
  background: var(--accent-hover);
  border-color: var(--accent-hover);
}
.bar-btn:disabled {
  background: var(--surface-subtle);
  color: var(--ink-3);
  border-color: var(--border);
  opacity: 1;
  cursor: not-allowed;
}
.bar-btn-size {
  font-family: var(--font-mono);
  font-variant-numeric: tabular-nums;
  font-size: 10.5px;
  opacity: 0.8;
}
.completed-warning {
  padding: 7px 14px;
  border-bottom: 1px solid var(--border);
  border-left: 2px solid var(--ochre);
  background: var(--ochre-soft);
  color: var(--ochre-ink);
  font-size: 12px;
  flex-shrink: 0;
}
.completed-log-drawer {
  border-bottom: 1px solid var(--border);
  background: var(--surface);
  flex-shrink: 0;
}
.completed-log-drawer .log-box {
  border-top: 0;
  max-height: 190px;
}
.workbench-frame {
  flex: 1;
  min-height: 0;
  width: 100%;
  border: 0;
  background: var(--bg);
}

/* No-Proof Artifact Summary Card */
.artifact-card {
  width: 100%;
  max-width: 620px;
  background: var(--surface-2);
  border: 1px solid var(--border);
  border-radius: var(--radius);
  box-shadow: var(--shadow-sm);
  overflow: hidden;
}
.artifact-card-head {
  padding: 13px 16px;
  border-bottom: 1px solid var(--border);
  display: flex;
  align-items: center;
  justify-content: space-between;
}
.artifact-card-head h3 {
  margin: 0;
  font-family: var(--font-mono);
  font-size: 11px;
  font-weight: 700;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  color: var(--ink-2);
}
.artifact-list {
  display: flex;
  flex-direction: column;
}
.artifact-row {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  padding: 11px 16px;
  border-bottom: 1px solid var(--border);
  text-decoration: none;
  color: var(--ink);
}
.artifact-row:last-child { border-bottom: 0; }
.artifact-row:hover { background: var(--surface-subtle); }
.artifact-row-name { font-weight: 600; font-size: 13px; }
.artifact-row-file {
  font-family: var(--font-mono);
  font-size: 11px;
  color: var(--ink-3);
}
.artifact-tip {
  padding: 11px 16px;
  background: var(--surface-subtle);
  border-top: 1px solid var(--border);
  font-family: var(--font-mono);
  font-size: 11.5px;
  color: var(--ink-2);
}

/* Failed Stage */
.stage-failed {
  padding: 32px;
  overflow-y: auto;
  align-items: center;
}
.failed-wrap {
  width: 100%;
  max-width: 720px;
  display: flex;
  flex-direction: column;
  gap: 14px;
}
.failed-banner {
  padding: 14px 16px;
  border: 1px solid var(--border);
  border-left: 2px solid var(--crimson);
  border-radius: var(--radius);
  background: var(--crimson-soft);
  color: var(--crimson-ink);
  display: flex;
  flex-direction: column;
  gap: 4px;
}
.failed-title {
  font-family: var(--font-mono);
  font-size: 10.5px;
  font-weight: 700;
  letter-spacing: 0.09em;
  text-transform: uppercase;
}
.failed-msg {
  font-size: 13.5px;
  font-weight: 600;
}

/* Slide-Over Environment Drawer */
.drawer-scrim {
  position: fixed;
  inset: 0;
  background: var(--scrim);
  z-index: 60;
}
.env-drawer {
  position: fixed;
  top: 0;
  right: 0;
  bottom: 0;
  width: min(460px, 100vw);
  background: var(--surface);
  border-left: 1px solid var(--border-strong);
  z-index: 70;
  display: flex;
  flex-direction: column;
  transform: translateX(100%);
  transition: transform 0.18s cubic-bezier(0.2, 0.8, 0.2, 1);
}
.env-drawer.open { transform: translateX(0); box-shadow: var(--shadow-md); }
.shortcuts-popover {
  position: fixed;
  right: 14px;
  top: 54px;
  width: 288px;
  background: var(--surface-2);
  border: 1px solid var(--border-strong);
  border-radius: var(--radius);
  box-shadow: var(--shadow-md);
  padding: 12px 14px;
  z-index: 55;
}
.shortcuts-popover h2 {
  margin: 0 0 8px;
  padding-bottom: 7px;
  border-bottom: 1px solid var(--border);
  font-family: var(--font-mono);
  font-size: 11px;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  color: var(--ink-2);
  display: flex;
  justify-content: space-between;
  align-items: center;
}
.shortcut-row {
  display: flex;
  justify-content: space-between;
  align-items: center;
  padding: 4px 0;
  font-size: 12px;
  color: var(--ink-2);
}
kbd {
  font-family: var(--font-mono);
  font-size: 11px;
  padding: 1px 5px;
  border-radius: var(--radius-sm);
  border: 1px solid var(--border-strong);
  background: var(--surface-subtle);
  color: var(--ink);
}
.drawer-head {
  height: 46px;
  padding: 0 14px;
  border-bottom: 1px solid var(--border);
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
}
.drawer-head h2 {
  margin: 0;
  font-family: var(--font-mono);
  font-size: 11px;
  font-weight: 700;
  letter-spacing: 0.09em;
  text-transform: uppercase;
  color: var(--ink-2);
}
.drawer-actions {
  display: flex;
  align-items: center;
  gap: 6px;
}
.drawer-summary {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  border-bottom: 1px solid var(--border);
  background: var(--surface-subtle);
}
.drawer-stat {
  padding: 10px 14px;
  display: flex;
  flex-direction: column;
  gap: 2px;
}
.drawer-stat + .drawer-stat { border-left: 1px solid var(--border); }
.drawer-stat-k {
  font-family: var(--font-mono);
  font-size: 10px;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  color: var(--ink-3);
}
.drawer-stat-v {
  font-family: var(--font-mono);
  font-size: 12px;
  font-weight: 600;
  color: var(--ink);
}
.drawer-body {
  flex: 1;
  min-height: 0;
  overflow: auto;
  padding: 14px;
}
.doctor-pre {
  margin: 0;
  padding: 12px;
  background: var(--bg);
  border: 1px solid var(--border);
  border-radius: var(--radius-sm);
  font-family: var(--font-mono);
  font-variant-numeric: tabular-nums;
  font-size: 11.5px;
  line-height: 1.55;
  overflow-x: auto;
  white-space: pre-wrap;
  overflow-wrap: anywhere;
}

/* Responsive Vertical Stack (< 960px) */
@media (max-width: 960px) {
  body { overflow: auto; }
  .studio-shell {
    height: auto;
    min-height: 100vh;
    width: 100%;
    overflow: visible;
    grid-template-rows: auto auto;
  }
  .topbar {
    height: auto;
    grid-template-columns: 1fr auto;
    row-gap: 0;
    padding: 8px 12px 0;
  }
  .topbar-tabs {
    grid-column: 1 / -1;
    order: 3;
    height: 40px;
    margin-top: 6px;
    border-top: 1px solid var(--border);
  }
  .studio-body {
    grid-template-columns: 1fr;
    height: auto;
    overflow: visible;
  }
  .control-rail {
    border-right: 0;
    border-bottom: 1px solid var(--border);
  }
  .rail-scroll { overflow: visible; }
  .studio-stage {
    min-height: 560px;
    overflow: visible;
  }
  .workbench-frame { min-height: 75vh; }
  .pipe-strip { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .pipe-node:nth-child(3) { border-left: 0; border-top: 1px solid var(--border); }
  .pipe-node:nth-child(4) { border-top: 1px solid var(--border); }
  .spec-table { grid-template-columns: 1fr; }
  .spec-cell { padding-left: 0; }
  .spec-cell + .spec-cell { border-left: 0; border-top: 1px solid var(--border); }
}
"""

_STUDIO_JS = r"""
(function () {
  "use strict";

  var cfgEl = document.getElementById("studio-config");
  var CONFIG = cfgEl ? JSON.parse(cfgEl.textContent || "{}") : {};
  var TOKEN = CONFIG.token || "";
  var MAX_UPLOAD_BYTES = Number(CONFIG.maxUploadBytes || 0);

  var MODEL_HINTS = {
    "large-v3-turbo": "large-v3-turbo \u00b7 best accuracy",
    "small": "small \u00b7 balanced speed and accuracy",
    "tiny.en": "tiny.en \u00b7 fastest English preview"
  };

  // Theme handling (shared booyaka:theme key + live iframe postMessage sync)
  var themeBtn = document.getElementById("theme-toggle");
  var shortcutsBtn = document.getElementById("shortcuts-toggle");
  var shortcutsPopover = document.getElementById("shortcuts-popover");
  var shortcutsClose = document.getElementById("shortcuts-close");
  var iconSun = document.getElementById("icon-sun");
  var iconMoon = document.getElementById("icon-moon");
  var workbenchFrame = document.getElementById("workbench-frame");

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
  function syncIframeTheme(theme) {
    if (!workbenchFrame || !workbenchFrame.contentWindow) { return; }
    try {
      workbenchFrame.contentWindow.postMessage(
        { type: "booyaka:theme", theme: theme },
        window.location.origin
      );
    } catch (e) {}
  }
  function syncThemeUI() {
    var isDark = currentTheme() === "dark";
    if (iconSun) { iconSun.classList.toggle("hidden", !isDark); }
    if (iconMoon) { iconMoon.classList.toggle("hidden", isDark); }
    if (themeBtn) {
      themeBtn.title = isDark ? "Switch to Pure Paper (light)" : "Switch to Crisp Obsidian (dark)";
    }
  }
  var savedTheme = readStorage("booyaka:theme") || readStorage("readalign:theme");
  if (savedTheme === "dark" || savedTheme === "light") {
    document.documentElement.dataset.theme = savedTheme;
  }
  syncThemeUI();
  if (themeBtn) {
    themeBtn.addEventListener("click", function () {
      var next = currentTheme() === "dark" ? "light" : "dark";
      document.documentElement.dataset.theme = next;
      writeStorage("booyaka:theme", next);
      syncThemeUI();
      syncIframeTheme(next);
    });
  }
  if (workbenchFrame) {
    workbenchFrame.addEventListener("load", function () {
      syncIframeTheme(currentTheme());
    });
  }

  // Session & state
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
    model: "large-v3-turbo",
    granularity: "sentence",
    aligner: "",
    preset: "standard",
    daw: "reaper",
    uploads: { epub: null, audio: [] },
    uploading: false,
    jobRunning: false,
    activeJobId: null,
    logOffset: 0,
    allLogs: [],
    pollTimer: null,
    sampleData: null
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

  // Slide-over Environment Drawer
  var doctorToggle = document.getElementById("doctor-toggle");
  var doctorPanel = document.getElementById("doctor-panel");
  var envScrim = document.getElementById("env-scrim");
  var doctorClose = document.getElementById("doctor-close");
  var doctorPre = document.getElementById("doctor-pre");
  var doctorRefresh = document.getElementById("doctor-refresh");

  function setDrawerOpen(open) {
    if (!doctorPanel) { return; }
    doctorPanel.classList.toggle("open", open);
    doctorPanel.setAttribute("aria-hidden", open ? "false" : "true");
    if (envScrim) { envScrim.classList.toggle("hidden", !open); }
  }
  if (doctorToggle) {
    doctorToggle.addEventListener("click", function () {
      var isOpen = doctorPanel && doctorPanel.classList.contains("open");
      setDrawerOpen(!isOpen);
    });
  }
  if (doctorClose) { doctorClose.addEventListener("click", function () { setDrawerOpen(false); }); }
  if (envScrim) { envScrim.addEventListener("click", function () { setDrawerOpen(false); }); }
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

  // Mode tabs (Build vs Proof)
  var modeButtons = Array.prototype.slice.call(document.querySelectorAll("[data-mode]"));
  var buildOnlyEls = Array.prototype.slice.call(document.querySelectorAll(".build-only"));
  var proofOnlyEls = Array.prototype.slice.call(document.querySelectorAll(".proof-only"));
  var runBtn = document.getElementById("run-btn");
  var runBtnLabel = document.getElementById("run-btn-label");
  var idleHeadline = document.getElementById("idle-headline");
  var idleSubcopy = document.getElementById("idle-subcopy");
  var idleStep4Name = document.getElementById("idle-step4-name");
  var idleStep4Desc = document.getElementById("idle-step4-desc");
  var liveStep4Name = document.getElementById("live-step4-name");

  function setMode(mode) {
    state.mode = mode;
    modeButtons.forEach(function (btn) {
      var active = btn.dataset.mode === mode;
      btn.classList.toggle("active", active);
      btn.setAttribute("aria-selected", active ? "true" : "false");
    });
    buildOnlyEls.forEach(function (el) { el.classList.toggle("hidden", mode !== "build"); });
    proofOnlyEls.forEach(function (el) { el.classList.toggle("hidden", mode !== "proof"); });
    if (runBtnLabel) {
      runBtnLabel.textContent = mode === "build" ? "Build Read-Along EPUB" : "Proof Audiobook";
    }
    if (idleHeadline) {
      idleHeadline.textContent = mode === "build"
        ? "Turn any audiobook and ebook into a Read-Along EPUB\u00a03."
        : "Catch narrator misreads, omissions, and pauses locally.";
    }
    if (idleSubcopy) {
      idleSubcopy.textContent = mode === "build"
        ? "Drop a DRM-free EPUB and matching narration on the left. Whisper alignment, " +
          "SMIL packaging, and interactive proofing run directly on your machine."
        : "Compare studio narration against the manuscript and export timestamped pickup " +
          "sheets and DAW markers for REAPER, Audition, or Pro Tools.";
    }
    if (idleStep4Name) { idleStep4Name.textContent = mode === "build" ? "Package" : "Export"; }
    if (idleStep4Desc) {
      idleStep4Desc.textContent = mode === "build" ? "SMIL + Proof" : "Pickups + DAW";
    }
    if (liveStep4Name) { liveStep4Name.textContent = mode === "build" ? "Package" : "Export"; }
    syncPrecisionVisibility();
    updateRunReady();
  }
  modeButtons.forEach(function (btn) {
    btn.addEventListener("click", function () { setMode(btn.dataset.mode || "build"); });
  });

  // Input mode switch (Drop files vs Local paths)
  var inputModeBtns = Array.prototype.slice.call(document.querySelectorAll("[data-input-mode]"));
  var uploadWrap = document.getElementById("input-upload-wrap");
  var localWrap = document.getElementById("input-local-wrap");
  var localEpubInput = document.getElementById("local-epub");
  var localAudioInput = document.getElementById("local-audio");
  var sampleBtn = document.getElementById("load-sample-btn");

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

  // Detect optional Aesop sample on disk via GET /api/sample
  fetch("/api/sample")
    .then(function (r) { return r.json(); })
    .then(function (data) {
      if (data && data.available && data.epub && data.audio) {
        state.sampleData = data;
        if (sampleBtn) { sampleBtn.classList.remove("hidden"); }
      }
    })
    .catch(function () {});

  if (sampleBtn) {
    sampleBtn.addEventListener("click", function () {
      if (!state.sampleData) { return; }
      if (localEpubInput) { localEpubInput.value = state.sampleData.epub; }
      if (localAudioInput) { localAudioInput.value = state.sampleData.audio; }
      setError("");
      updateRunReady();
    });
  }

  // Segmented engine controls (Model, Highlighting, Format, DAW)
  function wireSegmented(selector, attr, onSelect) {
    var btns = Array.prototype.slice.call(document.querySelectorAll(selector));
    btns.forEach(function (btn) {
      btn.addEventListener("click", function () {
        var val = btn.dataset[attr] || "";
        btns.forEach(function (other) {
          var on = other === btn;
          other.classList.toggle("active", on);
          other.setAttribute("aria-pressed", on ? "true" : "false");
        });
        onSelect(val);
      });
    });
  }
  var modelHintEl = document.getElementById("model-hint");
  var syncPrecisionField = document.getElementById("word-sync-precision-field");
  var syncPrecisionSelect = document.getElementById("opt-sync-precision");
  var syncPrecisionHint = document.getElementById("sync-precision-hint");
  var advAlignerSelect = document.getElementById("opt-aligner");

  function syncPrecisionVisibility() {
    if (!syncPrecisionField) { return; }
    var show = state.mode === "build" && state.granularity === "word";
    syncPrecisionField.classList.toggle("hidden", !show);
  }

  function updateSyncPrecisionHint(val) {
    if (!syncPrecisionHint) { return; }
    if (val === "qwen3") {
      syncPrecisionHint.textContent = "Qwen3 phoneme boundaries (<30ms, Apache-2.0)";
    } else if (val === "mms") {
      syncPrecisionHint.textContent = "MMS_FA phoneme boundaries (<30ms, CC BY-NC 4.0)";
    } else {
      syncPrecisionHint.textContent = syncPrecisionHint.dataset.defaultHint ||
        "Built-in acoustic onset snap (AGPL-3.0)";
    }
  }

  function setAligner(val) {
    var clean = String(val || "").trim();
    state.aligner = clean;
    if (advAlignerSelect && advAlignerSelect.value !== clean) {
      advAlignerSelect.value = clean;
    }
    if (syncPrecisionSelect) {
      var hasOption = Array.prototype.some.call(syncPrecisionSelect.options, function (opt) {
        return opt.value === clean;
      });
      if (hasOption && syncPrecisionSelect.value !== clean) {
        syncPrecisionSelect.value = clean;
      }
    }
    updateSyncPrecisionHint(clean);
  }

  if (syncPrecisionSelect) {
    syncPrecisionSelect.addEventListener("change", function () {
      setAligner(syncPrecisionSelect.value);
    });
  }
  if (advAlignerSelect) {
    advAlignerSelect.addEventListener("change", function () {
      setAligner(advAlignerSelect.value);
    });
  }

  wireSegmented("[data-model]", "model", function (val) {
    state.model = val || "large-v3-turbo";
    if (modelHintEl) { modelHintEl.textContent = MODEL_HINTS[state.model] || state.model; }
  });
  wireSegmented("[data-granularity]", "granularity", function (val) {
    state.granularity = val || "sentence";
    syncPrecisionVisibility();
  });
  wireSegmented("[data-preset]", "preset", function (val) {
    state.preset = val || "standard";
  });
  wireSegmented("[data-daw]", "daw", function (val) {
    state.daw = val || "reaper";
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
      if (hintEl) { hintEl.textContent = "Check Environment diagnostics"; }
      return;
    }
    if (state.jobRunning) {
      runBtn.disabled = true;
      if (hintEl) { hintEl.textContent = "Job running..."; }
      return;
    }
    runBtn.disabled = !ready;
    if (hintEl) {
      if (state.uploading) {
        hintEl.textContent = "Uploading files...";
      } else if (!ready) {
        hintEl.textContent = state.inputMode === "upload"
          ? "Add EPUB + audio"
          : "Enter EPUB + audio paths";
      } else {
        hintEl.textContent = "Ready";
      }
    }
  }

  // Upload list rendering
  function renderUploadList(kind) {
    var listEl = document.getElementById(kind === "epub" ? "epub-file-list" : "audio-file-list");
    var zoneEl = document.getElementById(kind === "epub" ? "drop-epub" : "drop-audio");
    if (!listEl) { return; }
    listEl.innerHTML = "";
    var items = kind === "epub"
      ? (state.uploads.epub ? [state.uploads.epub] : [])
      : state.uploads.audio;
    if (zoneEl) { zoneEl.classList.toggle("has-files", items.length > 0); }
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
      rmBtn.setAttribute("aria-label", "Remove " + item.name);
      rmBtn.textContent = "\u00d7";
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

  // Stage switching (idle | running | completed | failed)
  var stageIdle = document.getElementById("stage-idle");
  var stageRunning = document.getElementById("stage-running");
  var stageCompleted = document.getElementById("stage-completed");
  var stageFailed = document.getElementById("stage-failed");

  function setStage(name) {
    if (stageIdle) { stageIdle.classList.toggle("hidden", name !== "idle"); }
    if (stageRunning) { stageRunning.classList.toggle("hidden", name !== "running"); }
    if (stageCompleted) { stageCompleted.classList.toggle("hidden", name !== "completed"); }
    if (stageFailed) { stageFailed.classList.toggle("hidden", name !== "failed"); }
  }

  // Live 4-stage pipeline parser
  var runTitleEl = document.getElementById("run-title");
  var runElapsedEl = document.getElementById("run-elapsed");
  var runLogEl = document.getElementById("run-log");
  var liveSteps = [1, 2, 3, 4].map(function (n) {
    return {
      el: document.getElementById("live-step-" + n),
      ind: document.getElementById("live-ind-" + n),
      snip: document.getElementById("live-snip-" + n)
    };
  });

  function compactSnippet(line) {
    var clean = String(line || "").replace(/\s+/g, " ").trim();
    // Hide long absolute temp directory prefixes while keeping filenames readable
    clean = clean.replace(/[A-Za-z]:\\[^\s]*\\([^\\\s]+)/g, "$1");
    clean = clean.replace(/\/(?:tmp|var|Users|home)[^\s]*\/([^/\s]+)/g, "$1");
    if (clean.length > 72) { return clean.slice(0, 69) + "..."; }
    return clean;
  }

  function classifyLogStage(line) {
    var low = String(line || "").toLowerCase().trim();
    if (!low) { return 0; }
    if (
      low.indexOf("wrote") !== -1 || low.indexOf("patched") !== -1 ||
      low.indexOf("packag") !== -1
    ) {
      return 4;
    }
    if (
      low.indexOf("align") !== -1 || low.indexOf("refin") !== -1 ||
      low.indexOf("analyz") !== -1
    ) {
      return 3;
    }
    if (
      low.indexOf("prepar") !== -1 || low.indexOf("transcrib") !== -1 ||
      low.indexOf("whisper") !== -1 || low.indexOf("cache") !== -1 || low.indexOf("audio") !== -1
    ) {
      return 2;
    }
    if (
      low.indexOf("reading") !== -1 || low.indexOf("starting") !== -1 ||
      low.indexOf("probe") !== -1
    ) {
      return 1;
    }
    return 0;
  }

  function setStepIndicator(indEl, stepState) {
    if (!indEl) { return; }
    indEl.innerHTML = "";
    if (stepState === "done") {
      indEl.innerHTML =
        '<svg class="step-check" viewBox="0 0 16 16" fill="none" aria-hidden="true">' +
        '<path d="M3.2 8.4L6.5 11.7L13 4.6" stroke="currentColor" stroke-width="1.8" ' +
        'stroke-linecap="round" stroke-linejoin="round"/></svg>';
    } else if (stepState === "active") {
      var dot = document.createElement("span");
      dot.className = "pulse-dot";
      indEl.appendChild(dot);
    } else {
      var ring = document.createElement("span");
      ring.className = "step-ring";
      indEl.appendChild(ring);
    }
  }

  function updateLivePipeline(logs, doneAll) {
    var activeStage = 1;
    var snippets = { 1: "Waiting...", 2: "Waiting...", 3: "Waiting...", 4: "Waiting..." };
    logs.forEach(function (line) {
      var st = classifyLogStage(line);
      if (st > 0) {
        if (st > activeStage) { activeStage = st; }
        snippets[st] = compactSnippet(line);
      } else {
        snippets[activeStage] = compactSnippet(line);
      }
    });
    liveSteps.forEach(function (step, idx) {
      var num = idx + 1;
      var st = "pending";
      if (doneAll || num < activeStage) { st = "done"; }
      else if (num === activeStage) { st = "active"; }
      if (step.el) { step.el.dataset.state = st; }
      setStepIndicator(step.ind, st);
      if (step.snip) {
        step.snip.textContent = st === "pending" ? "Queued" : snippets[num];
      }
    });
  }

  // Completed & Failed Stage Rendering
  var resultStatusEl = document.getElementById("result-status");
  var resultMetricsEl = document.getElementById("result-metrics");
  var resultActionsEl = document.getElementById("result-actions");
  var completedWarningEl = document.getElementById("completed-warning");
  var completedLogDrawer = document.getElementById("completed-log-drawer");
  var completedLogEl = document.getElementById("completed-log");
  var completedSidecarsDrawer = document.getElementById("completed-sidecars-drawer");
  var noProofWrap = document.getElementById("no-proof-wrap");
  var artifactListEl = document.getElementById("artifact-list");
  var artifactTipEl = document.getElementById("artifact-tip");
  var failedMsgEl = document.getElementById("failed-msg");
  var failedLogEl = document.getElementById("failed-log");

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

  function makeDownloadBtn(art, labelText, primary) {
    var link = document.createElement("a");
    link.href = art.download_url || art.url;
    link.className = primary ? "bar-btn bar-btn-primary" : "bar-btn";
    link.setAttribute("download", art.filename || "");
    var span = document.createElement("span");
    span.textContent = labelText;
    link.appendChild(span);
    if (art.size) {
      var sz = document.createElement("span");
      sz.className = "bar-btn-size";
      sz.textContent = formatBytes(art.size);
      link.appendChild(sz);
    }
    return link;
  }

  function renderCompleted(job) {
    if (resultStatusEl) {
      var isWarn = job.status === "completed_with_warnings";
      resultStatusEl.className = isWarn ? "status-pill status-warn" : "status-pill status-ok";
      resultStatusEl.innerHTML = "";
      var dot = document.createElement("span");
      dot.className = "pill-dot";
      resultStatusEl.appendChild(dot);
      resultStatusEl.appendChild(document.createTextNode(isWarn ? "Warnings" : "Complete"));
    }
    if (completedWarningEl) {
      if (job.warning) {
        completedWarningEl.textContent = job.warning;
        completedWarningEl.classList.remove("hidden");
      } else {
        completedWarningEl.classList.add("hidden");
      }
    }

    if (resultMetricsEl) {
      resultMetricsEl.innerHTML = "";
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
          addMetric(resultMetricsEl, Number(m.max_drift).toFixed(2) + "s", "DRIFT", driftCls);
        }
        if (m.device) {
          addMetric(resultMetricsEl, String(m.device).toUpperCase(), "", "metric-info");
        }
        addMetric(resultMetricsEl, Number(job.elapsed_seconds || 0).toFixed(1) + "s", "", "");
      } else {
        addMetric(resultMetricsEl, String(m.total_issues || 0), "ISSUES", "");
        addMetric(resultMetricsEl, String(m.omission || 0), "OMIT", "");
        addMetric(resultMetricsEl, String(m.substitution || 0), "SUB", "");
        addMetric(resultMetricsEl, String(m.insertion || 0), "INS", "");
        addMetric(resultMetricsEl, String(m.long_pause || 0), "PAUSE", "");
        if (m.coverage_rate !== undefined && m.coverage_rate !== null) {
          addMetric(resultMetricsEl, formatPct(m.coverage_rate), "TIMED", "metric-ok");
        }
      }
    }

    if (resultActionsEl) {
      resultActionsEl.innerHTML = "";
      var arts = job.artifacts || [];
      var byKind = {};
      arts.forEach(function (a) { byKind[a.kind] = a; });

      var sidecars = arts.filter(function (a) {
        return a.kind === "align_json" || a.kind === "sidecar_vtt";
      });
      if (byKind.epub) {
        resultActionsEl.appendChild(makeDownloadBtn(byKind.epub, "Download EPUB", true));
      } else if (byKind.pickups_md) {
        resultActionsEl.appendChild(makeDownloadBtn(byKind.pickups_md, "Download Pickups", true));
      }
      if (byKind.pickups_csv) {
        resultActionsEl.appendChild(makeDownloadBtn(byKind.pickups_csv, "CSV", false));
      }
      if (byKind.markers) {
        resultActionsEl.appendChild(makeDownloadBtn(byKind.markers, "DAW Markers", false));
      }
      if (byKind.report_json) {
        resultActionsEl.appendChild(makeDownloadBtn(byKind.report_json, "Report JSON", false));
      }
      if (byKind.align_json) {
        resultActionsEl.appendChild(makeDownloadBtn(byKind.align_json, "align.json", false));
      }
      if (completedSidecarsDrawer) {
        completedSidecarsDrawer.innerHTML = "";
        completedSidecarsDrawer.classList.add("hidden");
        sidecars.forEach(function (art) {
          completedSidecarsDrawer.appendChild(makeDownloadBtn(art, art.filename, false));
        });
      }
      if (sidecars.length > 0 && completedSidecarsDrawer) {
        var sidecarBtn = document.createElement("button");
        sidecarBtn.type = "button";
        sidecarBtn.className = "bar-btn";
        sidecarBtn.setAttribute("aria-expanded", "false");
        sidecarBtn.textContent = "Sidecars (" + sidecars.length + ")";
        sidecarBtn.addEventListener("click", function () {
          var isHidden = completedSidecarsDrawer.classList.toggle("hidden");
          sidecarBtn.classList.toggle("is-active", !isHidden);
          sidecarBtn.setAttribute("aria-expanded", String(!isHidden));
        });
        resultActionsEl.appendChild(sidecarBtn);
      }

      var logBtn = document.createElement("button");
      logBtn.type = "button";
      logBtn.className = "bar-btn";
      logBtn.setAttribute("aria-expanded", "false");
      logBtn.textContent = "Console Log";
      logBtn.addEventListener("click", function () {
        if (completedLogDrawer) {
          var isHidden = completedLogDrawer.classList.toggle("hidden");
          logBtn.classList.toggle("is-active", !isHidden);
          logBtn.setAttribute("aria-expanded", String(!isHidden));
        }
      });
      resultActionsEl.appendChild(logBtn);

      if (job.proof_url) {
        var openTab = document.createElement("a");
        openTab.href = job.proof_url;
        openTab.target = "_blank";
        openTab.rel = "noopener";
        openTab.className = "bar-btn";
        openTab.textContent = "Open Full Tab \u2197";
        resultActionsEl.appendChild(openTab);
      }
    }

    if (completedLogDrawer) { completedLogDrawer.classList.add("hidden"); }
    if (completedLogEl) { completedLogEl.textContent = state.allLogs.join("\n"); }

    if (job.proof_url && workbenchFrame) {
      if (noProofWrap) { noProofWrap.classList.add("hidden"); }
      workbenchFrame.classList.remove("hidden");
      var sep = job.proof_url.indexOf("?") === -1 ? "?" : "&";
      workbenchFrame.src = job.proof_url + sep + "embed=1";
    } else {
      if (workbenchFrame) {
        workbenchFrame.classList.add("hidden");
        workbenchFrame.src = "about:blank";
      }
      if (noProofWrap && artifactListEl) {
        artifactListEl.innerHTML = "";
        var epubName = "your-book-readalong.epub";
        (job.artifacts || []).forEach(function (art) {
          if (art.kind === "epub" && art.filename) { epubName = art.filename; }
          var row = document.createElement("a");
          row.className = "artifact-row";
          row.href = art.download_url || art.url;
          row.setAttribute("download", art.filename || "");
          var left = document.createElement("div");
          var nm = document.createElement("div");
          nm.className = "artifact-row-name";
          nm.textContent = art.label || art.filename;
          var fn = document.createElement("div");
          fn.className = "artifact-row-file";
          fn.textContent = art.filename || "";
          left.appendChild(nm);
          left.appendChild(fn);
          var sz = document.createElement("span");
          sz.className = "bar-btn-size";
          sz.textContent = formatBytes(art.size);
          row.appendChild(left);
          row.appendChild(sz);
          artifactListEl.appendChild(row);
        });
        if (artifactTipEl) {
          artifactTipEl.textContent = "Verify locally anytime: readalign check " + epubName;
        }
        noProofWrap.classList.remove("hidden");
      }
    }
    setStage("completed");
  }

  function renderFailed(job) {
    if (failedMsgEl) {
      failedMsgEl.textContent = job.error || "Execution failed. Inspect console output below.";
    }
    if (failedLogEl) {
      failedLogEl.textContent = state.allLogs.join("\n");
    }
    setStage("failed");
  }

  // Live job polling
  function pollJob() {
    if (!state.activeJobId) { return; }
    fetch("/api/jobs/" + encodeURIComponent(state.activeJobId) + "?since=" + state.logOffset)
      .then(function (r) { return r.json(); })
      .then(function (job) {
        if (!job || !job.id) { return; }
        if (runElapsedEl) {
          runElapsedEl.textContent = Number(job.elapsed_seconds || 0).toFixed(1) + "s";
        }
        if (job.logs && job.logs.length) {
          state.allLogs = state.allLogs.concat(job.logs);
          state.logOffset = Number(job.log_total || state.allLogs.length);
          if (runLogEl) {
            runLogEl.textContent = state.allLogs.join("\n");
            runLogEl.scrollTop = runLogEl.scrollHeight;
          }
        }
        updateLivePipeline(state.allLogs, false);

        if (job.status === "queued" || job.status === "running") {
          state.pollTimer = window.setTimeout(pollJob, 550);
          return;
        }

        if (job.status === "succeeded" || job.status === "completed_with_warnings") {
          state.jobRunning = false;
          updateLivePipeline(state.allLogs, true);
          renderCompleted(job);
        } else {
          state.jobRunning = false;
          renderFailed(job);
        }
        updateRunReady();
      })
      .catch(function () {
        state.pollTimer = window.setTimeout(pollJob, 1400);
      });
  }

  function collectOptions() {
    var outEl = document.getElementById("local-out");
    var proofEl = document.getElementById("opt-proof-report");
    var langEl = document.getElementById("opt-language");
    var alignerEl = document.getElementById("opt-aligner");
    var pauseEl = document.getElementById("opt-pause");
    var minConfEl = document.getElementById("opt-min-confidence");
    var skipEl = document.getElementById("opt-skip-doc");
    var batchEl = document.getElementById("opt-batch-size");
    var lowConfEl = document.getElementById("opt-low-conf");
    var asrBackendEl = document.getElementById("opt-asr-backend");
    var deviceEl = document.getElementById("opt-device");
    var chaptersEl = document.getElementById("opt-chapters");
    var audioFormatEl = document.getElementById("opt-audio-format");
    var splitChaptersEl = document.getElementById("opt-split-chapters");
    var maxTrackEl = document.getElementById("opt-max-track-minutes");
    var highlightColorEl = document.getElementById("opt-highlight-color");
    var narratorEl = document.getElementById("opt-narrator");
    var maxTrackVal = maxTrackEl && maxTrackEl.value !== "" ? Number(maxTrackEl.value) : 45;
    var minConfVal = minConfEl && minConfEl.value !== "" ? Number(minConfEl.value) : 0.75;
    return {
      mode: state.mode,
      input_mode: state.inputMode,
      session: uploadSession,
      epub_path: localEpubInput ? localEpubInput.value.trim() : "",
      audio_path: localAudioInput ? localAudioInput.value.trim() : "",
      out_dir: outEl ? outEl.value.trim() : "",
      model: state.model,
      granularity: state.granularity,
      preset: state.preset,
      accessibility_metadata: state.preset === "apple-books",
      audio_format: audioFormatEl ? audioFormatEl.value : "auto",
      split_chapters: splitChaptersEl ? splitChaptersEl.value : "auto",
      max_track_minutes: maxTrackVal,
      asr_backend: asrBackendEl ? asrBackendEl.value : "auto",
      device: deviceEl ? deviceEl.value : "auto",
      highlight_color: highlightColorEl ? highlightColorEl.value.trim() : "",
      narrator: narratorEl ? narratorEl.value.trim() : "",
      chapters: chaptersEl ? chaptersEl.value.trim() : "",
      proof_report: Boolean(proofEl && proofEl.checked),
      language: langEl ? langEl.value.trim() : "",
      aligner: state.aligner || (alignerEl ? alignerEl.value.trim() : ""),
      daw: state.daw,
      long_pause_seconds: Number((pauseEl && pauseEl.value) || 2.5),
      min_confidence: minConfVal,
      skip_doc: skipEl ? skipEl.value.trim() : "",
      batch_size: Number((batchEl && batchEl.value) || 1),
      include_low_confidence: Boolean(lowConfEl && lowConfEl.checked)
    };
  }

  function showToolResult(el, text, isOk) {
    if (!el) { return; }
    el.textContent = text;
    el.classList.remove("hidden", "is-ok", "is-err");
    el.classList.add(isOk ? "is-ok" : "is-err");
  }

  function postJson(url, payload) {
    return fetch(url, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        "X-ReadAlign-Token": TOKEN
      },
      body: JSON.stringify(payload)
    }).then(function (r) {
      return r.json().then(function (data) { return { ok: r.ok, data: data }; });
    });
  }

  var checkBtn = document.getElementById("tool-check-btn");
  var checkResultEl = document.getElementById("tool-check-result");
  if (checkBtn) {
    checkBtn.addEventListener("click", function () {
      var epubEl = document.getElementById("tool-check-epub");
      var a11yEl = document.getElementById("tool-check-a11y");
      var presetEl = document.getElementById("tool-check-preset");
      checkBtn.disabled = true;
      showToolResult(checkResultEl, "Checking EPUB...", true);
      postJson("/api/check", {
        epub_path: epubEl ? epubEl.value.trim() : "",
        accessibility: Boolean(a11yEl && a11yEl.checked),
        preset: presetEl ? presetEl.value : "standard"
      })
        .then(function (res) {
          if (!res.ok) {
            showToolResult(
              checkResultEl,
              (res.data && res.data.error) || "Check failed.",
              false
            );
            return;
          }
          var d = res.data || {};
          var errs = d.errors || [];
          var warns = d.warnings || [];
          var lines = [
            "Result: " + (d.ok ? "OK" : "ISSUES FOUND"),
            "Overlays: " + (d.overlays !== undefined ? d.overlays : "-") +
              " | Sentences: " + (d.sentences !== undefined ? d.sentences : "-") +
              (d.clips !== undefined ? " | Clips: " + d.clips : "")
          ];
          if (errs.length) { lines.push("Errors: " + errs.join("; ")); }
          if (warns.length) { lines.push("Warnings: " + warns.join("; ")); }
          showToolResult(checkResultEl, lines.join("\n"), Boolean(d.ok));
        })
        .catch(function (err) {
          var msg = err && err.message ? err.message : "Request failed.";
          showToolResult(checkResultEl, msg, false);
        })
        .then(function () { checkBtn.disabled = false; });
    });
  }

  var patchBtn = document.getElementById("tool-patch-btn");
  var patchResultEl = document.getElementById("tool-patch-result");
  if (patchBtn) {
    patchBtn.addEventListener("click", function () {
      var epubEl = document.getElementById("tool-patch-epub");
      var audioEl = document.getElementById("tool-patch-audio");
      var alignEl = document.getElementById("tool-patch-align");
      var outEl = document.getElementById("tool-patch-out");
      var clipEl = document.getElementById("tool-patch-clip-times");
      var opts = collectOptions();
      patchBtn.disabled = true;
      showToolResult(patchResultEl, "Patching EPUB...", true);
      postJson("/api/patch", {
        epub_path: epubEl ? epubEl.value.trim() : "",
        audio_path: audioEl ? audioEl.value.trim() : "",
        align_path: alignEl ? alignEl.value.trim() : "",
        out_path: outEl ? outEl.value.trim() : "",
        prefer_clip_times: Boolean(clipEl && clipEl.checked),
        granularity: opts.granularity,
        preset: opts.preset,
        audio_format: opts.audio_format,
        split_chapters: opts.split_chapters,
        max_track_minutes: opts.max_track_minutes,
        highlight_color: opts.highlight_color,
        narrator: opts.narrator,
        language: opts.language,
        skip_doc: opts.skip_doc
      })
        .then(function (res) {
          if (!res.ok) {
            showToolResult(
              patchResultEl,
              (res.data && res.data.error) || "Patch failed.",
              false
            );
            return;
          }
          var outPath = (res.data && res.data.output) || "";
          showToolResult(patchResultEl, "Patched EPUB written:\n" + outPath, true);
        })
        .catch(function (err) {
          var msg = err && err.message ? err.message : "Request failed.";
          showToolResult(patchResultEl, msg, false);
        })
        .then(function () { patchBtn.disabled = false; });
    });
  }

  function startJob() {
    setError("");
    if (state.pollTimer) {
      window.clearTimeout(state.pollTimer);
      state.pollTimer = null;
    }
    var payload = collectOptions();

    state.jobRunning = true;
    updateRunReady();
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
          state.jobRunning = false;
          setError((res.data && res.data.error) || "Could not start job.");
          updateRunReady();
          return;
        }
        state.activeJobId = res.data.id;
        state.logOffset = 0;
        state.allLogs = [];
        if (runTitleEl) {
          runTitleEl.textContent = state.mode === "build"
            ? "Building Read-Along EPUB"
            : "Proofing Audiobook";
        }
        if (runElapsedEl) { runElapsedEl.textContent = "0.0s"; }
        if (runLogEl) { runLogEl.textContent = ""; }
        updateLivePipeline([], false);
        setStage("running");
        pollJob();
      })
      .catch(function (err) {
        state.jobRunning = false;
        setError(err && err.message ? err.message : "Failed to submit job.");
        updateRunReady();
      });
  }

  if (runBtn) {
    runBtn.addEventListener("click", startJob);
  }
  function isEditableTarget(target) {
    if (!target) { return false; }
    var tag = (target.tagName || "").toLowerCase();
    return tag === "input" || tag === "textarea" || tag === "select" || target.isContentEditable;
  }
  function toggleShortcuts(forceState) {
    if (!shortcutsPopover) { return; }
    var nextOpen = typeof forceState === "boolean"
      ? forceState
      : shortcutsPopover.classList.contains("hidden");
    shortcutsPopover.classList.toggle("hidden", !nextOpen);
  }
  if (shortcutsBtn) {
    shortcutsBtn.addEventListener("click", function () { toggleShortcuts(); });
  }
  if (shortcutsClose) {
    shortcutsClose.addEventListener("click", function () { toggleShortcuts(false); });
  }
  document.addEventListener("keydown", function (ev) {
    if (ev.key === "Escape") {
      setDrawerOpen(false);
      toggleShortcuts(false);
      return;
    }
    if ((ev.ctrlKey || ev.metaKey) && ev.key === "Enter") {
      if (runBtn && !runBtn.disabled) {
        ev.preventDefault();
        startJob();
      }
      return;
    }
    if (
      !isEditableTarget(ev.target) &&
      !ev.ctrlKey && !ev.metaKey && !ev.altKey &&
      ev.key === "?"
    ) {
      ev.preventDefault();
      toggleShortcuts();
    }
  });

  setMode("build");
  setInputMode("upload");
  setStage("idle");
  updateRunReady();
})();
"""


def render_studio_html(
    *,
    session_token: str,
    doctor_info: dict[str, Any],
    max_upload_bytes: int = DEFAULT_MAX_UPLOAD_BYTES,
) -> str:
    """Render the zero-dependency Booyaka Instrument v3 Studio Web Workbench HTML page."""
    accel = doctor_info.get("accelerator") or {}
    accel_device = str(accel.get("device") or "cpu").lower()
    accel_full_label = str(accel.get("label") or "CPU mode")
    accel_short = _short_accel_label(accel)
    if accel_device in {"cuda", "mlx"}:
        accel_cls = "telem-seg telem-ok"
    elif accel.get("warning"):
        accel_cls = "telem-seg telem-warn"
    else:
        accel_cls = "telem-seg"

    ffmpeg_ok = bool((doctor_info.get("ffmpeg") or {}).get("ok")) and bool(
        (doctor_info.get("ffprobe") or {}).get("ok")
    )
    ffmpeg_cls = "telem-seg telem-ok" if ffmpeg_ok else "telem-seg telem-err"
    ffmpeg_label = "FFMPEG OK" if ffmpeg_ok else "FFMPEG MISSING"

    doctor_text = format_doctor_report(doctor_info)
    extras = doctor_info.get("extras") or {}
    qwen3_installed = bool((extras.get("qwen3") or {}).get("installed"))
    mms_installed = bool((extras.get("refine") or {}).get("installed"))
    precision_options = ['<option value="" selected>Acoustic onset snap (built-in)</option>']
    if qwen3_installed:
        precision_options.append(
            '<option value="qwen3">Qwen3 phoneme sync (Apache-2.0)</option>'
        )
    if mms_installed:
        precision_options.append(
            '<option value="mms">MMS_FA phoneme sync (non-commercial)</option>'
        )
    if qwen3_installed or mms_installed:
        default_precision_hint = (
            "Built-in acoustic snap trims leading silence; phoneme sync hits <30ms"
        )
    else:
        default_precision_hint = (
            "Built-in acoustic onset snap (AGPL-3.0) \u00b7 "
            "install [qwen3] or [refine] for phoneme sync"
        )
    audio_accept = ",".join(sorted(AUDIO_EXTENSIONS))
    config_payload = {
        "token": session_token,
        "maxUploadBytes": max_upload_bytes,
        "envReady": bool(doctor_info.get("ok")),
    }

    epub_svg = (
        '<svg width="16" height="16" viewBox="0 0 16 16" fill="none" aria-hidden="true">'
        '<path d="M3 2.5h7.5L13 5v8.5H3V2.5z" stroke="currentColor" stroke-width="1.25"/>'
        '<path d="M5.5 7h5M5.5 9.75h5" stroke="currentColor" stroke-width="1.2"/>'
        "</svg>"
    )
    audio_svg = (
        '<svg width="16" height="16" viewBox="0 0 16 16" fill="none" aria-hidden="true">'
        '<path d="M2.5 6.5v3M5.25 4.25v7.5M8 2.5v11M10.75 4.75v6.5M13.5 6.5v3" '
        'stroke="currentColor" stroke-width="1.35" stroke-linecap="round"/>'
        "</svg>"
    )
    chevron_svg = (
        '<svg class="{cls}" viewBox="0 0 16 16" fill="none" aria-hidden="true">'
        '<path d="M4.25 6.25L8 10l3.75-3.75" stroke="currentColor" stroke-width="1.4" '
        'stroke-linecap="round" stroke-linejoin="round"/>'
        "</svg>"
    )
    sun_svg = (
        '<svg id="icon-sun" class="hidden" width="15" height="15" viewBox="0 0 16 16" '
        'fill="none" aria-hidden="true">'
        '<circle cx="8" cy="8" r="3" stroke="currentColor" stroke-width="1.35"/>'
        '<path d="M8 1.75v1.5M8 12.75v1.5M1.75 8h1.5M12.75 8h1.5'
        'M3.6 3.6l1.05 1.05M11.35 11.35l1.05 1.05M12.4 3.6l-1.05 1.05'
        'M4.65 11.35L3.6 12.4" stroke="currentColor" stroke-width="1.3" '
        'stroke-linecap="round"/>'
        "</svg>"
    )
    moon_svg = (
        '<svg id="icon-moon" width="15" height="15" viewBox="0 0 16 16" '
        'fill="none" aria-hidden="true">'
        '<path d="M12.75 9.9A5.25 5.25 0 0 1 6.1 3.25a5.5 5.5 0 1 0 6.65 6.65z" '
        'stroke="currentColor" stroke-width="1.35" stroke-linejoin="round"/>'
        "</svg>"
    )

    return (
        "<!doctype html>\n"
        '<html lang="en">\n'
        "<head>\n"
        '<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
        "<title>readalign / STUDIO</title>\n"
        f"<style>{_STUDIO_CSS}</style>\n"
        "</head>\n"
        "<body>\n"
        '<div class="studio-shell">\n'
        '<header class="topbar">\n'
        '<div class="topbar-left">\n'
        f"{_BOOYAKA_EMBLEM_SVG}\n"
        '<span class="brand-name">readalign</span>\n'
        '<span class="brand-sep" aria-hidden="true">/</span>\n'
        '<span class="brand-sub">STUDIO</span>\n'
        f'<span class="brand-ver">v{html.escape(__version__)}</span>\n'
        "</div>\n"
        '<nav class="topbar-tabs" role="tablist" aria-label="Studio workflow">\n'
        '<button type="button" class="mode-tab active" role="tab" aria-selected="true" '
        'data-mode="build">Build Read-Along</button>\n'
        '<button type="button" class="mode-tab" role="tab" aria-selected="false" '
        'data-mode="proof">Proof Audiobook</button>\n'
        "</nav>\n"
        '<div class="topbar-right">\n'
        f'<button type="button" class="telemetry-btn" id="doctor-toggle" '
        f'title="{html.escape(accel_full_label)} | Click for environment diagnostics">\n'
        f'<span class="{accel_cls}"><span class="telem-dot"></span>'
        f"{html.escape(accel_short)}</span>\n"
        f'<span class="{ffmpeg_cls}">{html.escape(ffmpeg_label)}</span>\n'
        "</button>\n"
        '<button type="button" class="icon-btn" id="shortcuts-toggle" '
        'aria-label="Keyboard shortcuts" title="Keyboard shortcuts (?)">?</button>\n'
        '<button type="button" class="icon-btn" id="theme-toggle" '
        'aria-label="Switch light/dark theme" title="Switch light/dark theme">'
        f"{sun_svg}{moon_svg}</button>\n"
        "</div>\n"
        "</header>\n"
        '<div class="studio-body">\n'
        '<aside class="control-rail" aria-label="Studio controls">\n'
        '<div class="rail-scroll">\n'
        '<section class="rail-sec" aria-label="Source files">\n'
        '<div class="sec-head">\n'
        '<h2 class="sec-title">01 / SOURCE</h2>\n'
        '<div class="seg-bar seg-bar-compact" role="group" aria-label="Input method">\n'
        '<button type="button" class="seg-opt active" data-input-mode="upload">'
        "Drop files</button>\n"
        '<button type="button" class="seg-opt" data-input-mode="local">'
        "Local paths</button>\n"
        "</div>\n"
        "</div>\n"
        '<div id="input-upload-wrap" class="drop-stack">\n'
        '<div class="drop-zone" id="drop-epub" tabindex="0" role="button" '
        'aria-label="Upload EPUB file">\n'
        f'<div class="drop-top"><span class="drop-icon">{epub_svg}</span>'
        '<div class="drop-copy">'
        '<div class="drop-title-row"><span class="drop-tag">EPUB</span>'
        '<span class="drop-label">Ebook manuscript</span></div>'
        '<div class="drop-hint">Drop DRM-free .epub or click to browse</div>'
        "</div></div>\n"
        '<input type="file" id="input-epub" accept=".epub" class="hidden">\n'
        '<div class="progress-track hidden" id="epub-progress">'
        '<div class="progress-fill" id="epub-progress-fill"></div></div>\n'
        '<div class="file-list" id="epub-file-list"></div>\n'
        "</div>\n"
        '<div class="drop-zone" id="drop-audio" tabindex="0" role="button" '
        'aria-label="Upload audiobook files">\n'
        f'<div class="drop-top"><span class="drop-icon">{audio_svg}</span>'
        '<div class="drop-copy">'
        '<div class="drop-title-row"><span class="drop-tag">AUDIO</span>'
        '<span class="drop-label">Narration tracks</span></div>'
        '<div class="drop-hint">Drop .mp3, .m4b, .m4a, .opus, .wav, .flac</div>'
        "</div></div>\n"
        f'<input type="file" id="input-audio" accept="{html.escape(audio_accept)}" '
        'multiple class="hidden">\n'
        '<div class="progress-track hidden" id="audio-progress">'
        '<div class="progress-fill" id="audio-progress-fill"></div></div>\n'
        '<div class="file-list" id="audio-file-list"></div>\n'
        "</div>\n"
        "</div>\n"
        '<div id="input-local-wrap" class="field-stack hidden">\n'
        '<div class="field">'
        '<label class="field-label" for="local-epub">EPUB file path</label>'
        '<input type="text" id="local-epub" class="text-input text-input-mono" '
        'placeholder="/path/to/book.epub">'
        "</div>\n"
        '<div class="field">'
        '<label class="field-label" for="local-audio">Audio file or folder</label>'
        '<input type="text" id="local-audio" class="text-input text-input-mono" '
        'placeholder="/path/to/audiobook.m4b or folder/">'
        "</div>\n"
        '<div class="field">'
        '<label class="field-label" for="local-out">Output folder (optional)</label>'
        '<input type="text" id="local-out" class="text-input text-input-mono" '
        'placeholder="Blank uses temporary Studio job dir">'
        "</div>\n"
        '<button type="button" id="load-sample-btn" class="ghost-btn hidden">'
        "Load Aesop sample</button>\n"
        "</div>\n"
        "</section>\n"
        '<section class="rail-sec" aria-label="Engine configuration">\n'
        '<div class="sec-head"><h2 class="sec-title">02 / ENGINE</h2></div>\n'
        '<div class="field-stack">\n'
        '<div class="field">'
        '<span class="field-label">Whisper model</span>'
        '<div class="seg-bar" role="group" aria-label="Transcription model">'
        '<button type="button" class="seg-opt active" aria-pressed="true" '
        'data-model="large-v3-turbo">Turbo</button>'
        '<button type="button" class="seg-opt" aria-pressed="false" '
        'data-model="small">Small</button>'
        '<button type="button" class="seg-opt" aria-pressed="false" '
        'data-model="tiny.en">Tiny</button>'
        "</div>"
        '<span class="field-hint" id="model-hint">large-v3-turbo \u00b7 best accuracy</span>'
        "</div>\n"
        '<div class="field build-only">'
        '<span class="field-label">Highlighting</span>'
        '<div class="seg-bar" role="group" aria-label="Highlighting granularity">'
        '<button type="button" class="seg-opt active" aria-pressed="true" '
        'data-granularity="sentence">Sentence</button>'
        '<button type="button" class="seg-opt" aria-pressed="false" '
        'data-granularity="word">Word-by-word</button>'
        "</div>"
        "</div>\n"
        '<div class="field hidden" id="word-sync-precision-field">'
        '<label class="field-label" for="opt-sync-precision">Sync precision</label>'
        '<div class="select-wrap">'
        '<select id="opt-sync-precision" class="custom-select" '
        'aria-label="Word sync precision">'
        f'{"".join(precision_options)}'
        "</select>"
        f'{chevron_svg.format(cls="select-chevron")}'
        "</div>"
        f'<span class="field-hint" id="sync-precision-hint" '
        f'data-default-hint="{html.escape(default_precision_hint, quote=True)}">'
        f"{html.escape(default_precision_hint)}</span>"
        "</div>\n"
        '<div class="field build-only">'
        '<span class="field-label">Format</span>'
        '<div class="seg-bar" role="group" aria-label="Output format preset">'
        '<button type="button" class="seg-opt active" aria-pressed="true" '
        'data-preset="standard">EPUB 3.3</button>'
        '<button type="button" class="seg-opt" aria-pressed="false" '
        'data-preset="apple-books">Apple Books + A11y</button>'
        "</div>"
        "</div>\n"
        '<label class="switch-row build-only">'
        '<span class="switch-copy">'
        '<span class="switch-title">Proofing report</span>'
        '<span class="switch-sub">Embed interactive Read-Along &amp; QA workbench</span>'
        "</span>"
        '<span class="sw-control">'
        '<input type="checkbox" class="sw-input" id="opt-proof-report" checked>'
        '<span class="sw-track" aria-hidden="true"><span class="sw-thumb"></span></span>'
        "</span>"
        "</label>\n"
        '<div class="field proof-only hidden">'
        '<span class="field-label">DAW markers</span>'
        '<div class="seg-bar" role="group" aria-label="DAW marker format">'
        '<button type="button" class="seg-opt active" aria-pressed="true" '
        'data-daw="reaper">REAPER</button>'
        '<button type="button" class="seg-opt" aria-pressed="false" '
        'data-daw="audition">Audition</button>'
        '<button type="button" class="seg-opt" aria-pressed="false" '
        'data-daw="protools">Pro Tools</button>'
        "</div>"
        "</div>\n"
        '<div class="field proof-only hidden">'
        '<label class="field-label" for="opt-pause">Long-pause threshold</label>'
        '<div class="input-unit-wrap">'
        '<input type="number" id="opt-pause" class="text-input" '
        'value="2.5" min="0.5" max="30" step="0.5">'
        '<span class="input-unit">s</span>'
        "</div>"
        "</div>\n"
        '<label class="switch-row proof-only hidden">'
        '<span class="switch-copy">'
        '<span class="switch-title">Include low-ASR guesses</span>'
        '<span class="switch-sub">Keep low-confidence Whisper diffs in pickup exports</span>'
        "</span>"
        '<span class="sw-control">'
        '<input type="checkbox" class="sw-input" id="opt-low-conf">'
        '<span class="sw-track" aria-hidden="true"><span class="sw-thumb"></span></span>'
        "</span>"
        "</label>\n"
        "</div>\n"
        "</section>\n"
        '<section class="rail-sec" aria-label="Advanced options">\n'
        '<details class="adv-drawer">\n'
        '<summary><span class="sec-title">03 / ADVANCED</span>'
        f'{chevron_svg.format(cls="adv-chevron")}</summary>\n'
        '<div class="adv-body">\n'
        '<div class="adv-pair">'
        '<div class="field">'
        '<label class="field-label" for="opt-language">Language</label>'
        '<input type="text" id="opt-language" class="text-input" '
        'placeholder="Auto (en, es, fr)">'
        "</div>"
        '<div class="field">'
        '<label class="field-label" for="opt-batch-size">Batch size</label>'
        '<input type="number" id="opt-batch-size" class="text-input text-input-mono" '
        'value="1" min="1" max="32" step="1">'
        "</div>"
        "</div>\n"
        '<div class="adv-pair-even">'
        '<div class="field">'
        '<label class="field-label" for="opt-asr-backend">ASR backend</label>'
        '<div class="select-wrap">'
        '<select id="opt-asr-backend" class="custom-select">'
        '<option value="auto" selected>Auto</option>'
        '<option value="faster-whisper">faster-whisper</option>'
        '<option value="mlx">MLX (Apple Silicon)</option>'
        "</select>"
        f'{chevron_svg.format(cls="select-chevron")}'
        "</div></div>"
        '<div class="field">'
        '<label class="field-label" for="opt-device">Device</label>'
        '<div class="select-wrap">'
        '<select id="opt-device" class="custom-select">'
        '<option value="auto" selected>Auto</option>'
        '<option value="cuda">CUDA GPU</option>'
        '<option value="cpu">CPU</option>'
        "</select>"
        f'{chevron_svg.format(cls="select-chevron")}'
        "</div></div>"
        "</div>\n"
        '<div class="adv-pair-even build-only">'
        '<div class="field">'
        '<label class="field-label" for="opt-audio-format">Audio format</label>'
        '<div class="select-wrap">'
        '<select id="opt-audio-format" class="custom-select">'
        '<option value="auto" selected>Auto</option>'
        '<option value="mp3">MP3</option>'
        '<option value="aac">AAC (.m4a)</option>'
        "</select>"
        f'{chevron_svg.format(cls="select-chevron")}'
        "</div></div>"
        '<div class="field">'
        '<label class="field-label" for="opt-split-chapters">Split chapters</label>'
        '<div class="select-wrap">'
        '<select id="opt-split-chapters" class="custom-select">'
        '<option value="auto" selected>Auto</option>'
        '<option value="always">Always</option>'
        '<option value="never">Never</option>'
        "</select>"
        f'{chevron_svg.format(cls="select-chevron")}'
        "</div></div>"
        "</div>\n"
        '<div class="adv-pair-even build-only">'
        '<div class="field">'
        '<label class="field-label" for="opt-max-track-minutes">Max track (min)</label>'
        '<input type="number" id="opt-max-track-minutes" class="text-input text-input-mono" '
        'value="45" min="0" step="1">'
        "</div>"
        '<div class="field">'
        '<label class="field-label" for="opt-highlight-color">Highlight color</label>'
        '<input type="text" id="opt-highlight-color" class="text-input text-input-mono" '
        'placeholder="#ffe082">'
        "</div>"
        "</div>\n"
        '<div class="field build-only">'
        '<label class="field-label" for="opt-narrator">Narrator</label>'
        '<input type="text" id="opt-narrator" class="text-input" '
        'placeholder="media:narrator metadata">'
        "</div>\n"
        '<div class="field proof-only hidden">'
        '<label class="field-label" for="opt-min-confidence">Min ASR confidence</label>'
        '<input type="number" id="opt-min-confidence" class="text-input text-input-mono" '
        'value="0.75" min="0" max="1" step="0.05">'
        "</div>\n"
        '<div class="field">'
        '<label class="field-label" for="opt-chapters">Chapters JSON (optional)</label>'
        '<input type="text" id="opt-chapters" class="text-input text-input-mono" '
        'placeholder="/path/to/chapters.json">'
        "</div>\n"
        '<div class="field build-only">'
        '<label class="field-label" for="opt-aligner">Forced aligner</label>'
        '<div class="select-wrap">'
        '<select id="opt-aligner" class="custom-select">'
        '<option value="" selected>Acoustic onset snap (built-in)</option>'
        '<option value="qwen3">Qwen3-ForcedAligner (recommended)</option>'
        '<option value="mms">MMS-300m (CC BY-NC 4.0)</option>'
        "</select>"
        f'{chevron_svg.format(cls="select-chevron")}'
        "</div>"
        "</div>\n"
        '<div class="field">'
        '<label class="field-label" for="opt-skip-doc">Skip documents</label>'
        '<input type="text" id="opt-skip-doc" class="text-input text-input-mono" '
        'placeholder="cover.xhtml, toc.xhtml">'
        "</div>\n"
        "</div>\n"
        "</details>\n"
        "</section>\n"
        '<section class="rail-sec" aria-label="Check and patch tools">\n'
        '<details class="adv-drawer">\n'
        '<summary><span class="sec-title">04 / CHECK &amp; PATCH</span>'
        f'{chevron_svg.format(cls="adv-chevron")}</summary>\n'
        '<div class="adv-body">\n'
        '<span class="tool-heading">Check EPUB</span>\n'
        '<div class="field">'
        '<label class="field-label" for="tool-check-epub">EPUB path</label>'
        '<input type="text" id="tool-check-epub" class="text-input text-input-mono" '
        'placeholder="/path/to/readalong.epub">'
        "</div>\n"
        '<div class="adv-pair-even">'
        '<div class="field">'
        '<label class="field-label" for="tool-check-preset">Preset audit</label>'
        '<div class="select-wrap">'
        '<select id="tool-check-preset" class="custom-select">'
        '<option value="standard" selected>Standard</option>'
        '<option value="apple-books">Apple Books</option>'
        "</select>"
        f'{chevron_svg.format(cls="select-chevron")}'
        "</div></div>"
        '<label class="switch-row">'
        '<span class="switch-copy"><span class="switch-title">A11y</span></span>'
        '<span class="sw-control">'
        '<input type="checkbox" class="sw-input" id="tool-check-a11y">'
        '<span class="sw-track" aria-hidden="true"><span class="sw-thumb"></span></span>'
        "</span></label>"
        "</div>\n"
        '<button type="button" class="ghost-btn" id="tool-check-btn">Check EPUB</button>\n'
        '<pre class="tool-result hidden" id="tool-check-result" role="status"></pre>\n'
        '<div class="tool-divider"></div>\n'
        '<span class="tool-heading">Patch from align.json</span>\n'
        '<div class="field">'
        '<label class="field-label" for="tool-patch-epub">Source EPUB</label>'
        '<input type="text" id="tool-patch-epub" class="text-input text-input-mono" '
        'placeholder="/path/to/book.epub">'
        "</div>\n"
        '<div class="field">'
        '<label class="field-label" for="tool-patch-audio">Audio file or folder</label>'
        '<input type="text" id="tool-patch-audio" class="text-input text-input-mono" '
        'placeholder="/path/to/audio">'
        "</div>\n"
        '<div class="field">'
        '<label class="field-label" for="tool-patch-align">Edited align.json</label>'
        '<input type="text" id="tool-patch-align" class="text-input text-input-mono" '
        'placeholder="/path/to/align.json">'
        "</div>\n"
        '<div class="field">'
        '<label class="field-label" for="tool-patch-out">Output EPUB (optional)</label>'
        '<input type="text" id="tool-patch-out" class="text-input text-input-mono" '
        'placeholder="Blank writes <stem>-patched.epub">'
        "</div>\n"
        '<label class="switch-row">'
        '<span class="switch-copy">'
        '<span class="switch-title">Use clip_begin / clip_end</span>'
        "</span>"
        '<span class="sw-control">'
        '<input type="checkbox" class="sw-input" id="tool-patch-clip-times">'
        '<span class="sw-track" aria-hidden="true"><span class="sw-thumb"></span></span>'
        "</span></label>\n"
        '<button type="button" class="ghost-btn" id="tool-patch-btn">Patch EPUB</button>\n'
        '<pre class="tool-result hidden" id="tool-patch-result" role="status"></pre>\n'
        "</div>\n"
        "</details>\n"
        "</section>\n"
        "</div>\n"
        '<div class="rail-footer">\n'
        '<div class="inline-alert hidden" id="form-error" role="alert"></div>\n'
        '<button type="button" class="cta-btn" id="run-btn" title="Run (Ctrl+Enter)" disabled>'
        '<span id="run-btn-label">Build Read-Along EPUB</span>'
        "</button>\n"
        '<div class="rail-caption">'
        "<span>Booyaka101 \u00b7 100% local, zero upload</span>"
        '<span class="rail-status-hint" id="run-hint"></span>'
        "</div>\n"
        "</div>\n"
        "</aside>\n"
        '<main class="studio-stage" aria-label="Studio stage">\n'
        '<section id="stage-idle" class="stage-view stage-dots">\n'
        '<div class="idle-wrap">\n'
        '<div class="idle-hero">\n'
        '<div class="idle-eyebrow">Local Audiobook Production Instrument</div>\n'
        '<h2 id="idle-headline">Turn any audiobook and ebook into a Read-Along EPUB&nbsp;3.</h2>\n'
        '<p id="idle-subcopy">'
        "Drop a DRM-free EPUB and matching narration on the left. Whisper alignment, SMIL "
        "packaging, and interactive proofing run directly on your machine.</p>\n"
        "</div>\n"
        '<div class="pipe-strip" aria-label="Pipeline stages">\n'
        '<div class="pipe-node"><span class="pipe-num">01</span>'
        '<span class="pipe-name">Probe</span>'
        '<span class="pipe-desc">EPUB &amp; audio</span></div>\n'
        '<div class="pipe-node"><span class="pipe-num">02</span>'
        '<span class="pipe-name">Transcribe</span>'
        '<span class="pipe-desc">Whisper ASR</span></div>\n'
        '<div class="pipe-node"><span class="pipe-num">03</span>'
        '<span class="pipe-name">Align</span>'
        '<span class="pipe-desc">Token DP</span></div>\n'
        '<div class="pipe-node"><span class="pipe-num">04</span>'
        '<span class="pipe-name" id="idle-step4-name">Package</span>'
        '<span class="pipe-desc" id="idle-step4-desc">SMIL + Proof</span></div>\n'
        "</div>\n"
        '<div class="spec-table" aria-label="Studio specifications">\n'
        '<div class="spec-cell"><span class="spec-k">EPUB 3.3 + SMIL</span>'
        '<span class="spec-v">epubcheck clean</span></div>\n'
        '<div class="spec-cell"><span class="spec-k">GPU Accelerated</span>'
        '<span class="spec-v">CUDA / Apple MLX / CPU</span></div>\n'
        '<div class="spec-cell"><span class="spec-k">Zero Upload</span>'
        '<span class="spec-v">Everything runs on your machine</span></div>\n'
        "</div>\n"
        "</div>\n"
        "</section>\n"
        '<section id="stage-running" class="stage-view stage-running hidden" '
        'aria-label="Job progress">\n'
        '<div class="run-wrap">\n'
        '<div class="run-header">\n'
        '<div class="run-title-row"><span class="pulse-dot"></span>'
        '<h2 class="run-title" id="run-title">Building Read-Along EPUB</h2></div>\n'
        '<span class="run-elapsed" id="run-elapsed">0.0s</span>\n'
        "</div>\n"
        '<div class="live-pipeline">\n'
        '<div class="live-step" id="live-step-1" data-state="active">'
        '<span class="step-ind" id="live-ind-1"></span>'
        '<span class="step-label"><span class="step-idx">01</span>'
        '<span class="step-name">Probe</span></span>'
        '<span class="step-snippet" id="live-snip-1">Starting...</span></div>\n'
        '<div class="live-step" id="live-step-2" data-state="pending">'
        '<span class="step-ind" id="live-ind-2"></span>'
        '<span class="step-label"><span class="step-idx">02</span>'
        '<span class="step-name">Transcribe</span></span>'
        '<span class="step-snippet" id="live-snip-2">Queued</span></div>\n'
        '<div class="live-step" id="live-step-3" data-state="pending">'
        '<span class="step-ind" id="live-ind-3"></span>'
        '<span class="step-label"><span class="step-idx">03</span>'
        '<span class="step-name">Align</span></span>'
        '<span class="step-snippet" id="live-snip-3">Queued</span></div>\n'
        '<div class="live-step" id="live-step-4" data-state="pending">'
        '<span class="step-ind" id="live-ind-4"></span>'
        '<span class="step-label"><span class="step-idx">04</span>'
        '<span class="step-name" id="live-step4-name">Package</span></span>'
        '<span class="step-snippet" id="live-snip-4">Queued</span></div>\n'
        "</div>\n"
        '<details class="console-drawer">\n'
        "<summary><span>Live Console Output</span><span>Toggle</span></summary>\n"
        '<pre class="log-box" id="run-log"></pre>\n'
        "</details>\n"
        "</div>\n"
        "</section>\n"
        '<section id="stage-completed" class="stage-view hidden" aria-label="Completed output">\n'
        '<div class="result-bar">\n'
        '<div class="result-left">\n'
        '<span class="status-pill status-ok" id="result-status">'
        '<span class="pill-dot"></span>Complete</span>\n'
        '<div class="metric-ledger" id="result-metrics" aria-label="Execution metrics"></div>\n'
        "</div>\n"
        '<div class="result-actions" id="result-actions"></div>\n'
        "</div>\n"
        '<div class="completed-warning hidden" id="completed-warning" role="alert"></div>\n'
        '<div class="sidecars-drawer hidden" id="completed-sidecars-drawer"></div>\n'
        '<div class="completed-log-drawer hidden" id="completed-log-drawer">'
        '<pre class="log-box" id="completed-log"></pre></div>\n'
        '<iframe id="workbench-frame" class="workbench-frame hidden" '
        'title="Proofing and Read-Along Workbench"></iframe>\n'
        '<div id="no-proof-wrap" class="stage-view stage-dots hidden">\n'
        '<div class="artifact-card">\n'
        '<div class="artifact-card-head"><h3>Output Artifacts</h3>'
        '<span class="field-hint">Built locally</span></div>\n'
        '<div class="artifact-list" id="artifact-list"></div>\n'
        '<div class="artifact-tip" id="artifact-tip"></div>\n'
        "</div>\n"
        "</div>\n"
        "</section>\n"
        '<section id="stage-failed" class="stage-view stage-failed hidden" '
        'aria-label="Execution error">\n'
        '<div class="failed-wrap">\n'
        '<div class="failed-banner" role="alert">\n'
        '<span class="failed-title">Execution Failed</span>\n'
        '<span class="failed-msg" id="failed-msg"></span>\n'
        "</div>\n"
        '<details class="console-drawer" open>\n'
        "<summary><span>Console Output</span><span>Toggle</span></summary>\n"
        '<pre class="log-box" id="failed-log"></pre>\n'
        "</details>\n"
        "</div>\n"
        "</section>\n"
        "</main>\n"
        "</div>\n"
        "</div>\n"
        '<div class="shortcuts-popover hidden" id="shortcuts-popover" role="dialog" '
        'aria-label="Keyboard shortcuts">\n'
        '<h2><span>Keyboard Shortcuts</span>'
        '<button type="button" class="bar-btn" id="shortcuts-close">Close</button></h2>\n'
        '<div class="shortcut-row"><span>Run Build / Proof</span>'
        '<span><kbd>Ctrl</kbd>+<kbd>Enter</kbd></span></div>\n'
        '<div class="shortcut-row"><span>Toggle shortcuts</span><kbd>?</kbd></div>\n'
        '<div class="shortcut-row"><span>Close drawer / popover</span><kbd>Esc</kbd></div>\n'
        "</div>\n"
        '<div class="drawer-scrim hidden" id="env-scrim"></div>\n'
        '<aside id="doctor-panel" class="env-drawer" aria-label="Environment diagnostics" '
        'aria-hidden="true">\n'
        '<div class="drawer-head">'
        "<h2>Environment Diagnostics</h2>"
        '<div class="drawer-actions">'
        '<button type="button" class="bar-btn" id="doctor-refresh">Re-check</button>'
        '<button type="button" class="icon-btn" id="doctor-close" '
        'aria-label="Close environment drawer">\u00d7</button>'
        "</div></div>\n"
        '<div class="drawer-summary">'
        '<div class="drawer-stat"><span class="drawer-stat-k">Accelerator</span>'
        f'<span class="drawer-stat-v">{html.escape(accel_full_label)}</span></div>'
        '<div class="drawer-stat"><span class="drawer-stat-k">FFmpeg</span>'
        f'<span class="drawer-stat-v">{html.escape(ffmpeg_label)}</span></div>'
        "</div>\n"
        '<div class="drawer-body">'
        f'<pre class="doctor-pre" id="doctor-pre">{html.escape(doctor_text)}</pre>'
        "</div>\n"
        "</aside>\n"
        '<script id="studio-config" type="application/json">'
        f"{_json_for_script(config_payload)}</script>\n"
        f"<script>{_STUDIO_JS}</script>\n"
        "</body>\n"
        "</html>\n"
    )
