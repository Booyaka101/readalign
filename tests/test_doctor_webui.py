"""Tests for environment diagnostics (doctor.py) and local Studio / Range viewer (webui.py)."""

from __future__ import annotations

import http.client
import json
import os
import re
import shutil
import subprocess
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from readalign import doctor, webui
from readalign.api import BuildResult
from readalign.errors import InputError


def _http_request(
    host: str,
    port: int,
    method: str,
    path: str,
    *,
    body: bytes | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, str], bytes]:
    conn = http.client.HTTPConnection(host, port, timeout=10)
    try:
        conn.request(method, path, body=body, headers=headers or {})
        resp = conn.getresponse()
        data = resp.read()
        resp_headers = {k.lower(): v for k, v in resp.getheaders()}
        return resp.status, resp_headers, data
    finally:
        conn.close()


def _wait_for_job(host: str, port: int, job_id: str, timeout: float = 5.0) -> dict:
    deadline = time.monotonic() + timeout
    last: dict = {}
    while time.monotonic() < deadline:
        status, _, body = _http_request(host, port, "GET", f"/api/jobs/{job_id}")
        assert status == 200
        last = json.loads(body.decode("utf-8"))
        if last["status"] not in {"queued", "running"}:
            return last
        time.sleep(0.05)
    raise AssertionError(f"Job {job_id} did not finish within {timeout}s (last={last})")


def _fake_doctor(*, ok: bool = True, device: str = "cuda") -> dict:
    return {
        "readalign_version": "1.7.0",
        "ok": ok,
        "python": {"version": "3.11.9", "required": ">=3.11", "ok": True},
        "ffmpeg": {"name": "ffmpeg", "ok": ok, "path": "/usr/bin/ffmpeg", "version": "7.1"},
        "ffprobe": {"name": "ffprobe", "ok": ok, "path": "/usr/bin/ffprobe", "version": "7.1"},
        "ffmpeg_install_hint": None if ok else "brew install ffmpeg",
        "faster_whisper": {"installed": True, "version": "1.2.0", "ok": True},
        "accelerator": {
            "device": device,
            "backend": "faster-whisper",
            "label": "CUDA GPU ready (1 device)" if device == "cuda" else "CPU mode",
            "detail": "Ready.",
            "warning": None,
            "install_hint": None,
        },
        "extras": {},
        "epubcheck": {"available": False, "path": None, "needs_java": False},
        "cache": {"path": "/tmp/cache", "exists": False, "writable": True, "cached_files": 0},
        "warnings": [],
        "hints": [],
    }


# ---------------------------------------------------------------------------
# doctor.py tests
# ---------------------------------------------------------------------------


class TestDoctor:
    def test_diagnose_environment_schema_and_report(self, tmp_path: Path) -> None:
        cache_dir = tmp_path / "cache"
        cache_dir.mkdir()
        (cache_dir / "track1.json").write_text("[]", encoding="utf-8")

        info = doctor.diagnose_environment(cache_dir=str(cache_dir))
        json.dumps(info)  # Must be strictly JSON-serializable.

        for key in (
            "readalign_version",
            "ok",
            "python",
            "ffmpeg",
            "ffprobe",
            "faster_whisper",
            "accelerator",
            "extras",
            "epubcheck",
            "cache",
            "warnings",
            "hints",
        ):
            assert key in info

        assert info["cache"]["exists"] is True
        assert info["cache"]["cached_files"] == 1
        assert set(info["extras"]) == {"qwen3", "refine", "mlx", "multilingual"}

        report = doctor.format_doctor_report(info)
        assert "readalign" in report
        assert "Python" in report
        assert "ffmpeg" in report
        assert "Accelerator" in report
        assert "Cache dir" in report
        assert "\u2014" not in report  # No em dashes
        assert "\u2013" not in report  # No en dashes

    def test_missing_ffmpeg_and_faster_whisper_never_crashes(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        monkeypatch.setattr(doctor.shutil, "which", lambda name: None)
        monkeypatch.setattr(doctor, "_package_version", lambda pkg, mod=None: (False, None))
        monkeypatch.setattr(
            doctor,
            "_check_accelerator",
            lambda: {
                "device": "cpu",
                "backend": "faster-whisper",
                "label": "CPU mode",
                "detail": "No GPU.",
                "cuda_devices": 0,
                "cuda_libraries": {"ok": False},
                "ctranslate2": {"installed": False, "version": None, "error": "missing"},
                "apple_silicon": False,
                "mlx_whisper": {"installed": False, "version": None},
                "warning": None,
                "install_hint": "pip install nvidia-cublas-cu12 nvidia-cudnn-cu12",
            },
        )
        info = doctor.diagnose_environment(cache_dir=str(tmp_path / "missing-cache"))
        assert info["ok"] is False
        assert info["ffmpeg"]["ok"] is False
        assert info["ffprobe"]["ok"] is False
        assert info["faster_whisper"]["installed"] is False
        assert info["ffmpeg_install_hint"]
        assert any("ffmpeg" in w for w in info["warnings"])
        assert any("faster-whisper" in w for w in info["warnings"])

        report = doctor.format_doctor_report(info)
        assert "[missing]" in report
        assert "Next steps:" in report

    def test_cuda_missing_dlls_reports_cpu_fallback_with_hint(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        fake_ct2 = SimpleNamespace(__version__="4.6.0", get_cuda_device_count=lambda: 1)
        monkeypatch.setitem(doctor.sys.modules, "ctranslate2", fake_ct2)
        monkeypatch.setattr(
            doctor,
            "_check_cuda_libraries",
            lambda mod=None: {
                "cublas_ok": False,
                "cublas_library": None,
                "cudnn_ok": False,
                "cudnn_library": None,
                "ok": False,
            },
        )
        monkeypatch.setattr(doctor, "_package_version", lambda pkg, mod=None: (False, None))

        accel = doctor._check_accelerator()
        assert accel["device"] == "cpu"
        assert accel["cuda_devices"] == 1
        assert accel["warning"]
        assert "pip install nvidia-cublas-cu12 nvidia-cudnn-cu12" in (accel["install_hint"] or "")

    def test_cuda_ready_when_dlls_load(self, monkeypatch: pytest.MonkeyPatch) -> None:
        fake_ct2 = SimpleNamespace(__version__="4.6.0", get_cuda_device_count=lambda: 2)
        monkeypatch.setitem(doctor.sys.modules, "ctranslate2", fake_ct2)
        monkeypatch.setattr(
            doctor,
            "_check_cuda_libraries",
            lambda mod=None: {
                "cublas_ok": True,
                "cublas_library": "cublas64_12.dll",
                "cudnn_ok": True,
                "cudnn_library": "cudnn64_9.dll",
                "ok": True,
            },
        )
        accel = doctor._check_accelerator()
        assert accel["device"] == "cuda"
        assert "2 devices" in accel["label"]
        assert accel["warning"] is None

    def test_apple_silicon_mlx_ready_and_missing(self, monkeypatch: pytest.MonkeyPatch) -> None:
        fake_ct2 = SimpleNamespace(__version__="4.6.0", get_cuda_device_count=lambda: 0)
        monkeypatch.setitem(doctor.sys.modules, "ctranslate2", fake_ct2)
        monkeypatch.setattr(doctor.sys, "platform", "darwin")
        monkeypatch.setattr(doctor.platform, "machine", lambda: "arm64")

        monkeypatch.setattr(doctor, "_package_version", lambda pkg, mod=None: (True, "0.4.3"))
        accel_mlx = doctor._check_accelerator()
        assert accel_mlx["device"] == "mlx"
        assert accel_mlx["backend"] == "mlx"

        monkeypatch.setattr(doctor, "_package_version", lambda pkg, mod=None: (False, None))
        accel_cpu = doctor._check_accelerator()
        assert accel_cpu["device"] == "cpu"
        assert 'pip install "readalign[mlx]"' in (accel_cpu["install_hint"] or "")

    def test_diagnose_environment_ready_with_mlx_only_on_apple_silicon(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        monkeypatch.setattr(
            doctor,
            "_probe_tool",
            lambda name, timeout=5.0: {
                "name": name,
                "ok": True,
                "path": f"/opt/homebrew/bin/{name}",
                "version": "7.1",
                "banner": f"{name} version 7.1",
                "error": None,
            },
        )
        monkeypatch.setattr(
            doctor,
            "_package_version",
            lambda pkg, mod=None: (True, "0.4.3") if pkg == "mlx-whisper" else (False, None),
        )
        monkeypatch.setattr(doctor.sys, "platform", "darwin")
        monkeypatch.setattr(doctor.platform, "machine", lambda: "arm64")
        monkeypatch.setitem(
            doctor.sys.modules,
            "ctranslate2",
            SimpleNamespace(__version__="4.6.0", get_cuda_device_count=lambda: 0),
        )

        info = doctor.diagnose_environment(cache_dir=str(tmp_path / "cache"))
        assert info["ok"] is True
        assert info["faster_whisper"]["installed"] is False
        assert info["extras"]["mlx"]["installed"] is True
        assert info["accelerator"]["device"] == "mlx"
        assert not any("faster-whisper is not installed" in w for w in info["warnings"])
        report = doctor.format_doctor_report(info)
        assert "Ready to build and proof audiobooks." in report
        assert "[optional]" in report
        assert "using mlx-whisper" in report

    def test_diagnose_environment_warns_mlx_only_on_non_apple_silicon(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        monkeypatch.setattr(
            doctor,
            "_probe_tool",
            lambda name, timeout=5.0: {
                "name": name,
                "ok": True,
                "path": f"/usr/bin/{name}",
                "version": "7.1",
                "banner": f"{name} version 7.1",
                "error": None,
            },
        )
        monkeypatch.setattr(
            doctor,
            "_package_version",
            lambda pkg, mod=None: (True, "0.4.3") if pkg == "mlx-whisper" else (False, None),
        )
        monkeypatch.setattr(doctor.sys, "platform", "linux")
        monkeypatch.setattr(doctor.platform, "machine", lambda: "x86_64")
        monkeypatch.setitem(
            doctor.sys.modules,
            "ctranslate2",
            SimpleNamespace(__version__="4.6.0", get_cuda_device_count=lambda: 0),
        )

        info = doctor.diagnose_environment(cache_dir=str(tmp_path / "cache"))
        assert info["ok"] is True
        assert any("Apple Silicon" in w for w in info["warnings"])


# ---------------------------------------------------------------------------
# webui.py unit tests (range parsing, host binding, JS syntax)
# ---------------------------------------------------------------------------


class TestWebUiHelpers:
    def test_parse_byte_range_variants(self) -> None:
        assert webui.parse_byte_range("bytes=0-9", 100) == (0, 9)
        assert webui.parse_byte_range("bytes=10-", 100) == (10, 99)
        assert webui.parse_byte_range("bytes=-15", 100) == (85, 99)
        assert webui.parse_byte_range("bytes=50-5000", 100) == (50, 99)
        assert webui.parse_byte_range("bytes=-500", 100) == (0, 99)
        assert webui.parse_byte_range("", 100) is None
        assert webui.parse_byte_range("items=0-5", 100) is None

        for bad in ("bytes=100-", "bytes=20-10", "bytes=-0", "bytes=abc-def", "bytes=0-1,2-3"):
            with pytest.raises(webui._InvalidRangeError):
                webui.parse_byte_range(bad, 100)

        with pytest.raises(webui._InvalidRangeError):
            webui.parse_byte_range("bytes=0-0", 0)

    def test_non_loopback_host_rejected(self, tmp_path: Path) -> None:
        html_file = tmp_path / "proof.html"
        html_file.write_text("<html></html>", encoding="utf-8")

        with pytest.raises(ValueError, match="loopback"):
            webui.create_studio_server(host="0.0.0.0", port=0)

        with pytest.raises(ValueError, match="loopback"):
            webui.create_proof_server(str(html_file), host="0.0.0.0", port=0)

    def test_studio_and_proof_js_pass_node_check(self, tmp_path: Path) -> None:
        node = shutil.which("node")
        if not node:
            pytest.skip("node not installed")

        page = webui.render_studio_html(
            session_token="test-token-123",
            doctor_info=_fake_doctor(),
        )
        scripts = re.findall(r"<script>(.*?)</script>", page, re.DOTALL)
        assert scripts, "Expected inline <script> in Studio HTML"

        js_file = tmp_path / "studio.js"
        js_file.write_text(scripts[0], encoding="utf-8")
        proc = subprocess.run([node, "--check", str(js_file)], capture_output=True, text=True)
        assert proc.returncode == 0, f"Studio node --check failed:\n{proc.stderr}"

        from readalign.proofing import build_proof_html

        proof_page = build_proof_html(
            {
                "input": {"title": "Syntax Check"},
                "granularity": "word",
                "coverage": {"sentences": 1, "aligned": 1},
                "drift": {"max": 0.1, "p95": 0.1, "threshold": 2.5, "within_threshold": True},
            },
            [],
            audio_sources={1: "audio/ch1.mp3"},
            sentences=[
                {
                    "id": "s1",
                    "document": "ch1.xhtml",
                    "doc_index": 0,
                    "text": "Hello world.",
                    "track_index": 1,
                    "audio_file": "ch1.mp3",
                    "book_time": 0.0,
                    "track_time": 0.0,
                    "duration": 1.0,
                    "w": [["Hello", 0.0, 0.4], ["world.", 0.45, 0.95]],
                }
            ],
        )
        proof_scripts = re.findall(r"<script>(.*?)</script>", proof_page, re.DOTALL)
        assert proof_scripts, "Expected inline <script> in Proof HTML"
        proof_js = tmp_path / "proof.js"
        proof_js.write_text(proof_scripts[0], encoding="utf-8")
        proc2 = subprocess.run([node, "--check", str(proof_js)], capture_output=True, text=True)
        assert proc2.returncode == 0, f"Proof node --check failed:\n{proc2.stderr}"

    def test_studio_disabled_cta_neutral_and_no_kbd_box(self) -> None:
        page = webui.render_studio_html(
            session_token="test-token-123",
            doctor_info=_fake_doctor(),
        )
        # Neutral disabled styling without washed-out opacity
        disabled_match = re.search(r"\.cta-btn:disabled\s*\{([^}]*)\}", page, re.DOTALL)
        assert disabled_match is not None
        disabled_css = disabled_match.group(1)
        assert "background: var(--surface-subtle)" in disabled_css
        assert "color: var(--ink-3)" in disabled_css
        assert "border: 1px solid var(--border)" in disabled_css
        assert "opacity: 1" in disabled_css
        assert "cursor: not-allowed" in disabled_css
        assert "opacity: 0.4" not in disabled_css

        # No boxed Ctrl+↵ <kbd> inside the button; clean title tooltip instead
        assert "cta-kbd" not in page
        assert "Ctrl+\u21b5" not in page
        btn_match = re.search(
            r'<button[^>]*id="run-btn"[^>]*>(.*?)</button>', page, re.DOTALL
        )
        assert btn_match is not None
        assert 'title="Run (Ctrl+Enter)"' in btn_match.group(0)
        assert "<kbd" not in btn_match.group(1)
        assert 'ev.key === "Enter"' in page

    def test_studio_word_sync_precision_options_and_aligner_sync(self) -> None:
        # No forced aligners installed: only built-in acoustic onset snap is offered.
        base_doc = _fake_doctor()
        page_none = webui.render_studio_html(session_token="tok", doctor_info=base_doc)
        assert 'id="word-sync-precision-field"' in page_none
        assert 'id="opt-sync-precision"' in page_none
        assert "Acoustic onset snap (built-in)" in page_none
        assert "MMS_FA phoneme sync (non-commercial)" not in page_none
        assert "Qwen3 phoneme sync (Apache-2.0)" not in page_none
        assert "syncPrecisionVisibility" in page_none
        assert "setAligner" in page_none
        assert "\u2014" not in page_none

        # Both MMS_FA and Qwen3 installed: both appear cleanly alongside built-in snap.
        both_doc = _fake_doctor()
        both_doc["extras"] = {
            "qwen3": {"installed": True},
            "refine": {"installed": True},
        }
        page_both = webui.render_studio_html(session_token="tok", doctor_info=both_doc)
        assert "Acoustic onset snap (built-in)" in page_both
        assert "Qwen3 phoneme sync (Apache-2.0)" in page_both
        assert "MMS_FA phoneme sync (non-commercial)" in page_both
        assert "\u2014" not in page_both

    def test_free_port_fallback_when_port_occupied(self) -> None:
        first = webui.create_studio_server(port=0, doctor_fn=_fake_doctor)
        try:
            second = webui.create_studio_server(port=first.bound_port, doctor_fn=_fake_doctor)
            try:
                assert second.bound_port != first.bound_port
                assert second.bound_port > 0
            finally:
                second.server_close()
        finally:
            first.server_close()

    def test_extract_metrics_computes_coverage_rate_when_absent(self) -> None:
        build_metrics = webui._extract_build_metrics(
            {
                "input": {"title": "Aesop"},
                "coverage": {"aligned": 18, "sentences": 18, "token_match_rate": 0.99},
                "drift": {"max": 0.2},
            }
        )
        assert build_metrics["coverage_rate"] == pytest.approx(1.0)

        proof_metrics = webui._extract_proof_metrics(
            {
                "analysis": {"summary": {"total_issues": 3}},
                "report": {
                    "input": {"title": "Aesop"},
                    "coverage": {"aligned": 9, "sentences": 10},
                },
            }
        )
        assert proof_metrics["coverage_rate"] == pytest.approx(0.9)

        # Explicit coverage_rate is preserved; zero sentences yields None cleanly.
        explicit = webui._extract_build_metrics(
            {"coverage": {"coverage_rate": 0.75, "aligned": 10, "sentences": 10}}
        )
        assert explicit["coverage_rate"] == pytest.approx(0.75)
        empty = webui._extract_proof_metrics(
            {"report": {"coverage": {"aligned": 0, "sentences": 0}}}
        )
        assert empty["coverage_rate"] is None


# ---------------------------------------------------------------------------
# Live Studio Server Tests (ThreadingHTTPServer on port=0)
# ---------------------------------------------------------------------------


@pytest.fixture
def studio_server(tmp_path: Path):
    def _fake_build(options, *, log=print):
        log(f"building {os.path.basename(options.epub)} with model {options.model}")
        Path(options.out).write_bytes(b"PK\x03\x04fake-epub-content")
        report = {
            "input": {"title": "Test Book"},
            "coverage": {
                "sentences": 10,
                "aligned": 10,
                "coverage_rate": 1.0,
                "token_match_rate": 0.985,
            },
            "drift": {"max": 0.42, "p95": 0.21, "within_threshold": True},
            "asr": {"device": "cuda", "model": options.model},
            "elapsed_seconds": 1.2,
        }
        Path(options.report).write_text(json.dumps(report), encoding="utf-8")
        if options.proof_report:
            audio_p = Path(options.audio)
            audio_files = sorted(audio_p.glob("*")) if audio_p.is_dir() else [audio_p]
            audio_uri = audio_files[0].resolve().as_uri()
            data_blob = json.dumps({"tracks": [{"index": 1, "label": "Track 1", "uri": audio_uri}]})
            proof_html = (
                "<!doctype html><html><body>"
                f'<audio id="audio-track-1" src="{audio_uri}"></audio>'
                f'<script id="readalign-data" type="application/json">{data_blob}</script>'
                "</body></html>"
            )
            Path(options.proof_report).write_text(proof_html, encoding="utf-8")
        return BuildResult(
            exit_code=0,
            output=options.out,
            report_path=options.report,
            report=report,
            ok=True,
        )

    def _fake_proof(options, *, log=print):
        log(
            f"proofing {os.path.basename(options.epub)} "
            f"daw={options.daw} min_conf={options.min_confidence}"
        )
        out_dir = Path(options.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "proof.html").write_text(
            "<html><body>Proof Workbench</body></html>", encoding="utf-8"
        )
        (out_dir / "pickups.md").write_text("# Pickups\n", encoding="utf-8")
        (out_dir / "pickups.csv").write_text("id,kind\nP-0001,omission\n", encoding="utf-8")
        ext = "txt" if options.daw == "protools" else "csv"
        (out_dir / f"markers-{options.daw}.{ext}").write_text("M1,0.0\n", encoding="utf-8")
        payload = {
            "analysis": {
                "summary": {
                    "total_issues": 2,
                    "omission": 1,
                    "substitution": 1,
                    "insertion": 0,
                    "long_pause": 0,
                    "low_asr_confidence": 0,
                }
            },
            "report": {
                "input": {"title": "Proofed Book"},
                "coverage": {"coverage_rate": 0.99, "token_match_rate": 0.97},
                "drift": {"max": 0.5},
            },
        }
        report_path = out_dir / "proof-report.json"
        report_path.write_text(json.dumps(payload), encoding="utf-8")
        return {
            "exit_code": 0,
            "out_dir": str(out_dir),
            "report_path": str(report_path),
            "report": payload,
            "ok": True,
        }

    server = webui.create_studio_server(
        host="127.0.0.1",
        port=0,
        workspace_dir=str(tmp_path / "studio"),
        max_upload_bytes=1024,
        doctor_fn=_fake_doctor,
        build_runner=_fake_build,
        proof_runner=_fake_proof,
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


class TestLiveStudioServer:
    def test_get_root_editorial_design_and_no_cdn(self, studio_server: webui.StudioServer) -> None:
        status, headers, body = _http_request(
            studio_server.bound_host, studio_server.bound_port, "GET", "/"
        )
        assert status == 200
        assert "text/html" in headers["content-type"]
        assert headers["x-content-type-options"] == "nosniff"
        html_text = body.decode("utf-8")

        # Booyaka Instrument v3 Pure Paper / Crisp Obsidian + Signal Terracotta tokens, zero CDN
        assert "#f8f8f9" in html_text
        assert "#0c0c0d" in html_text
        assert "#d94e2a" in html_text
        assert "#f06a43" in html_text
        assert "--surface-2" in html_text
        assert "--shadow-sm" in html_text
        assert "--shadow-md" in html_text
        assert "accent-color: var(--accent)" in html_text
        assert "#0f172a" not in html_text.lower()
        assert "#1e293b" not in html_text.lower()
        assert "booyaka:theme" in html_text
        assert "postMessage" in html_text
        assert '<svg class="brand-mark"' in html_text
        assert "01 / SOURCE" in html_text
        assert "02 / ENGINE" in html_text
        assert "03 / ADVANCED" in html_text
        assert "Booyaka101 \u00b7 100% local, zero upload" in html_text
        assert 'class="sw-track"' in html_text
        assert 'id="workbench-frame"' in html_text
        assert "embed=1" in html_text
        assert "https://" not in html_text
        assert "http://" not in html_text
        assert "\u2014" not in html_text
        assert studio_server.session_token in html_text
        assert "CUDA \u00b7 1 GPU" in html_text
        assert "CUDA GPU ready" in html_text
        assert "FFMPEG OK" in html_text

    def test_api_sample_endpoint_available_and_missing(
        self, studio_server: webui.StudioServer, tmp_path: Path
    ) -> None:
        # Bundled examples/aesop sample is detected in checkout
        status, _, body = _http_request(
            studio_server.bound_host, studio_server.bound_port, "GET", "/api/sample"
        )
        assert status == 200
        data = json.loads(body.decode("utf-8"))
        assert data["available"] is True
        assert Path(data["epub"]).is_file()
        assert Path(data["audio"]).is_file()

        # Missing sample dir reports available=False cleanly
        empty_srv = webui.create_studio_server(
            host="127.0.0.1",
            port=0,
            workspace_dir=str(tmp_path / "studio-nosample"),
            doctor_fn=_fake_doctor,
            sample_dir=str(tmp_path / "does-not-exist"),
        )
        t = threading.Thread(target=empty_srv.serve_forever, daemon=True)
        t.start()
        try:
            st2, _, b2 = _http_request(
                empty_srv.bound_host, empty_srv.bound_port, "GET", "/api/sample"
            )
            assert st2 == 200
            assert json.loads(b2.decode("utf-8")) == {"available": False}
        finally:
            empty_srv.shutdown()
            empty_srv.server_close()
            t.join(timeout=2)

    def test_api_doctor_endpoint(self, studio_server: webui.StudioServer) -> None:
        status, _, body = _http_request(
            studio_server.bound_host, studio_server.bound_port, "GET", "/api/doctor"
        )
        assert status == 200
        data = json.loads(body.decode("utf-8"))
        assert data["doctor"]["ok"] is True
        assert "Ready to build" in data["text"]

    def test_csrf_token_and_origin_protection(self, studio_server: webui.StudioServer) -> None:
        host, port = studio_server.bound_host, studio_server.bound_port

        # Missing token on upload
        status, _, _ = _http_request(
            host,
            port,
            "POST",
            "/api/upload?session=s1&kind=epub&name=book.epub",
            body=b"epub",
            headers={"Content-Length": "4"},
        )
        assert status == 403

        # Wrong token on /api/jobs
        status, _, _ = _http_request(
            host,
            port,
            "POST",
            "/api/jobs",
            body=b"{}",
            headers={"Content-Type": "application/json", "X-ReadAlign-Token": "wrong"},
        )
        assert status == 403

        # Cross-origin POST rejected even with valid token
        status, _, _ = _http_request(
            host,
            port,
            "POST",
            "/api/jobs",
            body=b"{}",
            headers={
                "Content-Type": "application/json",
                "X-ReadAlign-Token": studio_server.session_token,
                "Origin": "https://evil.example",
            },
        )
        assert status == 403

    def test_upload_validation_and_size_guard(self, studio_server: webui.StudioServer) -> None:
        host, port = studio_server.bound_host, studio_server.bound_port
        tok = {"X-ReadAlign-Token": studio_server.session_token}

        # Oversized upload rejected with 413 (max_upload_bytes=1024 in fixture)
        big = b"x" * 2048
        status, _, body = _http_request(
            host,
            port,
            "POST",
            "/api/upload?session=sess1&kind=audio&name=ch1.mp3",
            body=big,
            headers={**tok, "Content-Length": str(len(big))},
        )
        assert status == 413
        err_msg = json.loads(body.decode("utf-8"))["error"]
        assert "exceeds" in err_msg.lower()
        assert "1.0 KB" in err_msg
        assert "0.0 MB" not in err_msg

        # DRM file rejected
        status, _, body = _http_request(
            host,
            port,
            "POST",
            "/api/upload?session=sess1&kind=audio&name=locked.aax",
            body=b"1234",
            headers={**tok, "Content-Length": "4"},
        )
        assert status == 400
        assert "drm" in json.loads(body.decode("utf-8"))["error"].lower()

        # Non-EPUB rejected for epub kind
        status, _, _ = _http_request(
            host,
            port,
            "POST",
            "/api/upload?session=sess1&kind=epub&name=notes.txt",
            body=b"hello",
            headers={**tok, "Content-Length": "5"},
        )
        assert status == 400

    def test_full_build_job_upload_range_and_traversal_blocking(
        self, studio_server: webui.StudioServer, tmp_path: Path
    ) -> None:
        host, port = studio_server.bound_host, studio_server.bound_port
        tok = {"X-ReadAlign-Token": studio_server.session_token}
        secret = tmp_path / "secret.txt"
        secret.write_text("TOP SECRET", encoding="utf-8")

        # Upload EPUB + Audio
        epub_bytes = b"PK\x03\x04demo-epub"
        audio_bytes = bytes(range(64))
        st1, _, _ = _http_request(
            host,
            port,
            "POST",
            "/api/upload?session=run1&kind=epub&name=novel.epub",
            body=epub_bytes,
            headers={**tok, "Content-Length": str(len(epub_bytes))},
        )
        st2, _, up_body = _http_request(
            host,
            port,
            "POST",
            "/api/upload?session=run1&kind=audio&name=part01.mp3",
            body=audio_bytes,
            headers={**tok, "Content-Length": str(len(audio_bytes))},
        )
        assert st1 == 200 and st2 == 200
        up_json = json.loads(up_body.decode("utf-8"))
        assert up_json["epub"]["name"] == "novel.epub"
        assert up_json["audio"][0]["name"] == "part01.mp3"

        # Start Build job
        job_req = json.dumps(
            {
                "mode": "build",
                "input_mode": "upload",
                "session": "run1",
                "model": "tiny.en",
                "granularity": "word",
                "preset": "apple-books",
                "aligner": "qwen3",
                "proof_report": True,
            }
        ).encode("utf-8")
        st_job, _, job_body = _http_request(
            host,
            port,
            "POST",
            "/api/jobs",
            body=job_req,
            headers={**tok, "Content-Type": "application/json"},
        )
        assert st_job == 202
        job_id = json.loads(job_body.decode("utf-8"))["id"]

        done = _wait_for_job(host, port, job_id)
        assert done["status"] == "succeeded"
        assert done["metrics"]["coverage_rate"] == 1.0
        assert done["proof_url"]
        assert any("building novel.epub" in line for line in done["logs"])

        # Open proof HTML and verify file:// audio URI is rewritten to /jobs/.../media/
        st_html, _, html_bytes = _http_request(host, port, "GET", done["proof_url"])
        assert st_html == 200
        proof_text = html_bytes.decode("utf-8")
        expected_media_url = f"/jobs/{job_id}/media/0/part01.mp3"
        assert expected_media_url in proof_text
        assert "file://" not in proof_text

        # Range request (206 Partial Content) on served audio
        st_r1, h_r1, b_r1 = _http_request(
            host, port, "GET", expected_media_url, headers={"Range": "bytes=10-19"}
        )
        assert st_r1 == 206
        assert h_r1["accept-ranges"] == "bytes"
        assert h_r1["content-range"] == "bytes 10-19/64"
        assert h_r1["content-length"] == "10"
        assert b_r1 == audio_bytes[10:20]

        # Suffix range request
        st_r2, h_r2, b_r2 = _http_request(
            host, port, "GET", expected_media_url, headers={"Range": "bytes=-8"}
        )
        assert st_r2 == 206
        assert h_r2["content-range"] == "bytes 56-63/64"
        assert b_r2 == audio_bytes[-8:]

        # Out-of-bounds range -> 416
        st_r3, h_r3, _ = _http_request(
            host, port, "GET", expected_media_url, headers={"Range": "bytes=500-600"}
        )
        assert st_r3 == 416
        assert h_r3["content-range"] == "bytes */64"

        # Download link sets Content-Disposition: attachment
        epub_art = next(a for a in done["artifacts"] if a["kind"] == "epub")
        st_dl, h_dl, dl_bytes = _http_request(host, port, "GET", epub_art["download_url"])
        assert st_dl == 200
        assert "attachment" in h_dl.get("content-disposition", "")
        assert dl_bytes.startswith(b"PK\x03\x04")

        # Path traversal attacks MUST be blocked (403)
        for attack in (
            f"/jobs/{job_id}/files/../../secret.txt",
            f"/jobs/{job_id}/files/%2e%2e/%2e%2e/secret.txt",
            f"/jobs/{job_id}/media/0/../../secret.txt",
            f"/jobs/{job_id}/files/C:/Windows/win.ini",
        ):
            st_atk, _, _ = _http_request(host, port, "GET", attack)
            assert st_atk == 403, f"Expected 403 for traversal {attack}, got {st_atk}"

    def test_proof_mode_local_paths_and_low_confidence_toggle(
        self, studio_server: webui.StudioServer, tmp_path: Path
    ) -> None:
        host, port = studio_server.bound_host, studio_server.bound_port
        tok = {"X-ReadAlign-Token": studio_server.session_token}

        local_epub = tmp_path / "story.epub"
        local_audio = tmp_path / "story.mp3"
        local_epub.write_bytes(b"epub")
        local_audio.write_bytes(b"mp3data")

        job_req = json.dumps(
            {
                "mode": "proof",
                "input_mode": "local",
                "epub_path": str(local_epub),
                "audio_path": str(local_audio),
                "daw": "protools",
                "include_low_confidence": True,
            }
        ).encode("utf-8")
        st, _, body = _http_request(
            host,
            port,
            "POST",
            "/api/jobs",
            body=job_req,
            headers={**tok, "Content-Type": "application/json"},
        )
        assert st == 202
        job_id = json.loads(body.decode("utf-8"))["id"]

        done = _wait_for_job(host, port, job_id)
        assert done["status"] == "succeeded"
        assert done["metrics"]["total_issues"] == 2
        assert any("min_conf=0.75" in line for line in done["logs"])
        kinds = {a["kind"] for a in done["artifacts"]}
        assert {"proof_html", "pickups_md", "pickups_csv", "markers", "report_json"} <= kinds

    def test_studio_all_settings_forwarded_to_build_and_proof_options(
        self, tmp_path: Path
    ) -> None:
        captured: dict[str, object] = {}

        def _capture_build(options, *, log=print):
            captured["build"] = options
            Path(options.out).write_bytes(b"PK\x03\x04epub")
            Path(options.report).write_text(json.dumps({"coverage": {}}), encoding="utf-8")
            return BuildResult(
                exit_code=0,
                output=options.out,
                report_path=options.report,
                report={"coverage": {}},
                ok=True,
            )

        def _capture_proof(options, *, log=print):
            captured["proof"] = options
            out_dir = Path(options.out_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / "proof.html").write_text("<html></html>", encoding="utf-8")
            return {
                "exit_code": 0,
                "out_dir": str(out_dir),
                "report_path": str(out_dir / "proof-report.json"),
                "report": {"analysis": {"summary": {}}},
                "ok": True,
            }

        srv = webui.create_studio_server(
            host="127.0.0.1",
            port=0,
            workspace_dir=str(tmp_path / "studio-opts"),
            doctor_fn=_fake_doctor,
            build_runner=_capture_build,
            proof_runner=_capture_proof,
        )
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            host, port = srv.bound_host, srv.bound_port
            tok = {"X-ReadAlign-Token": srv.session_token, "Content-Type": "application/json"}

            epub_file = tmp_path / "book.epub"
            audio_file = tmp_path / "audio.mp3"
            custom_out = tmp_path / "custom-out"
            epub_file.write_bytes(b"epub")
            audio_file.write_bytes(b"mp3")

            # Build job with every option populated (including quoted Windows-style paths)
            build_payload = {
                "mode": "build",
                "input_mode": "local",
                "epub_path": f'"{epub_file}"',
                "audio_path": f'"{audio_file}"',
                "out_dir": f'"{custom_out}"',
                "model": "small",
                "granularity": "word",
                "preset": "apple-books",
                "proof_report": False,
                "language": "es",
                "skip_doc": "cover.xhtml, toc.xhtml",
                "batch_size": 4,
                "aligner": "qwen3",
            }
            st, _, body = _http_request(
                host,
                port,
                "POST",
                "/api/jobs",
                body=json.dumps(build_payload).encode(),
                headers=tok,
            )
            assert st == 202
            job_id = json.loads(body.decode())["id"]
            done = _wait_for_job(host, port, job_id)
            assert done["status"] == "succeeded"

            b_opts = captured["build"]
            assert b_opts.epub == str(epub_file.resolve())
            assert b_opts.audio == str(audio_file.resolve())
            assert Path(b_opts.out).parent.resolve() == custom_out.resolve()
            assert b_opts.model == "small"
            assert b_opts.granularity == "word"
            assert b_opts.preset == "apple-books"
            assert b_opts.accessibility_metadata is True
            assert b_opts.proof_report is None
            assert b_opts.language == "es"
            assert tuple(b_opts.skip_doc) == ("cover.xhtml", "toc.xhtml")
            assert b_opts.batch_size == 4
            assert b_opts.aligner == "qwen3"

            # Proof job with every option populated (including skip_docs / output_dir aliases)
            proof_out = tmp_path / "proof-custom"
            proof_payload = {
                "mode": "proof",
                "input_mode": "local",
                "epub_path": str(epub_file),
                "audio_path": str(audio_file),
                "output_dir": str(proof_out),
                "model": "tiny.en",
                "daw": "audition",
                "long_pause_seconds": 4.0,
                "include_low_confidence": True,
                "language": "fr",
                "skip_docs": "front.xhtml, back.xhtml",
                "batch_size": 2,
            }
            st2, _, body2 = _http_request(
                host,
                port,
                "POST",
                "/api/jobs",
                body=json.dumps(proof_payload).encode(),
                headers=tok,
            )
            assert st2 == 202
            job_id2 = json.loads(body2.decode())["id"]
            done2 = _wait_for_job(host, port, job_id2)
            assert done2["status"] == "succeeded"

            p_opts = captured["proof"]
            assert p_opts.out_dir == str(proof_out.resolve())
            assert p_opts.model == "tiny.en"
            assert p_opts.daw == "audition"
            assert p_opts.long_pause_seconds == pytest.approx(4.0)
            assert p_opts.include_low_confidence is True
            assert p_opts.min_confidence == pytest.approx(0.75)
            assert p_opts.language == "fr"
            assert tuple(p_opts.skip_doc) == ("front.xhtml", "back.xhtml")
            assert p_opts.batch_size == 2
        finally:
            srv.shutdown()
            srv.server_close()
            t.join(timeout=2)

    def test_studio_advanced_options_sidecars_and_check_patch_endpoints(
        self, tmp_path: Path
    ) -> None:
        captured: dict[str, object] = {}

        def _capture_build(options, *, log=print):
            captured["build"] = options
            out_path = Path(options.out)
            out_path.write_bytes(b"PK\x03\x04epub")
            Path(options.report).write_text(json.dumps({"coverage": {}}), encoding="utf-8")
            sidecars_dir = out_path.parent / f"{out_path.stem}-sidecars"
            sidecars_dir.mkdir(parents=True, exist_ok=True)
            (sidecars_dir / "align.json").write_text(
                json.dumps({"version": 1, "alignment": []}), encoding="utf-8"
            )
            (sidecars_dir / "chapter1.vtt").write_text("WEBVTT\n\n", encoding="utf-8")
            return BuildResult(
                exit_code=0,
                output=options.out,
                report_path=options.report,
                report={"coverage": {}},
                ok=True,
            )

        def _capture_proof(options, *, log=print):
            captured["proof"] = options
            out_dir = Path(options.out_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / "proof.html").write_text("<html></html>", encoding="utf-8")
            return {
                "exit_code": 0,
                "out_dir": str(out_dir),
                "report_path": str(out_dir / "proof-report.json"),
                "report": {"analysis": {"summary": {}}},
                "ok": True,
            }

        def _capture_check(epub_path, *, probe_audio=True, accessibility=False, preset=None):
            captured["check"] = {
                "epub_path": epub_path,
                "probe_audio": probe_audio,
                "accessibility": accessibility,
                "preset": preset,
            }
            return {"ok": True, "overlays": 2, "sentences": 18, "errors": [], "warnings": []}

        def _capture_patch(options, *, log=print):
            captured["patch"] = options
            log("patching overlays")
            return {"out": options.out, "matched_sentences": 18}

        srv = webui.create_studio_server(
            host="127.0.0.1",
            port=0,
            workspace_dir=str(tmp_path / "studio-parity"),
            doctor_fn=_fake_doctor,
            build_runner=_capture_build,
            proof_runner=_capture_proof,
            check_runner=_capture_check,
            patch_runner=_capture_patch,
        )
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            host, port = srv.bound_host, srv.bound_port
            tok = {"X-ReadAlign-Token": srv.session_token, "Content-Type": "application/json"}

            # Rendered HTML exposes all advanced option IDs and Check/Patch tools.
            st_html, _, html_bytes = _http_request(host, port, "GET", "/")
            assert st_html == 200
            html_text = html_bytes.decode("utf-8")
            for element_id in (
                "opt-audio-format",
                "opt-split-chapters",
                "opt-max-track-minutes",
                "opt-asr-backend",
                "opt-device",
                "opt-highlight-color",
                "opt-narrator",
                "opt-chapters",
                "opt-min-confidence",
                "tool-check-btn",
                "tool-patch-btn",
                "completed-sidecars-drawer",
            ):
                assert f'id="{element_id}"' in html_text
            assert "04 / CHECK &amp; PATCH" in html_text

            epub_file = tmp_path / "novel.epub"
            audio_file = tmp_path / "novel.m4b"
            chapters_file = tmp_path / "chapters.json"
            align_file = tmp_path / "align.json"
            epub_file.write_bytes(b"epub")
            audio_file.write_bytes(b"audio")
            chapters_file.write_text("[]", encoding="utf-8")
            align_file.write_text("{}", encoding="utf-8")

            # Build with all new advanced options + verify sidecar artifacts returned.
            st_b, _, b_body = _http_request(
                host,
                port,
                "POST",
                "/api/jobs",
                body=json.dumps(
                    {
                        "mode": "build",
                        "input_mode": "local",
                        "epub_path": str(epub_file),
                        "audio_path": str(audio_file),
                        "audio_format": "aac",
                        "split_chapters": "always",
                        "max_track_minutes": 30,
                        "asr_backend": "mlx",
                        "device": "cpu",
                        "highlight_color": "#ffe082",
                        "narrator": "Jane Reader",
                        "chapters": str(chapters_file),
                        "proof_report": False,
                    }
                ).encode(),
                headers=tok,
            )
            assert st_b == 202
            job_done = _wait_for_job(host, port, json.loads(b_body.decode())["id"])
            assert job_done["status"] == "succeeded"
            b_opts = captured["build"]
            assert b_opts.audio_format == "aac"
            assert b_opts.split_chapters == "always"
            assert b_opts.max_track_minutes == pytest.approx(30.0)
            assert b_opts.asr_backend == "mlx"
            assert b_opts.device == "cpu"
            assert b_opts.highlight_color == "#ffe082"
            assert b_opts.narrator == "Jane Reader"
            assert b_opts.chapters == str(chapters_file.resolve())

            art_kinds = {a["kind"] for a in job_done["artifacts"]}
            assert {"epub", "report_json", "align_json", "sidecar_vtt"} <= art_kinds
            vtt_art = next(a for a in job_done["artifacts"] if a["kind"] == "sidecar_vtt")
            st_vtt, _, vtt_data = _http_request(host, port, "GET", vtt_art["download_url"])
            assert st_vtt == 200
            assert vtt_data.startswith(b"WEBVTT")

            # Proof preserves custom min_confidence even when include_low_confidence=True.
            st_p, _, p_body = _http_request(
                host,
                port,
                "POST",
                "/api/jobs",
                body=json.dumps(
                    {
                        "mode": "proof",
                        "input_mode": "local",
                        "epub_path": str(epub_file),
                        "audio_path": str(audio_file),
                        "asr_backend": "faster-whisper",
                        "device": "cpu",
                        "chapters": str(chapters_file),
                        "min_confidence": 0.6,
                        "include_low_confidence": True,
                    }
                ).encode(),
                headers=tok,
            )
            assert st_p == 202
            p_done = _wait_for_job(host, port, json.loads(p_body.decode())["id"])
            assert p_done["status"] == "succeeded"
            p_opts = captured["proof"]
            assert p_opts.min_confidence == pytest.approx(0.6)
            assert p_opts.include_low_confidence is True
            assert p_opts.asr_backend == "faster-whisper"
            assert p_opts.device == "cpu"
            assert p_opts.chapters == str(chapters_file.resolve())

            # Validation rejects unsafe highlight_color and missing chapters file.
            st_bad_color, _, _ = _http_request(
                host,
                port,
                "POST",
                "/api/jobs",
                body=json.dumps(
                    {
                        "mode": "build",
                        "input_mode": "local",
                        "epub_path": str(epub_file),
                        "audio_path": str(audio_file),
                        "highlight_color": "red;}",
                    }
                ).encode(),
                headers=tok,
            )
            assert st_bad_color == 400
            st_missing_ch, _, _ = _http_request(
                host,
                port,
                "POST",
                "/api/jobs",
                body=json.dumps(
                    {
                        "mode": "build",
                        "input_mode": "local",
                        "epub_path": str(epub_file),
                        "audio_path": str(audio_file),
                        "chapters": str(tmp_path / "nope.json"),
                    }
                ).encode(),
                headers=tok,
            )
            assert st_missing_ch == 400

            # POST /api/check enforces CSRF and forwards options cleanly.
            st_chk_csrf, _, _ = _http_request(
                host,
                port,
                "POST",
                "/api/check",
                body=json.dumps({"epub_path": str(epub_file)}).encode(),
                headers={"Content-Type": "application/json"},
            )
            assert st_chk_csrf == 403
            st_chk, _, chk_body = _http_request(
                host,
                port,
                "POST",
                "/api/check",
                body=json.dumps(
                    {
                        "epub_path": f'"{epub_file}"',
                        "accessibility": True,
                        "preset": "apple-books",
                    }
                ).encode(),
                headers=tok,
            )
            assert st_chk == 200
            assert json.loads(chk_body.decode())["ok"] is True
            assert captured["check"] == {
                "epub_path": str(epub_file.resolve()),
                "probe_audio": True,
                "accessibility": True,
                "preset": "apple-books",
            }

            # POST /api/patch enforces CSRF, rejects bad CSS, and forwards PatchOptions.
            st_pat_csrf, _, _ = _http_request(
                host,
                port,
                "POST",
                "/api/patch",
                body=b"{}",
                headers={"Content-Type": "application/json"},
            )
            assert st_pat_csrf == 403
            st_pat_bad, _, _ = _http_request(
                host,
                port,
                "POST",
                "/api/patch",
                body=json.dumps(
                    {
                        "epub_path": str(epub_file),
                        "audio_path": str(audio_file),
                        "align_path": str(align_file),
                        "highlight_color": "red;}",
                    }
                ).encode(),
                headers=tok,
            )
            assert st_pat_bad == 400
            st_pat, _, pat_body = _http_request(
                host,
                port,
                "POST",
                "/api/patch",
                body=json.dumps(
                    {
                        "epub_path": str(epub_file),
                        "audio_path": str(audio_file),
                        "align_path": str(align_file),
                        "audio_format": "mp3",
                        "split_chapters": "never",
                        "granularity": "word",
                        "highlight_color": "#cfe5ff",
                        "narrator": "Narrator Two",
                        "prefer_clip_times": True,
                    }
                ).encode(),
                headers=tok,
            )
            assert st_pat == 200
            pat_data = json.loads(pat_body.decode())
            assert pat_data["ok"] is True
            assert pat_data["output"] == str((tmp_path / "novel-patched.epub").resolve())
            assert pat_data["logs"] == ["patching overlays"]
            patch_opts = captured["patch"]
            assert patch_opts.audio_format == "mp3"
            assert patch_opts.split_chapters == "never"
            assert patch_opts.granularity == "word"
            assert patch_opts.highlight_color == "#cfe5ff"
            assert patch_opts.narrator == "Narrator Two"
            assert patch_opts.prefer_clip_times is True
        finally:
            srv.shutdown()
            srv.server_close()
            t.join(timeout=2)


# ---------------------------------------------------------------------------
# Standalone Range-capable Proof Report Viewer Tests
# ---------------------------------------------------------------------------


class TestStandaloneProofViewer:
    def test_serve_proof_report_range_and_extra_roots(self, tmp_path: Path) -> None:
        report_dir = tmp_path / "reports"
        audio_dir = tmp_path / "audio"
        secret_file = tmp_path / "secret.txt"
        report_dir.mkdir()
        audio_dir.mkdir()
        secret_file.write_text("do not serve", encoding="utf-8")

        audio_file = audio_dir / "chapter 1.mp3"
        payload = b"0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
        audio_file.write_bytes(payload)

        file_uri = audio_file.resolve().as_uri()
        proof_html = report_dir / "my-proof.html"
        data_json = json.dumps({"tracks": [{"index": 1, "label": "Ch 1", "uri": file_uri}]})
        proof_html.write_text(
            "<!doctype html><html><body>"
            f'<audio src="{file_uri}"></audio>'
            f'<script id="readalign-data" type="application/json">{data_json}</script>'
            "</body></html>",
            encoding="utf-8",
        )

        logged: list[str] = []
        server = webui.serve_proof_report(
            str(proof_html),
            extra_roots=[str(audio_dir)],
            port=0,
            open_browser=False,
            log=logged.append,
            block=False,
        )
        assert isinstance(server, webui.ProofReportServer)
        try:
            host, port = server.bound_host, server.bound_port
            assert logged and server.url in logged[0]

            # Root redirects to report HTML
            st_root, h_root, _ = _http_request(host, port, "GET", "/")
            assert st_root == 302
            assert h_root["location"] == "/my-proof.html"

            # Proof HTML rewrites file:// audio URI to /media/0/...
            st_html, _, html_body = _http_request(host, port, "GET", "/my-proof.html")
            assert st_html == 200
            html_text = html_body.decode("utf-8")
            assert "/media/0/chapter%201.mp3" in html_text
            assert "file://" not in html_text

            # HEAD reports Accept-Ranges and Content-Length with empty body
            st_head, h_head, b_head = _http_request(
                host, port, "HEAD", "/media/0/chapter%201.mp3"
            )
            assert st_head == 200
            assert h_head["accept-ranges"] == "bytes"
            assert h_head["content-length"] == str(len(payload))
            assert b_head == b""

            # 206 Partial Content Range read
            st_rng, h_rng, b_rng = _http_request(
                host,
                port,
                "GET",
                "/media/0/chapter%201.mp3",
                headers={"Range": "bytes=4-15"},
            )
            assert st_rng == 206
            assert h_rng["content-range"] == f"bytes 4-15/{len(payload)}"
            assert b_rng == payload[4:16]

            # Path traversal blocked on both report dir and media root
            st_t1, _, _ = _http_request(host, port, "GET", "/../secret.txt")
            st_t2, _, _ = _http_request(host, port, "GET", "/media/0/../secret.txt")
            assert st_t1 == 403
            assert st_t2 == 403
        finally:
            server.shutdown()
            server.server_close()

    def test_serve_proof_report_missing_file_raises_input_error(self, tmp_path: Path) -> None:
        with pytest.raises(InputError, match="not found"):
            webui.create_proof_server(str(tmp_path / "does-not-exist.html"))
