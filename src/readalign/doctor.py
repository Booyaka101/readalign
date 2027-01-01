"""Environment self-check and plain-English diagnostics for ``readalign doctor`` and the Web UI.

Everything here is safe to call even when optional or required dependencies are missing. No check
raises on missing packages, missing binaries, or broken GPU runtimes.
"""

from __future__ import annotations

import ctypes
import importlib.metadata
import importlib.util
import os
import platform
import re
import shutil
import subprocess
import sys
from collections.abc import Iterable
from typing import Any

from . import __version__

_MIN_PYTHON = (3, 11)

_CUDA_INSTALL_HINT = "pip install nvidia-cublas-cu12 nvidia-cudnn-cu12"
_MLX_INSTALL_HINT = 'pip install "readalign[mlx]"'

_OPTIONAL_EXTRAS: tuple[dict[str, Any], ...] = (
    {
        "name": "qwen3",
        "label": "Qwen3 forced aligner (Apache-2.0)",
        "modules": ("torch", "qwen_asr"),
        "packages": ("torch", "qwen-asr"),
        "install_hint": 'pip install "readalign[qwen3]"',
    },
    {
        "name": "refine",
        "label": "MMS_FA forced aligner (torchaudio, CC BY-NC 4.0)",
        "modules": ("torch", "torchaudio"),
        "packages": ("torch", "torchaudio"),
        "install_hint": 'pip install "readalign[refine]"',
    },
    {
        "name": "mlx",
        "label": "Apple Silicon MLX Whisper backend",
        "modules": ("mlx_whisper",),
        "packages": ("mlx-whisper",),
        "install_hint": _MLX_INSTALL_HINT,
    },
    {
        "name": "multilingual",
        "label": "Multilingual number normalization (num2words)",
        "modules": ("num2words",),
        "packages": ("num2words",),
        "install_hint": 'pip install "readalign[multilingual]"',
    },
)

_VERSION_TOKEN_RE = re.compile(r"version\s+([^\s]+)", re.IGNORECASE)


def _default_cache_dir() -> str:
    if os.name == "nt":
        base = os.environ.get("LOCALAPPDATA") or os.path.expanduser("~")
        return os.path.join(base, "readalign", "cache")
    base = os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache")
    return os.path.join(base, "readalign")


def _ffmpeg_install_hint() -> str:
    if os.name == "nt":
        return "winget install Gyan.FFmpeg (or download from https://ffmpeg.org/download.html)"
    if sys.platform == "darwin":
        return "brew install ffmpeg"
    return "sudo apt install ffmpeg (or https://ffmpeg.org/download.html)"


def _package_version(package_name: str, module_name: str | None = None) -> tuple[bool, str | None]:
    """Return ``(installed, version_or_none)`` without importing heavy packages."""
    mod = module_name or package_name.replace("-", "_")
    spec_found = False
    try:
        spec_found = importlib.util.find_spec(mod) is not None
    except (ImportError, ValueError, AttributeError):
        spec_found = False

    version: str | None = None
    try:
        version = importlib.metadata.version(package_name)
    except importlib.metadata.PackageNotFoundError:
        version = None
    except Exception:
        version = None

    installed = spec_found or (version is not None)
    return installed, version


def _probe_tool(name: str, *, timeout: float = 5.0) -> dict[str, Any]:
    """Locate ``name`` on PATH and parse its ``-version`` banner safely."""
    path = shutil.which(name)
    if not path:
        return {
            "name": name,
            "ok": False,
            "path": None,
            "version": None,
            "banner": None,
            "error": f"{name} not found on PATH",
        }
    try:
        result = subprocess.run(
            [path, "-version"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {
            "name": name,
            "ok": False,
            "path": path,
            "version": None,
            "banner": None,
            "error": str(exc),
        }
    combined = (result.stdout or "") + "\n" + (result.stderr or "")
    lines = [line.strip() for line in combined.splitlines() if line.strip()]
    banner = lines[0] if lines else None
    version = None
    if banner:
        match = _VERSION_TOKEN_RE.search(banner)
        version = match.group(1) if match else banner
    ok = result.returncode == 0
    return {
        "name": name,
        "ok": ok,
        "path": path,
        "version": version,
        "banner": banner,
        "error": None if ok else f"{name} exited with code {result.returncode}",
    }


def _try_load_library(candidates: Iterable[str]) -> str | None:
    """Return the first shared library name/path that loads cleanly via ctypes, or None."""
    for candidate in candidates:
        try:
            ctypes.CDLL(candidate)
            return candidate
        except OSError:
            continue
    return None


def _check_cuda_libraries(ct2_module: Any | None = None) -> dict[str, Any]:
    """Verify NVIDIA cuBLAS and cuDNN runtime libraries can be loaded for CTranslate2."""
    ct2_dir = ""
    if ct2_module is not None:
        ct2_file = getattr(ct2_module, "__file__", None)
        if ct2_file:
            ct2_dir = os.path.dirname(os.path.abspath(ct2_file))

    if os.name == "nt":
        cublas_names = ["cublas64_12.dll", "cublas64_11.dll"]
        cudnn_names = [
            "cudnn_ops64_9.dll",
            "cudnn64_9.dll",
            "cudnn_ops_infer64_8.dll",
            "cudnn64_8.dll",
        ]
    elif sys.platform == "darwin":
        cublas_names = []
        cudnn_names = []
    else:
        cublas_names = ["libcublas.so.12", "libcublas.so.11", "libcublas.so"]
        cudnn_names = [
            "libcudnn_ops.so.9",
            "libcudnn.so.9",
            "libcudnn_ops_infer.so.8",
            "libcudnn.so.8",
            "libcudnn.so",
        ]

    cublas_candidates = list(cublas_names)
    cudnn_candidates = list(cudnn_names)
    if ct2_dir:
        cublas_candidates.extend(
            os.path.join(ct2_dir, name)
            for name in cublas_names
            if os.path.isfile(os.path.join(ct2_dir, name))
        )
        cudnn_candidates.extend(
            os.path.join(ct2_dir, name)
            for name in cudnn_names
            if os.path.isfile(os.path.join(ct2_dir, name))
        )

    cublas_loaded = _try_load_library(cublas_candidates)
    cudnn_loaded = _try_load_library(cudnn_candidates)
    return {
        "cublas_ok": cublas_loaded is not None,
        "cublas_library": cublas_loaded,
        "cudnn_ok": cudnn_loaded is not None,
        "cudnn_library": cudnn_loaded,
        "ok": (cublas_loaded is not None) and (cudnn_loaded is not None),
    }


def _check_accelerator() -> dict[str, Any]:
    """Detect CUDA GPU (with runtime DLL load check), Apple Silicon MLX, or CPU mode."""
    is_apple_silicon = sys.platform == "darwin" and platform.machine() == "arm64"
    mlx_installed, mlx_version = _package_version("mlx-whisper", "mlx_whisper")

    try:
        from .asr import enable_cuda_libraries

        enable_cuda_libraries()
    except Exception:
        pass

    ct2_installed = False
    ct2_version: str | None = None
    cuda_devices = 0
    ct2_error: str | None = None
    ct2_module: Any | None = None
    try:
        import ctranslate2

        ct2_module = ctranslate2
        ct2_installed = True
        ct2_version = getattr(ct2_module, "__version__", None)
        if not ct2_version:
            _, ct2_version = _package_version("ctranslate2", "ctranslate2")
        cuda_devices = int(ct2_module.get_cuda_device_count())
    except ImportError as exc:
        ct2_error = str(exc)
    except Exception as exc:
        ct2_installed = True
        ct2_error = str(exc)

    cuda_libs = (
        _check_cuda_libraries(ct2_module)
        if cuda_devices > 0
        else {
            "cublas_ok": False,
            "cublas_library": None,
            "cudnn_ok": False,
            "cudnn_library": None,
            "ok": False,
        }
    )

    hint: str | None = None
    warning: str | None = None

    if cuda_devices > 0 and cuda_libs["ok"]:
        device = "cuda"
        backend = "faster-whisper"
        plural = "device" if cuda_devices == 1 else "devices"
        label = f"CUDA GPU ready ({cuda_devices} {plural})"
        detail = "NVIDIA GPU and cuBLAS/cuDNN runtime libraries are ready."
    elif cuda_devices > 0:
        device = "cpu"
        backend = "faster-whisper"
        missing_parts = []
        if not cuda_libs["cublas_ok"]:
            missing_parts.append("cuBLAS")
        if not cuda_libs["cudnn_ok"]:
            missing_parts.append("cuDNN")
        missing_label = " and ".join(missing_parts) or "CUDA runtime"
        label = "CPU mode (CUDA DLLs missing)"
        detail = (
            f"Found {cuda_devices} CUDA device(s), but {missing_label} failed to load; "
            "readalign will fall back to CPU."
        )
        warning = detail
        hint = _CUDA_INSTALL_HINT
    elif is_apple_silicon and mlx_installed:
        device = "mlx"
        backend = "mlx"
        label = "Apple Silicon MLX ready"
        detail = f"mlx-whisper {mlx_version or 'installed'} detected on Apple Silicon."
    elif is_apple_silicon:
        device = "cpu"
        backend = "faster-whisper"
        label = "CPU mode (MLX optional)"
        detail = "Running on Apple Silicon CPU. Install mlx-whisper for Metal GPU acceleration."
        hint = _MLX_INSTALL_HINT
    else:
        device = "cpu"
        backend = "faster-whisper"
        label = "CPU mode"
        detail = "No CUDA GPU detected; transcription will run on CPU (slower than GPU)."
        hint = (
            f"If you have an NVIDIA GPU, install CUDA runtime libraries: {_CUDA_INSTALL_HINT}"
        )

    return {
        "device": device,
        "backend": backend,
        "label": label,
        "detail": detail,
        "cuda_devices": cuda_devices,
        "cuda_libraries": cuda_libs,
        "ctranslate2": {
            "installed": ct2_installed,
            "version": ct2_version,
            "error": ct2_error,
        },
        "apple_silicon": is_apple_silicon,
        "mlx_whisper": {
            "installed": mlx_installed,
            "version": mlx_version,
        },
        "warning": warning,
        "install_hint": hint,
    }


def _check_optional_extras() -> dict[str, dict[str, Any]]:
    extras: dict[str, dict[str, Any]] = {}
    for entry in _OPTIONAL_EXTRAS:
        versions: dict[str, str | None] = {}
        all_installed = True
        for pkg, mod in zip(entry["packages"], entry["modules"], strict=True):
            installed, ver = _package_version(pkg, mod)
            versions[pkg] = ver
            if not installed:
                all_installed = False
        extras[entry["name"]] = {
            "installed": all_installed,
            "label": entry["label"],
            "packages": versions,
            "install_hint": entry["install_hint"],
        }
    return extras


def _check_epubcheck() -> dict[str, Any]:
    java_path = shutil.which("java")
    try:
        from .verify import find_epubcheck

        tool_path = find_epubcheck("auto")
    except Exception:
        return {
            "available": False,
            "path": None,
            "java_path": java_path,
            "needs_java": False,
            "install_hint": (
                "Download epubcheck from https://github.com/w3c/epubcheck and place "
                "epubcheck.jar on PATH or in EPUBCHECK_HOME"
            ),
        }
    needs_java = tool_path.lower().endswith(".jar")
    available = (not needs_java) or (java_path is not None)
    hint = None
    if needs_java and not java_path:
        hint = "epubcheck.jar was found, but Java is not on PATH; install a JRE/JDK"
    return {
        "available": available,
        "path": tool_path,
        "java_path": java_path,
        "needs_java": needs_java,
        "install_hint": hint,
    }


def _check_cache_dir(cache_dir: str | None = None) -> dict[str, Any]:
    path = os.path.abspath(cache_dir or _default_cache_dir())
    exists = os.path.isdir(path)
    cached_files = 0
    if exists:
        try:
            cached_files = sum(
                1 for name in os.listdir(path) if name.lower().endswith(".json")
            )
        except OSError:
            cached_files = 0

    probe_target = path
    while probe_target and not os.path.exists(probe_target):
        parent = os.path.dirname(probe_target)
        if parent == probe_target:
            break
        probe_target = parent
    writable = bool(probe_target and os.access(probe_target, os.W_OK))
    return {
        "path": path,
        "exists": exists,
        "writable": writable,
        "cached_files": cached_files,
    }


def diagnose_environment(*, cache_dir: str | None = None) -> dict[str, Any]:
    """Inspect Python, ffmpeg/ffprobe, ASR acceleration, optional extras, epubcheck, and cache."""
    py_ver = sys.version_info
    python_ok = (py_ver.major, py_ver.minor) >= _MIN_PYTHON
    python_info = {
        "version": f"{py_ver.major}.{py_ver.minor}.{py_ver.micro}",
        "required": f">={_MIN_PYTHON[0]}.{_MIN_PYTHON[1]}",
        "executable": sys.executable,
        "platform": platform.platform(),
        "ok": python_ok,
    }

    ffmpeg_info = _probe_tool("ffmpeg")
    ffprobe_info = _probe_tool("ffprobe")
    if not ffmpeg_info["ok"] or not ffprobe_info["ok"]:
        ffmpeg_hint = _ffmpeg_install_hint()
    else:
        ffmpeg_hint = None

    fw_installed, fw_version = _package_version("faster-whisper", "faster_whisper")
    faster_whisper_info = {
        "installed": fw_installed,
        "version": fw_version,
        "ok": fw_installed,
        "install_hint": None if fw_installed else "pip install faster-whisper",
    }

    accelerator = _check_accelerator()
    extras = _check_optional_extras()
    epubcheck = _check_epubcheck()
    cache = _check_cache_dir(cache_dir)

    warnings: list[str] = []
    hints: list[str] = []
    if not python_ok:
        warnings.append(
            f"Python {python_info['version']} is older than the required {python_info['required']}."
        )
    if not ffmpeg_info["ok"]:
        warnings.append("ffmpeg is missing from PATH.")
    if not ffprobe_info["ok"]:
        warnings.append("ffprobe is missing from PATH.")
    if ffmpeg_hint:
        hints.append(f"Install ffmpeg: {ffmpeg_hint}")
    mlx_installed = bool(
        (extras.get("mlx") or {}).get("installed")
        or (
            accelerator.get("apple_silicon")
            and (accelerator.get("mlx_whisper") or {}).get("installed")
        )
    )
    asr_ready = fw_installed or mlx_installed
    if not asr_ready:
        warnings.append("faster-whisper is not installed.")
        hints.append("Install faster-whisper: pip install faster-whisper")
    elif not fw_installed and mlx_installed and not accelerator.get("apple_silicon"):
        warnings.append(
            "faster-whisper is not installed (mlx-whisper only runs natively on Apple Silicon)."
        )
        hints.append("Install faster-whisper: pip install faster-whisper")
    if accelerator.get("warning"):
        warnings.append(str(accelerator["warning"]))
    if accelerator.get("install_hint") and accelerator["device"] == "cpu":
        hints.append(f"GPU acceleration: {accelerator['install_hint']}")
    if epubcheck.get("needs_java") and not epubcheck.get("java_path"):
        warnings.append("epubcheck.jar found, but Java is missing from PATH.")
        hints.append(str(epubcheck["install_hint"]))

    ready = bool(python_ok and ffmpeg_info["ok"] and ffprobe_info["ok"] and asr_ready)
    return {
        "readalign_version": __version__,
        "ok": ready,
        "python": python_info,
        "ffmpeg": ffmpeg_info,
        "ffprobe": ffprobe_info,
        "ffmpeg_install_hint": ffmpeg_hint,
        "faster_whisper": faster_whisper_info,
        "accelerator": accelerator,
        "extras": extras,
        "epubcheck": epubcheck,
        "cache": cache,
        "warnings": warnings,
        "hints": hints,
    }


def _status_tag(ok: bool, *, optional: bool = False, warn: bool = False) -> str:
    if ok:
        return "[ok]"
    if warn:
        return "[warn]"
    if optional:
        return "[optional]"
    return "[missing]"


def format_doctor_report(info: dict[str, Any]) -> str:
    """Format the output of :func:`diagnose_environment` as a crisp plain-English report."""
    lines: list[str] = []
    ver = info.get("readalign_version", __version__)
    ready = bool(info.get("ok"))
    status_line = (
        "Ready to build and proof audiobooks." if ready else "Action needed before running."
    )
    lines.append(f"readalign {ver} environment check")
    lines.append(f"Status: {status_line}")
    lines.append("")

    py = info.get("python", {})
    py_tag = _status_tag(bool(py.get("ok")))
    lines.append(
        f"  {py_tag:<10} Python          {py.get('version', 'unknown')} "
        f"(requires {py.get('required', '>=3.11')})"
    )

    for key, label in (("ffmpeg", "ffmpeg"), ("ffprobe", "ffprobe")):
        tool = info.get(key, {})
        tag = _status_tag(bool(tool.get("ok")))
        if tool.get("ok"):
            ver_text = tool.get("version") or "found"
            lines.append(f"  {tag:<10} {label:<15} {ver_text} ({tool.get('path')})")
        else:
            lines.append(f"  {tag:<10} {label:<15} not found on PATH")

    fw = info.get("faster_whisper", {})
    mlx_ready = bool((info.get("extras", {}).get("mlx") or {}).get("installed"))
    fw_tag = _status_tag(bool(fw.get("installed")), optional=mlx_ready)
    if fw.get("installed"):
        lines.append(f"  {fw_tag:<10} faster-whisper  {fw.get('version') or 'installed'}")
    elif mlx_ready:
        lines.append(f"  {fw_tag:<10} faster-whisper  not installed (using mlx-whisper)")
    else:
        lines.append(f"  {fw_tag:<10} faster-whisper  not installed")

    accel = info.get("accelerator", {})
    accel_device = accel.get("device", "cpu")
    accel_warn = bool(accel.get("warning"))
    accel_tag = _status_tag(
        accel_device in {"cuda", "mlx"}, warn=accel_warn, optional=not accel_warn
    )
    lines.append(f"  {accel_tag:<10} Accelerator     {accel.get('label', 'CPU mode')}")
    if accel.get("detail"):
        lines.append(f"             {'':<15} {accel['detail']}")

    epubcheck = info.get("epubcheck", {})
    ec_ok = bool(epubcheck.get("available"))
    ec_warn = bool(epubcheck.get("needs_java") and not epubcheck.get("java_path"))
    ec_tag = _status_tag(ec_ok, optional=not ec_warn, warn=ec_warn)
    if ec_ok:
        lines.append(f"  {ec_tag:<10} epubcheck       available ({epubcheck.get('path')})")
    elif ec_warn:
        lines.append(
            f"  {ec_tag:<10} epubcheck       jar found ({epubcheck.get('path')}), Java missing"
        )
    else:
        lines.append(f"  {ec_tag:<10} epubcheck       not installed (optional, for --verify)")

    cache = info.get("cache", {})
    cache_tag = _status_tag(bool(cache.get("writable", True)), warn=not cache.get("writable", True))
    cached_count = int(cache.get("cached_files", 0) or 0)
    cache_note = (
        f"{cached_count} cached track(s)" if cache.get("exists") else "created on first run"
    )
    lines.append(f"  {cache_tag:<10} Cache dir       {cache.get('path', '')} ({cache_note})")

    extras = info.get("extras", {})
    if extras:
        lines.append("")
        lines.append("Optional extras:")
        for name, item in extras.items():
            installed = bool(item.get("installed"))
            tag = _status_tag(installed, optional=True)
            if installed:
                pkgs = item.get("packages") or {}
                ver_parts = [f"{k} {v}" if v else k for k, v in pkgs.items()]
                lines.append(f"  {tag:<10} {name:<15} {', '.join(ver_parts)}")
            else:
                lines.append(
                    f"  {tag:<10} {name:<15} not installed ({item.get('install_hint', '')})"
                )

    hints = info.get("hints") or []
    if hints:
        lines.append("")
        lines.append("Next steps:")
        for hint in hints:
            lines.append(f"  - {hint}")

    return "\n".join(lines)
