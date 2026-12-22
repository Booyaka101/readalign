"""Calibre UI action and pure-Python helpers for running ``readalign build``."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Callable

SUPPORTED_AUDIO_FILTER = (
    "Audiobooks (*.m4b *.mp3 *.opus *.m4a *.flac *.wav *.ogg *.oga "
    "*.aac *.mp4 *.aiff *.aif *.wma);;All files (*.*)"
)

WARNING_EXIT_CODES = {
    3: "alignment drift exceeded the configured threshold",
    5: "matched book-token fraction fell below the configured threshold",
}


def create_staging_dir() -> str:
    """Create an isolated temp directory so Calibre's managed book folder stays clean."""
    return tempfile.mkdtemp(prefix="readalign-calibre-")


def is_inside_directory(path: str, root: str) -> bool:
    """Return True when ``path`` resolves to ``root`` or a location inside it."""
    try:
        resolved_path = os.path.realpath(path)
        resolved_root = os.path.realpath(root)
        common = os.path.commonpath([resolved_path, resolved_root])
        return os.path.normcase(common) == os.path.normcase(resolved_root)
    except ValueError:
        return False


def classify_build_exit(code: int, out_path: str) -> tuple[str, str]:
    """Classify a ``readalign build`` exit code as ``ok``, ``warning``, or ``error``."""
    if not out_path or not os.path.isfile(out_path):
        return (
            "error",
            f"readalign exited with code {code} and did not produce an EPUB.",
        )
    if code == 0:
        return ("ok", "Read-Along EPUB built successfully.")
    if code in WARNING_EXIT_CODES:
        return (
            "warning",
            f"Read-Along EPUB was created with a warning (exit code {code}): "
            f"{WARNING_EXIT_CODES[code]}.",
        )
    return ("error", f"readalign exited with code {code}.")


def default_output_path(epub_path: str, out_dir: str | None = None) -> str:
    """Return ``<stem>-readalong.epub`` beside the source EPUB or inside ``out_dir``."""
    base_dir = out_dir if out_dir else os.path.dirname(os.path.abspath(epub_path))
    stem = os.path.splitext(os.path.basename(epub_path))[0]
    return os.path.abspath(os.path.join(base_dir, f"{stem}-readalong.epub"))


def validate_inputs(epub_path: str, audio_path: str) -> None:
    """Raise ``ValueError`` if the selected EPUB or audio input does not exist."""
    if not epub_path or not os.path.isfile(epub_path):
        raise ValueError(f"EPUB file not found: {epub_path}")
    if not audio_path or not (os.path.isfile(audio_path) or os.path.isdir(audio_path)):
        raise ValueError(f"Audiobook file or folder not found: {audio_path}")


def find_readalign_executable() -> list[str]:
    """Return the command prefix to invoke readalign (installed CLI or ``python -m``)."""
    located = shutil.which("readalign")
    if located:
        return [located]
    return [sys.executable, "-m", "readalign"]


def build_cli_command(
    epub_path: str,
    audio_path: str,
    out_path: str,
    *,
    model: str = "large-v3-turbo",
    language: str | None = None,
    sidecars: bool = True,
    executable: str | list[str] = "readalign",
    extra_args: list[str] | None = None,
) -> list[str]:
    """Construct the ``readalign build`` subprocess command list."""
    prefix = [executable] if isinstance(executable, str) else list(executable)
    cmd = [
        *prefix,
        "build",
        "--epub",
        epub_path,
        "--audio",
        audio_path,
        "--out",
        out_path,
        "--model",
        model,
    ]
    if language:
        cmd.extend(["--language", language])
    if not sidecars:
        cmd.append("--no-sidecars")
    if extra_args:
        cmd.extend(extra_args)
    return cmd


def run_readalign_subprocess(
    command: list[str],
    *,
    on_line: Callable[[str], object] | None = None,
) -> tuple[int, str]:
    """Run ``command`` and stream combined stdout/stderr lines without shell evaluation."""
    process = subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    captured: list[str] = []
    if process.stdout is not None:
        for raw_line in process.stdout:
            line = raw_line.rstrip("\r\n")
            captured.append(line)
            if on_line is not None:
                on_line(line)
    return_code = process.wait()
    return return_code, "\n".join(captured)


try:
    from calibre.gui2 import error_dialog, info_dialog, warning_dialog
    from calibre.gui2.actions import InterfaceAction
    from qt.core import QFileDialog, QMessageBox, QThread, pyqtSignal

    HAS_CALIBRE = True
except ImportError:  # pragma: no cover - exercised when Calibre is not installed
    HAS_CALIBRE = False


if HAS_CALIBRE:  # pragma: no cover - requires Calibre Qt runtime

    class _ReadAlignWorker(QThread):
        """Background worker thread executing ``readalign build`` without blocking the UI."""

        finished_build = pyqtSignal(int, str, str)

        def __init__(self, command: list[str], out_path: str, parent=None) -> None:
            super().__init__(parent)
            self._command = command
            self._out_path = out_path

        def run(self) -> None:
            code, output = run_readalign_subprocess(self._command)
            self.finished_build.emit(code, output, self._out_path)

    class ReadAlignAction(InterfaceAction):
        """Calibre toolbar action to align a selected EPUB with a local audiobook."""

        name = "ReadAlign"
        action_spec = ("Build Read-Along EPUB", None, "Align selected book with an audiobook", None)

        def genesis(self) -> None:
            self._worker: _ReadAlignWorker | None = None
            self.qaction.triggered.connect(self._on_trigger)

        def _on_trigger(self) -> None:
            rows = self.gui.library_view.selectionModel().selectedRows()
            if not rows or len(rows) != 1:
                error_dialog(
                    self.gui,
                    "ReadAlign",
                    "Select a single book with an EPUB format first.",
                    show=True,
                )
                return

            book_id = self.gui.library_view.model().id(rows[0])
            db = self.gui.current_db.new_api
            epub_path = db.format_abspath(book_id, "EPUB")
            if not epub_path:
                error_dialog(
                    self.gui,
                    "ReadAlign",
                    "The selected book does not have a DRM-free EPUB format.",
                    show=True,
                )
                return

            audio_path, _ = QFileDialog.getOpenFileName(
                self.gui,
                "Select matching audiobook file (Cancel to choose a folder)",
                os.path.dirname(epub_path),
                SUPPORTED_AUDIO_FILTER,
            )
            if not audio_path:
                audio_path = QFileDialog.getExistingDirectory(
                    self.gui,
                    "Select matching audiobook folder",
                    os.path.dirname(epub_path),
                )
            if not audio_path:
                return

            try:
                validate_inputs(epub_path, audio_path)
            except ValueError as exc:
                error_dialog(self.gui, "ReadAlign", str(exc), show=True)
                return

            reply = QMessageBox.question(
                self.gui,
                "ReadAlign",
                "Add the generated Read-Along EPUB back to your Calibre library?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            )
            add_to_library = reply == QMessageBox.StandardButton.Yes
            staging_dir: str | None = None
            if add_to_library:
                staging_dir = create_staging_dir()
                out_path = default_output_path(epub_path, out_dir=staging_dir)
            else:
                chosen_dir = QFileDialog.getExistingDirectory(
                    self.gui,
                    "Select output folder (outside your Calibre library)",
                    os.path.expanduser("~"),
                )
                if not chosen_dir:
                    return
                library_root = (
                    getattr(self.gui.current_db, "library_path", None)
                    or os.path.dirname(epub_path)
                )
                if is_inside_directory(chosen_dir, library_root):
                    error_dialog(
                        self.gui,
                        "ReadAlign",
                        "Choose an output folder outside your Calibre library directory "
                        "to avoid leaving untracked files in the library.",
                        show=True,
                    )
                    return
                out_path = default_output_path(epub_path, out_dir=chosen_dir)

            command = build_cli_command(
                epub_path,
                audio_path,
                out_path,
                sidecars=not add_to_library,
                executable=find_readalign_executable(),
            )

            self._worker = _ReadAlignWorker(command, out_path, parent=self.gui)
            self._worker.finished_build.connect(
                lambda code, log_text, path: self._on_finished(
                    book_id, code, log_text, path, add_to_library, staging_dir
                )
            )
            self._worker.start()

        def _on_finished(
            self,
            book_id: int,
            code: int,
            log_text: str,
            out_path: str,
            add_to_library: bool,
            staging_dir: str | None = None,
        ) -> None:
            try:
                status, message = classify_build_exit(code, out_path)
                if status == "error":
                    error_dialog(
                        self.gui,
                        "ReadAlign failed",
                        message,
                        det_msg=log_text,
                        show=True,
                    )
                    return

                if add_to_library:
                    db = self.gui.current_db.new_api
                    metadata = db.get_metadata(book_id)
                    metadata.title = f"{metadata.title} (Read-Along)"
                    new_id = db.create_book_entry(metadata)
                    db.add_format(new_id, "EPUB", out_path)
                    self.gui.library_view.model().books_added(1)
                    self.gui.library_view.model().refresh()
                    summary = f"{message}\nAdded to your Calibre library as a new book entry."
                else:
                    summary = f"{message}\nSaved Read-Along EPUB to:\n{out_path}"

                if status == "warning":
                    warning_dialog(
                        self.gui,
                        "ReadAlign completed with warnings",
                        summary,
                        det_msg=log_text,
                        show=True,
                    )
                else:
                    info_dialog(
                        self.gui,
                        "ReadAlign complete",
                        summary,
                        det_msg=log_text,
                        show=True,
                    )
            finally:
                if staging_dir:
                    shutil.rmtree(staging_dir, ignore_errors=True)
