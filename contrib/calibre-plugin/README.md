# ReadAlign Calibre Plugin

Author: Christo Bosch

A minimal Calibre InterfaceAction plugin that builds an EPUB 3 Read-Along edition (with Media Overlays) from a book in your Calibre library and a matching DRM-free audiobook file or folder.

## Prerequisites

- Calibre 6.0 or newer
- `readalign` installed on `PATH` (or importable via `python -m readalign`)
- `ffmpeg` and `ffprobe` installed on `PATH`

## Installation

1. Create a ZIP archive containing the files inside `contrib/calibre-plugin/` (`__init__.py`, `action.py`, and `plugin-import-name-readalign_plugin.txt` at the archive root, named for example `readalign-calibre-plugin.zip`).
2. Open Calibre and go to **Preferences -> Plugins -> Load plugin from file**.
3. Select the ZIP file, confirm the prompt, and restart Calibre.
4. Add **ReadAlign** to your main toolbar via **Preferences -> Toolbars & menus**.

## Usage

1. Select one book in Calibre that has a DRM-free `EPUB` format.
2. Click **ReadAlign** on the toolbar.
3. Choose the matching audiobook file (`.m4b`, `.mp3`, `.opus`, `.m4a`, `.flac`), or cancel the file dialog to select a folder of numbered audio tracks.
4. Choose whether to add the generated `<stem>-readalong.epub` back to Calibre as a new book entry (`<Title> (Read-Along)`) or leave it saved alongside the source EPUB.
5. Wait for the background worker to finish. A dialog reports the output path and full `readalign` log output.

## Troubleshooting

- **readalign not found**: Ensure the directory containing the `readalign` script is on the `PATH` visible to Calibre when launched from your desktop environment.
- **No EPUB format**: Convert or import a DRM-free EPUB version of the book before running the action.
- **Exit code 3 / 5**: `readalign` still wrote the EPUB, but drift or token match missed the threshold. Inspect `readalign-report.json` beside the output EPUB.
