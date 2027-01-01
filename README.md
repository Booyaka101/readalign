<picture>
  <source media="(prefers-color-scheme: dark)" srcset=".github/assets/banner-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset=".github/assets/banner-light.svg">
  <img alt="readalign: turn an audiobook and matching ebook into one EPUB 3 with Media Overlays" src=".github/assets/banner-light.svg" width="100%">
</picture>

<p align="center">
  <a href="https://pypi.org/project/readalign/"><picture><source media="(prefers-color-scheme: dark)" srcset=".github/assets/btn-1-dark.svg"><img alt="Install on PyPI" src=".github/assets/btn-1-light.svg" height="34"></picture></a>
  &nbsp;
  <a href="https://github.com/Booyaka101/readalign/releases/latest"><picture><source media="(prefers-color-scheme: dark)" srcset=".github/assets/btn-2-dark.svg"><img alt="Latest release" src=".github/assets/btn-2-light.svg" height="34"></picture></a>
  &nbsp;
  <a href="https://github.com/sponsors/Booyaka101"><picture><source media="(prefers-color-scheme: dark)" srcset=".github/assets/btn-3-dark.svg"><img alt="Sponsor" src=".github/assets/btn-3-light.svg" height="34"></picture></a>
</p>

<p align="center">
  <a href="https://github.com/Booyaka101/readalign/actions/workflows/ci.yml"><img alt="CI" src="https://img.shields.io/github/actions/workflow/status/Booyaka101/readalign/ci.yml?branch=main&style=flat-square&labelColor=181816&color=1f6f4a"></a>
  <a href="https://pypi.org/project/readalign/"><img alt="PyPI" src="https://img.shields.io/pypi/v/readalign?style=flat-square&labelColor=181816&color=c24d2c"></a>
  <a href="https://pypi.org/project/readalign/"><img alt="Python" src="https://img.shields.io/pypi/pyversions/readalign?style=flat-square&labelColor=181816&color=5c5a54"></a>
  <a href="./LICENSE"><img alt="License: AGPL-3.0" src="https://img.shields.io/badge/license-AGPL--3.0-5c5a54?style=flat-square&labelColor=181816"></a>
</p>

<p align="center">
  <a href="#quick-start">Quick Start</a> &nbsp;&middot;&nbsp;
  <a href="#pipeline">Pipeline</a> &nbsp;&middot;&nbsp;
  <a href="#telemetry">Telemetry</a> &nbsp;&middot;&nbsp;
  <a href="#commands">Commands</a> &nbsp;&middot;&nbsp;
  <a href="#reference-and-deep-dives">Reference</a> &nbsp;&middot;&nbsp;
  <a href="#support-and-licence">Support</a>
</p>

Turn an audiobook you own and the matching ebook you own into a single EPUB 3 with conformant Media Overlays: the words highlight as the narrator reads them in any reading system that supports EPUB 3 read-aloud.

> [!IMPORTANT]
> **100% local, DRM-free only.** There is no account, no API key, and no upload. The only network access is the one-time download of the speech model. Requires Python 3.11+ plus `ffmpeg` and `ffprobe` on `PATH` ([ffmpeg.org/download.html](https://ffmpeg.org/download.html)); readalign shells out to them and does not vendor a copy.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset=".github/assets/demo-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset=".github/assets/demo-light.svg">
  <img alt="readalign terminal replay on bundled Aesop sample" src=".github/assets/demo-light.svg" width="100%">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset=".github/assets/divider-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset=".github/assets/divider-light.svg">
  <img alt="" src=".github/assets/divider-light.svg" width="100%">
</picture>

## Quick Start

```bash
pip install readalign
# or run without installing permanently:
uvx readalign build --audio audiobook.m4b --epub book.epub --out read-along.epub
```

| Workflow | Command | What it does |
| --- | --- | --- |
| **Browser Studio** | `readalign ui` | Drag-and-drop EPUB and audiobook workbench with live environment badges, presets, and built-in proof viewer |
| **One-line build** | `readalign build book.epub audiobook.m4b` | Auto-detects EPUB and audio in either order and writes `<epub-stem>-readalong.epub` in the current directory |
| **Setup check** | `readalign doctor` | Verifies Python, `ffmpeg`/`ffprobe`, GPU acceleration, optional extras, `epubcheck`, and transcript cache |

The explicit flag syntax (`readalign build --audio audiobook/ --epub book.epub --out read-along.epub`) remains supported everywhere.

> [!TIP]
> An NVIDIA GPU is optional. On CUDA, a 7-hour book transcribes in about 12 minutes; on CPU the same book takes hours, so use a smaller `--model` there. If a GPU is present but its CUDA libraries will not load, readalign prints a notice and continues on CPU. Pass `--open` on `build` or `proof` to launch the interactive proof viewer when done.

## What It Produces

| Artifact | Contents |
| --- | --- |
| **EPUB 3.3 file** | Your ebook, audio, one SMIL overlay per chapter, `media-overlay` links, `media:duration` metadata, and a highlight stylesheet. Passes `epubcheck 5.2.1` with zero messages. |
| **`readalign-report.json`** | Coverage, drift, per-document statistics, which documents got no overlay, and which regions never matched, each quoted with a short excerpt of the book's own words so a bad match is obvious without opening the JSON. |
| **Sidecars (`<name>-sidecars/`)** | One WebVTT file per chapter and audio file, plus `align.json` with every sentence's id, clip times, confidence, and text. Reruns clear previous `.vtt` and `align.json` files so nothing stale stays behind. Disable with `--no-sidecars`. |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset=".github/assets/divider-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset=".github/assets/divider-light.svg">
  <img alt="" src=".github/assets/divider-light.svg" width="100%">
</picture>

## Pipeline

<picture>
  <source media="(prefers-color-scheme: dark)" srcset=".github/assets/pipeline-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset=".github/assets/pipeline-light.svg">
  <img alt="readalign 5-stage alignment pipeline" src=".github/assets/pipeline-light.svg" width="100%">
</picture>

1. **ffprobe** reads every audio file. FLAC, WAV, ALAC, and WMA are transcoded to AAC because EPUB 3 only accepts MP3, MP4 audio, and Opus; MP3, M4A/M4B, and Opus are stream-copied with no re-encoding.
2. **faster-whisper** (or MLX on Apple Silicon) transcribes with word timestamps. Transcripts are cached per file, keyed by a streamed SHA-256 of the prepared audio, chapter boundaries, and recogniser settings. A second run skips transcription while still preparing and hashing the audio. Older cache keys are invalidated once; malformed entries are ignored and rebuilt.
3. Both streams are normalised to comparable tokens: case folded, accents stripped, punctuation dropped, and digits/roman numerals spelled out (`"Chapter XVIII"` and `"chapter eighteen"` match).
4. **Alignment** pins the two streams together with n-grams occurring exactly once on each side, keeps the longest increasing chain, and diffs only the small regions between anchors. A 20-hour book aligns in a few hundred megabytes rather than a 200k x 200k dynamic programming matrix.
5. XHTML is rewritten so each sentence is wrapped in `<span id="ra-1-7">`. Existing ids are never touched, and sentence boundaries inside `<em>` or `<a>` are split without changing a character of text.
6. Overlay `seq` elements mirror the document's nesting. Footnotes, endnotes, page numbers, sidebars, and annotations keep their `epub:type`, and tables, lists, and figures nest the same way.
7. Overlays, manifest items, and metadata go into the package document, written mimetype-first and uncompressed as OCF requires.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset=".github/assets/divider-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset=".github/assets/divider-light.svg">
  <img alt="" src=".github/assets/divider-light.svg" width="100%">
</picture>

## Telemetry

<picture>
  <source media="(prefers-color-scheme: dark)" srcset=".github/assets/metrics-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset=".github/assets/metrics-light.svg">
  <img alt="readalign measured throughput and accuracy metrics" src=".github/assets/metrics-light.svg" width="100%">
</picture>

## Commands

| Command | Purpose |
| --- | --- |
| `readalign ui` | Launch the local Studio Web Workbench on `127.0.0.1` (default port `8780`) |
| `readalign build` | Align an EPUB and audiobook into a read-along EPUB 3 with report and sidecars |
| `readalign proof` | Generate `proof.html`, `proof-report.json`, `pickups.md`, `pickups.csv`, and DAW markers |
| `readalign check` | Validate package structure, fragment targets, audio bounds, durations, and optional `--a11y --preset apple-books` |
| `readalign view <proof.html>` | Serve an existing proof report over a Range-capable loopback HTTP server |
| `readalign patch` | Rebuild overlays from an edited `align.json` without re-running ASR |
| `readalign batch` | Discover and build multiple book pairs from `--library`, `--ebooks`/`--audiobooks`, or `--manifest` |
| `readalign watch` | Poll `--in` for settled EPUB + audio pairs and build them into `--out` |
| `readalign doctor` | Diagnose Python, `ffmpeg`/`ffprobe`, CUDA/MLX/CPU, extras, `epubcheck`, and cache (`--json` supported) |

### Proof Workbench Shortcuts (`readalign proof` / `readalign ui`)

| Action | Keys |
| --- | --- |
| Play / Pause | <kbd>Space</kbd> |
| Next / Previous issue | <kbd>J</kbd> / <kbd>K</kbd> |
| Replay active clip | <kbd>R</kbd> |
| Toggle Pickup / Dismiss | <kbd>P</kbd> / <kbd>D</kbd> |
| Edit note | <kbd>N</kbd> |
| Nudge -2s / +2s | <kbd>[</kbd> / <kbd>]</kbd> |
| Search issues | <kbd>/</kbd> |
| Switch tabs | <kbd>1</kbd> / <kbd>2</kbd> |
| Toggle shortcuts help | <kbd>?</kbd> |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset=".github/assets/divider-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset=".github/assets/divider-light.svg">
  <img alt="" src=".github/assets/divider-light.svg" width="100%">
</picture>

## Reference and Deep Dives

<details>
<summary><strong>Sample run (Aesop) and full-length benchmark (Frankenstein, 7.5 h)</strong></summary>

A public-domain pair is bundled in `examples/aesop`: two minutes of a LibriVox recording and the matching Project Gutenberg text. From a checkout:

```bash
readalign build \
    --audio examples/aesop/aesop-section-37.mp3 \
    --epub examples/aesop/aesop-two-fables.epub \
    --out aligned.epub --model tiny.en --language en --device cpu
```

Two minutes of audio is not worth spinning up a GPU for, hence `--device cpu`. Real output on a cold cache:

```text
readalign 1.8.0
reading examples/aesop/aesop-two-fables.epub
  2 content documents, 18 sentences
preparing 1 audio file(s)
  [1/1] aesop-section-37.mp3 -> stream copy
transcribing
  loading whisper model 'tiny.en' on cpu (int8)
  [1/1] aesop-section-37.mp3: transcribing 1:58
      298 words so far, 1:58/1:58 audio in 0:03 (35.8x realtime)
  298 words in 3.3s on cpu
aligning
  aligning 245 book tokens against 300 spoken tokens
wrote D:\Repos\ideas\readalign\aligned.epub (0.9 MB, 2 overlays, 0:01:11.640)
wrote 3 sidecar file(s) to D:\Repos\ideas\readalign\aligned-sidecars
  sentences      18/18 timed (100.0%)
  interpolated   0   low confidence 0
  token match    95.1%
  drift          max 0.00s, p95 0.00s, threshold 2.50s
  report         D:\Repos\ideas\readalign\readalign-report.json
```

Run it again and the transcribing lines become `298 words from cache`. The recording opens and closes with the LibriVox announcement, which has no counterpart in the text, so readalign trims it: the first overlay starts at 20.5 seconds.

Fetch the sample or a full-length pair yourself:

```bash
python scripts/fetch_samples.py short    # rebuilds examples/aesop
python scripts/fetch_samples.py long     # Frankenstein, 7.5 hours over 25 files
```

Verify the result with `readalign check` (walks the package document, checks fragment targets, manifested audio, `clipEnd` against ffprobe duration, and declared `media:duration`; exits non-zero on failure; supports `--json`):

```text
$ readalign check aligned.epub
checking D:\Repos\ideas\readalign\aligned.epub
  overlays       2
  sentences      18
  clip time      0.02 hours
  media:duration 0.02 hours declared
  result         ok
```

Run the official validator directly or via `--verify`:

```bash
java -jar epubcheck.jar aligned.epub
# or let readalign run it (exits 4 on errors):
readalign build --audio ... --epub ... --verify C:/tools/epubcheck.jar
```

Leaving the value off `--verify` searches `PATH`, `EPUBCHECK_HOME`, and `JAVA_HOME`.

**Full-length run (Frankenstein, 7 h 26 m, 25 files, RTX 4090):**

```text
reading frankenstein-se.epub
  38 content documents, 3403 sentences
preparing 25 audio file(s)
transcribing
  loading whisper model 'large-v3-turbo' on cuda (float16)
  [1/25] frankenstein_00_shelley_64kb.mp3: transcribing 32:56
  ...
  75799 words in 718.6s on cuda
aligning
  aligning 78488 book tokens against 75827 spoken tokens
wrote frankenstein.epub (205.0 MB, 30 overlays, 6:59:25.256)
wrote 44 sidecar file(s) to frankenstein-sidecars
  sentences      3250/3403 timed (95.5%)
  interpolated   9   low confidence 10
  token match    94.0%
  drift          max 3.98s, p95 0.00s, threshold 2.50s
  untimed matter 128 sentences before the narration, 25 after
  no overlay     8 document(s): text/titlepage.xhtml, text/imprint.xhtml, ...
```

Twelve minutes of transcription, about ninety seconds for everything else. It passes epubcheck with no messages and `readalign check` reports the same 3250 sentences. That run exits 3 because the 8 skipped documents (title page, imprint, 1831 introduction, preface, dedication, epigraph, colophon, copyright page) and 153 untimed sentences are unnarrated, and one endnote phrase matched the closing credits, pushing its neighbouring heading into a 4-second window. Everything the narrator actually reads has drift 0; `--drift-threshold 4` exits 0.

</details>

<details>
<summary><strong>Full CLI options, chapter splitting, and MP3/AAC transcoding</strong></summary>

```text
[INPUT INPUT]            optional positional EPUB and audio input in either order
--audio PATH             a file, a directory of numbered files, or a glob
--epub PATH              the matching DRM-free EPUB (EPUB 2 is upgraded to EPUB 3 in memory)
--out PATH               the EPUB to write (default: <epub-stem>-readalong.epub)
--report PATH            JSON report path (default: readalign-report.json beside --out)
--open                   serve and open the proof report in your browser when done
                         (enables --proof-report if not set)
--model NAME             ASR model name (default: large-v3-turbo)
--language CODE          ISO code of the narration (default: detect)
--asr-backend NAME       auto (default), faster-whisper, or mlx (Apple Silicon)
--batch-size N           batch size for faster-whisper batched inference (default: 1)
--drift-threshold SECS   exit 3 if any sentence drifts more than this (default: 2.5)
--min-token-match N      exit 5 if matched book-token fraction is below N (0 to 1; default: 0)
--sidecars/--no-sidecars write WebVTT and align.json next to the output (default: on)
--dry-run                probe the inputs and print the plan, transcribe nothing
--narrator NAME          value for the media:narrator metadata
--refine                 sharpen boundaries with a forced aligner (default: MMS_FA)
--aligner mms|qwen3      forced-alignment backend: qwen3 (Apache-2.0, readalign[qwen3]) or
                         mms (CC BY-NC 4.0, readalign[refine]); implies --refine
--granularity LEVEL      SMIL highlight granularity: sentence (default) or word
--external-audio-base URL
                         host audio remotely under an http:// or https:// base URL instead
                         of embedding audio files inside the EPUB
--highlight-color COLOR  custom CSS background color for the active read-along highlight
--highlight-css PATH     path to a custom CSS file for media-overlay highlighting
--accessibility-metadata add EPUB Accessibility 1.1 schema.org metadata
--preset apple-books     apply Apple Books metadata and highlight defaults
--skip-doc PATTERN       skip spine document matching href, filename, or glob (repeatable)
--chapters PATH          JSON chapter map pinning documents to audio tracks or time windows
--proof-report [PATH]    write an interactive HTML proofing report next to --out (or at PATH)
--device auto|cuda|cpu   where to run the recogniser (default: auto)
--beam-size N            whisper beam size (default: 5)
--no-vad                 disable the voice-activity filter
--audio-bitrate RATE     bitrate when audio has to be transcoded (default: 96k)
--audio-format MODE      auto (default, preserves supported codecs), mp3, or aac (transcodes to .m4a)
--split-chapters POLICY  split monolithic audio at embedded chapters or max duration:
                         auto, always, or never (default: auto)
--max-track-minutes N    max minutes per prepared track before cutting at silence; 0 disables
                         duration splitting when chapters are absent (default: 45)
--verify [JAR]           validate the result with epubcheck after writing it (needs Java);
                         pass its jar path, or leave the value off to search PATH,
                         EPUBCHECK_HOME and JAVA_HOME for one
--work-dir PATH          scratch directory instead of a temporary one
--cache-dir PATH         transcript cache location
--no-cache               neither read nor write the transcript cache
--no-upgrade-epub2       refuse EPUB 2 input instead of upgrading it to EPUB 3 in memory
--quiet                  only print errors and the summary
```

Multiple files are ordered by natural sort (`part2.mp3` before `part10.mp3`). Single-file and multi-file audiobooks both use a continuous timeline without assuming one file per chapter.

By default (`--split-chapters auto`), a single-file audiobook with two or more embedded chapters is split into `audio/partNNN.*` per chapter, and any track or chapter longer than `--max-track-minutes` (default `45`; `0` disables duration cuts) is subdivided at silences. Use `--split-chapters always` to force chapter splitting whenever two or more chapters exist, or `--split-chapters never` to keep each input file as one track. Each segment's real container duration is probed so offsets stay exact across packet boundaries, and transcripts are cached per prepared segment.

For readers that cannot decode AAC or Opus (requires readalign 1.3.0+):

```bash
readalign build --audio book.m4b --epub book.epub --out read-along.epub --audio-format mp3
```

Existing MP3 sources are stream-copied. Other codecs are re-encoded with `libmp3lame` at `--audio-bitrate` (default `96k`). Re-encoding takes time and can reduce quality without modifying source files. Timings are measured against the prepared MP3, and changing the prepared audio changes the transcript cache key, so the first build in this mode may re-transcribe. The report records `audio_format` and which files were transcoded. This does not fix reader resume bugs; combine it with chapter splitting when a reader struggles with a single multi-hour track.

Use a dedicated `--work-dir`: its `audio/partNNN.mp3`, `.m4a`, `.opus`, and `wav/partNNN.wav` paths are reserved for generated files. Builds refuse aliases of the input ebook, source audio, output EPUB, or report at those paths before preparing audio. The generated `<output-name>-sidecars/` directory must also be separate from inputs and reports; previous `align.json` and `.vtt` files there are replaced on rerun. Chapter-derived VTT filenames are sanitized for safe local paths, while `align.json` retains original document hrefs.

</details>

<details>
<summary><strong>Advanced features: EPUB 2 upgrade, forced alignment, word-level SMIL, MLX, presets, remote audio, Python API, Docker, Calibre</strong></summary>

**EPUB 2 input (readalign 1.5.0+):** EPUB 2.0 and 2.0.1 ebooks are upgraded to EPUB 3.3 in memory before Media Overlays are added, without touching the input file or requiring Calibre first. The upgrader sets package version 3.0, adds `dcterms:modified`, converts `<meta name="cover">` to `properties="cover-image"`, migrates `opf:role` and `opf:file-as` to EPUB 3 refinements, synthesizes an XHTML5 Navigation Document from `toc.ncx` (or from spine titles and headings when NCX is missing) while keeping `toc.ncx` for legacy readers, and upgrades content documents to XHTML5 with UTF-8 entities and cleaned legacy markup. `readalign-report.json` records `source_epub_version` and `upgraded_from_epub2`. Pass `--no-upgrade-epub2` to refuse EPUB 2 inputs instead.

**Optional forced-alignment refinement (`--aligner qwen3` / `--refine`):**

- `--aligner qwen3` (Apache-2.0, commercial-safe): `pip install 'readalign[qwen3]'` runs `Qwen/Qwen3-ForcedAligner-0.6B` locally over bounded 40-second chunks.
- `--refine` / `--aligner mms` (CC BY-NC 4.0, non-commercial only): `pip install 'readalign[refine]'` runs torchaudio's `MMS_FA` CTC aligner. Never downloaded unless requested, and runs record the non-commercial notice in report warnings.

**Word-level Media Overlays (`--granularity word`):** Wraps individual words in nested `<span id="...-wN">` elements and emits word-level `<par>` timing nodes inside each sentence's `<seq>` using streaming SMIL serialization. Sidecars include karaoke timestamps in WebVTT and per-word rows in `align.json`.

**Multilingual support, MLX, and batched Whisper:** Non-English sentence splitting handles Spanish, French, German, Italian, and Portuguese abbreviations plus CJK, Arabic, and Devanagari punctuation. Install `pip install 'readalign[multilingual]'` for optional `num2words` digit normalization. On Apple Silicon with `pip install 'readalign[mlx]'`, `--asr-backend auto` selects MLX automatically (or force `--asr-backend mlx` / `--asr-backend faster-whisper`). Pass `--batch-size N` to run faster-whisper through `BatchedInferencePipeline` when supported.

**Highlight styling, accessibility metadata, and presets:**

- Default highlight CSS includes light and `@media (prefers-color-scheme: dark)` rules. Customize with `--highlight-color` or `--highlight-css path/to/custom.css`.
- `--accessibility-metadata` adds EPUB Accessibility 1.1 `schema:*` metadata entries.
- `--preset apple-books` applies Apple Books Read Aloud metadata, FXL `rendition:` prefix handling, and soft-blue highlight defaults. With `--audio-format auto`, incompatible Opus inputs are automatically transcoded to AAC `.m4a` so `check --a11y --preset apple-books` passes.
- Audit outputs with `readalign check --a11y --preset apple-books book.epub` (also works with `--json`).

**Subcommand details and ecosystem integrations:**

- **`readalign ui`**: local Studio Web Workbench (`--port`, default `8780`; `--no-open`; `--work-dir`) on `127.0.0.1` for drag-and-drop Build and Proof jobs, live doctor status badges, presets, advanced options (`audio_format`, `split_chapters`, `max_track_minutes`, `asr_backend`, `device`, `highlight_color`, `narrator`, `chapters`, `min_confidence`), sidecar downloads (`align.json` and `.vtt`), built-in `Check EPUB` and `Patch from align.json` tools (`POST /api/check`, `POST /api/patch`), and Range-capable proof playback.
- **`readalign doctor`**: checks Python, `ffmpeg`/`ffprobe`, CUDA/MLX/CPU acceleration, `faster-whisper`, optional extras, `epubcheck`, and transcript cache (`--json` for scripts).
- **`readalign view <proof.html>`**: serves an existing proof report over a Range-capable loopback HTTP server (`--port`, default `0` for a free port; `--no-open`) for clean audio seeking.
- **`readalign patch`**: rebuilds overlays from an existing `align.json` without re-running ASR: `readalign patch --epub book.epub --audio audio/ --align align.json` (`--out` defaults to `<epub-stem>-patched.epub`; accepts `--granularity`, `--audio-format`, `--highlight-color`, `--highlight-css`, `--accessibility-metadata`, `--preset`, `--skip-doc`, `--language`, and `--use-clip-times` when editing `clip_begin`/`clip_end` instead of `start`/`end`).
- **`readalign proof`**: writes the Editorial Studio Proofing & Read-Along Workbench (`proof.html`), `proof-report.json`, `pickups.md`, `pickups.csv`, and DAW markers (`--daw reaper|audition|protools`) into `--out-dir` (defaults to `<epub-stem>-proof` with positional shorthand `readalign proof book.epub audiobook.m4b`). Pass `--open` to serve immediately, or `--include-low-confidence` to include low-ASR-confidence guesses in pickup sheets and DAW markers (hidden from exports by default; always kept in `proof-report.json` and toggleable in `proof.html`). Includes global token-stream diffing, compound/hyphenation and heading-pause suppression, warm light/dark themes, Read-Along live view, clip/continuous transport, keyboard shortcuts, and client-side triage exports.
- **`readalign batch`**: discovers and builds pairs from `--library`, `--ebooks` + `--audiobooks`, or `--manifest` into `--out` with `--resume`/`--no-resume`, `--fail-fast`, and `--summary`, forwarding build flags (use bare `--proof-report` for per-book HTML reports).
- **`readalign watch`**: polls `--in` for settled EPUB + audio pairs (nested book folders, multi-book root stem pairs, and single root EPUB + direct root audio isolated from subfolders) and builds them into `--out` (`--poll`, `--settle`, `--once`, `--state`, `--max-retries` default `2`, `--retry-failed`, plus build flags; bare `--proof-report` only).
- **Document controls**: skip front/back matter with repeatable `--skip-doc PATTERN` (unmatched patterns warn), pin chapters to audio tracks or time windows with `--chapters map.json`, and extract text from fixed-layout EPUBs.
- **Python API**: import `BuildOptions`, `BuildResult`, `PatchOptions`, `ProofOptions`, `build_book`, `check_book`, `patch_book`, `proof_book`, `batch_build`, `diagnose_environment`, and `format_doctor_report` directly from `readalign`.
- **Docker watch folder**: `Dockerfile` and `docker-compose.yml` run `readalign watch` against `/in`, `/out`, and `/cache`.
- **Calibre plugin**: see `contrib/calibre-plugin/README.md` for installing the InterfaceAction plugin.

**Remote audio manifests (`--external-audio-base URL`):** Keep the EPUB lightweight by passing `--external-audio-base https://cdn.example.com/books/voyage/`. Audio tracks are declared as absolute remote URLs in the OPF manifest, omitted from the ZIP archive, and each overlay item declares `properties="remote-resources"` per EPUB 3.3. Offline and retail reading systems may block remote audio.

</details>

<details>
<summary><strong>Drift semantics, quality gates, and exit codes</strong></summary>

Drift is how far a sentence's start could be wrong, in seconds:

- A sentence anchored on its own narrated words has drift **0**. Its start is a recogniser word timestamp, accurate to a few tens of milliseconds.
- A sentence the narrator skipped or garbled past recognition is placed proportionally in the gap between its neighbours. Its drift is the width of that gap: the worst it can be out by.
- A sentence whose start had to be pushed forward to keep the overlay in order carries the distance it was pushed, flagging text matched to the wrong occurrence of itself.

`--drift-threshold` (default `2.5s`) gates the maximum, not the average. The EPUB is always written; exceeding the threshold changes the exit code to `3`.

$$\max_i \, \Delta_i \le \tau_{\text{drift}} \qquad \text{and} \qquad \frac{|T_{\text{matched}}|}{|T_{\text{book}}|} \ge \theta_{\text{match}}$$

For batch builds, `--min-token-match 0.9` requires at least 90% of the ebook's normalised tokens to match the narration (defaults to `0`, disabled). A failed gate exits `5` while keeping the EPUB, report, and enabled sidecars. The report's `token_match_gate` records the threshold and verdict using the unrounded match fraction. Unnarrated front matter and abridgements lower this score. Drift and epubcheck failures take precedence over this gate when more than one check fails.

| Code | Meaning |
| --- | --- |
| `0` | Success |
| `1` | Bad input, missing file, missing ffmpeg, nothing could be aligned |
| `2` | Input is DRM-protected |
| `3` | EPUB written, max drift exceeded `--drift-threshold` |
| `4` | EPUB written, epubcheck reported problems (only with `--verify`) |
| `5` | EPUB written, token match below `--min-token-match` |
| `130` | Interrupted |

Failures print one line, not a traceback.

</details>

<details>
<summary><strong>Reader support, compatibility evidence, and long-book troubleshooting</strong></summary>

Media Overlays are part of EPUB 3, but support is uneven. Text rendering, audio decoding, sentence highlighting, and saving the narration position are separate capabilities.

**Compatibility evidence (October 25, 2026).** Record of available evidence, **not a personally tested reader certification table**. Fixes merged upstream may not yet be in your installed version.

| Reader / platform | Evidence and limits |
| --- | --- |
| Calibre and Thorium, reporter's PC | A [Readest reporter](https://github.com/readest/readest/issues/6989) says their large narrated EPUB plays in both. Versions and complete seek/reopen behavior were not recorded. |
| Readest, web and desktop | [#7004](https://github.com/readest/readest/pull/7004) fixes loading a large stored audio entry without copying it all into memory. Upstream tested a 921 MB shared MP3, including an eight-hour seek. This is upstream testing, not a readalign reader test. |
| Readest, Android and iOS | [#7010](https://github.com/readest/readest/pull/7010) and [#7019](https://github.com/readest/readest/pull/7019) extend direct audio access to native players. Upstream tests are described in those PRs; they do not establish playback of every readalign book. |
| Readest, Linux app | The maintainer [reports no AAC decoder](https://github.com/readest/readest/issues/6989#issuecomment-6357568308). Try `--audio-format mp3`; updating for large-track fixes alone does not resolve that codec limitation. |
| Episteme, Android | An [independent readalign-output user](https://github.com/Aryan-Raj3112/episteme/issues/579) reports narration restarting at the beginning of a long section after reopening. The same book highlights sentences correctly on PC. No readalign-side fix is established. |
| Apple Books and other readers | Overlay support alone is not proof of long-track seeking or saved narration position. These behaviors have not been verified here. |
| Kindle | EPUB Media Overlays are not supported. |

**Long books and playback troubleshooting:**

1. Run `readalign check read-along.epub` and, if available, epubcheck. A clean result verifies package structure and clip bounds, not whether a specific reader plays or resumes correctly.
2. Check reader version and audio codec. MP3 output is an option for AAC/Opus decoder limitations.
3. For large books, use a reader containing large-track fixes. readalign stores prepared MP3/M4A/Opus entries without ZIP compression so readers can seek directly, and `--split-chapters auto` splits single-file audiobooks at embedded chapters or silences. If you already own chapter-sized files, pass their directory.
4. Test a later chapter, cross a chapter boundary, pause/resume, then close and reopen the book. Saving text position is separate from saving narration sentence and audio offset. Re-encoding to MP3 is not a guaranteed workaround for narration-position loss.
5. Compare the same EPUB in another overlay-capable reader before assuming generation is defective.

When reporting a problem, include readalign version, reader version, OS/device, audio format, approximate track duration/size, chapter and sentence, and whether startup, seeking, highlighting, or reopening fails. Include `readalign check` output and a short public-domain reproduction if possible. Inspect reports and sidecars before sharing because they can contain local paths and quoted book text. Do not upload copyrighted books or narration without permission.

Sample output is validated against `epubcheck 5.2.1`, and `readalign check` is validated against the reference Media Overlays title from [epubtest.org/test-books](https://epubtest.org/test-books).

</details>

<details>
<summary><strong>Limitations</strong></summary>

- **No DRM, ever.** An `.aax`, `.aa`, or `.acsm` file, or an EPUB containing `META-INF/encryption.xml`, exits `2` with `readalign does not handle DRM-protected files`. readalign will not strip protection and has no plans to.
- Output quality tracks recognition quality. Heavy accents, music beds, dramatised multi-voice productions, and poetry with long pauses lower the token match rate.
- Abridged recordings time the parts that are read and report the rest as untimed; they will never reach full coverage.
- Embedded audio makes the EPUB as large as the audiobook (Frankenstein at 64 kbps is 205 MB). Use `--external-audio-base <url>` for a lightweight remote manifest (reader support varies).
- Media overlays preserve all audio between the first aligned sentence's start and the last aligned sentence's end. Gaps between sentence timings play under the preceding sentence's highlight, including across chapters and audio files. A gap crossing files gets separate file-local clips, including intervening files with no matched words. Audio outside that aligned range remains excluded. Regenerate older EPUBs to apply this fix.
- The alignment report and WebVTT sidecars keep the original matched sentence times; only EPUB playback clips are extended. Overlay `media:duration` includes recovered audio. Overlapping sentence timings are joined at the next sentence's start instead of replaying audio. SMIL uses millisecond precision: collapsed boundaries do not create empty clips, and duration metadata sums the exact serialized file-local clips. Invalid or backward timestamps fail with an input error.
- `readalign check` warns about forward gaps and backward jumps between clips (warnings, not failures). It counts unique text targets as `sentences` and reports `clips` separately.
- Sentence splitting supports English, European abbreviations (Spanish, French, German, Italian, Portuguese), and CJK, Arabic, and Devanagari punctuation. Other scripts with distinct conventions (such as Thai) still align, though units may differ from native breaks.

</details>

<details>
<summary><strong>Development and distribution</strong></summary>

```bash
git clone https://github.com/Booyaka101/readalign
cd readalign
pip install -e '.[dev]'
python -m pytest tests -q
python -m ruff check .
```

The test suite needs neither a GPU nor network access; it builds its own EPUBs and synthesises word timings. A few cases need `ffmpeg` and skip without it, and one skips unless `READALIGN_MO_TESTBOOK` points at a copy of the epubtest.org Media Overlays book. Long-book packaging tests cover shared 16-hour timelines, separate-track clock resets, stored audio entries, and ZIP64 selection using a lowered size threshold (which does not substitute for a real multi-gigabyte book or reader playback test).

PyPI distribution: `python -m build` then `twine upload dist/*`, enabling `pip install readalign` and `uvx readalign`. Nothing else depends on a hosted service.

</details>

## Support and Licence

If `readalign` turns your audiobook and ebook into a clean read-along EPUB without manual timing work, consider [sponsoring on GitHub](https://github.com/sponsors/Booyaka101).

Dual-licensed under GNU AGPL-3.0-or-later ([LICENSE](LICENSE)) and a Commercial License.

Copyright (c) 2026 Christo Bosch (Booyaka101).

Previously published MIT releases remain available under MIT. Changes on `main` and future releases are licensed under AGPL-3.0-or-later unless covered by a commercial license.

For commercial licensing inquiries, contact `cbosch101@gmail.com`.

The bundled sample in `examples/aesop` is public domain: recording from LibriVox, text from Project Gutenberg. See `examples/aesop/README.md` for sources.
