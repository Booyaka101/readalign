# Changelog

## 1.8.1 - 2027-01-02

- Changed: upgraded the proofing report (`proof.html`) and Studio Web Workbench (`readalign ui`)
  to the Booyaka Instrument v3 design system (Pure Paper light, Crisp Obsidian dark, Signal
  Terracotta accent, `--surface-2` elevation, translucent hairline borders, `color-scheme`
  metadata, and zero CDN requests).
- Changed: added `:focus-visible` outlines, custom SVG select chevrons across all `<select>`
  controls, flat neutral disabled button styling (`opacity: 1`), a coverage mini-meter in
  `proof.html`, and `--on-accent` text contrast on active Read-Along words in dark mode.
- New: added a `?` keyboard shortcuts popover in Studio (`Ctrl+Enter`, `?`, `Esc`) matching the
  proofing report.

## 1.8.0 - 2027-01-01

- Fixed: Studio (`readalign ui`) preserves `min_confidence` (default `0.75`) when
  `include_low_confidence` is enabled instead of overwriting it to `0.0`, so low-ASR-confidence
  items remain tagged in `proof.html` and `pickups.md` while included in exports.
- Fixed: `analyze_narration()` now accepts `granularity` (default `"word"`) and forwards it to
  `_collect_readalong_sentences()`, so `readalign proof` emits word-level `row["w"]` Read-Along
  highlight triples in `proof-report.json` and `proof.html` when word timings exist.
- Fixed: `readalign doctor` treats ASR as ready when either `faster-whisper` or `mlx-whisper` is
  installed, avoiding false `ok: false` reports and missing-`faster-whisper` warnings on Apple
  Silicon setups running MLX (non-Apple-Silicon hosts without `faster-whisper` still warn).
- Fixed: `_run_windowed_track()` keeps `settings.language` immutable across multi-window and
  multi-track runs using a local `effective_language` variable and `on_language` callback. MLX
  cache keys now normalize ignored `vad` and `beam_size` settings to `None` so toggling those
  flags does not cause spurious cache misses, and `transcribe_tracks()` logs a single notice when
  `--no-vad` or a non-default `--beam-size` is passed with MLX.
- Fixed: `readalign watch` pairs a single root-level `.epub` with direct root audio files
  (scoping `_files_for_target` strictly to direct root files so unrelated per-book subfolders
  under `--in` are never pulled into its fingerprint or audio target) while keeping stem pairing
  when multiple root EPUBs exist. Failed builds now track `failure_count` and support bounded
  retries via `--max-retries` (default `2`) plus `--retry-failed` to retry exhausted pairs.
- New: Studio (`readalign ui`) exposes `audio_format`, `split_chapters`, `max_track_minutes`,
  `asr_backend`, `device`, `highlight_color`, `narrator`, `chapters`, and `min_confidence` in
  `03 / ADVANCED`, surfaces generated `<stem>-readalong-sidecars/` files (`align.json` and `.vtt`)
  in build artifacts with a collapsible sidecars strip, and adds CSRF-protected `POST /api/check`
  and `POST /api/patch` endpoints alongside the `04 / CHECK & PATCH` rail tools.

## 1.7.0 - 2026-12-22

- New: built-in pure-NumPy acoustic speech-onset snapping (`readalign.audio.compute_rms_envelope`
  and `readalign.asr._snap_track_words_to_rms`), snapping track-local word boundaries to real
  speech onsets and offsets, splitting internal silence gaps, and tightening dead leading/trailing
  silence without requiring optional Torch forced-alignment downloads.
- New: multilingual sentence splitting and text normalization (`readalign.sentences`,
  `readalign.textnorm`), with CJK terminators and closing quotes, Arabic and Devanagari danda
  punctuation, common European abbreviations, CJK character/script tokenization and word-level SMIL
  spans, and optional `readalign[multilingual]` (`num2words`) number expansion without forcing
  English expansion on non-English books. Language plumbing flows through `load_epub`, `align`,
  and `proof`.
- New: Apple Silicon MLX Whisper backend behind the optional `readalign[mlx]` extra
  (`--asr-backend {auto,faster-whisper,mlx}`) and batched `faster-whisper` inference
  (`--batch-size`), recorded in transcript cache keys and the JSON report (`asr_backend`,
  `batch_size`). When `--no-vad` is combined with `--batch-size > 1`, inference falls back to
  `batch_size=1` with a warning.
- New: word-level sidecars for `--granularity word` (`align.json` per-word timings and karaoke
  WebVTT cue timestamps), dark-mode-safe default highlight CSS with validated `--highlight-color`
  and `--highlight-css` overrides, EPUB Accessibility 1.1 metadata (`--accessibility-metadata`),
  the `--preset apple-books` preset, and `check --a11y --preset apple-books` auditing.
- New: repeatable `--skip-doc` exclusions, fixed-layout (FXL) XHTML text extraction, `--chapters`
  JSON chapter map pinning (validated up front before audio preparation or ASR), `--audio-format aac`
  (automatic AAC `.m4a` transcoding for Opus inputs under `--preset apple-books`), and
  `readalign patch` to rebuild overlays from an edited `align.json` without re-running Whisper
  (supporting `--skip-doc`, `--language`, and `--use-clip-times` with word-level rescaling and
  track-boundary re-resolution). Shared work-directory collision guards live in
  `readalign.fs.reserve_work_paths`.
- New: Editorial Studio Proofing & Read-Along Workbench (`build --proof-report` and
  `readalign proof`) emitting `proof.html`, `proof-report.json`, `pickups.md`, `pickups.csv`, and
  DAW markers for Reaper, Audition, and Pro Tools (`--daw`, `--long-pause-seconds`). Features
  global token-stream alignment, compound/hyphenation suppression, ASR confidence flagging,
  consistent `source_offset` timing, light/dark themes, live 60fps word-by-word Read-Along
  highlighting with snappy 60ms word hold, sticky DAW transport bar (clip/continuous modes),
  keyboard shortcuts, and client-side triage exports.
- New: `readalign ui` flush split-pane Studio Workbench (local loopback server with drag-and-drop
  EPUB + audiobook uploads, live doctor diagnostics, human presets, sync precision selector for
  built-in acoustic onset snap / `qwen3` / `mms`, coverage and skip metrics, embedded 60fps
  word-by-word Read-Along preview, and HTTP 206 Range-capable streaming playback),
  `readalign doctor` (`--json`) environment diagnostics for Python, `ffmpeg`/`ffprobe`,
  CUDA/MLX/CPU acceleration, optional extras, and `epubcheck`, and `readalign view <proof.html>`
  standalone Range-capable report server.
- New: ergonomic CLI shorthand and smart defaults: `build` and `proof` accept positional EPUB and
  audio arguments in either order while keeping `--epub`/`--audio`/`--out`/`--out-dir` fully
  supported; `--out` defaults to `<epub-stem>-readalong.epub` (`build`) or
  `<epub-stem>-patched.epub` (`patch`), `--out-dir` defaults to `<epub-stem>-proof` (`proof`),
  and `--open` on `build` (enabling `--proof-report` automatically when unset) or `proof` serves
  and opens the report when finished.
- New: proofing noise-reduction and accuracy improvements: heading sentences (`h1`-`h6`) are
  tracked on `Sentence.is_heading` and suppress false `long_pause` flags; low-ASR-confidence
  guesses are filtered out of `pickups.md`, `pickups.csv`, and DAW markers by default with a
  transparent count in `pickups.md` (opt back in with `proof --include-low-confidence` or
  `ProofOptions.include_low_confidence=True`, or toggle in `proof.html` where `Hide low-ASR noise`
  is checked by default when low-ASR items exist).
- New: expanded public Python API (`BuildOptions`, `BuildResult`, `PatchOptions`, `ProofOptions`,
  `build_book`, `check_book`, `patch_book`, `proof_book`, `batch_build`, `diagnose_environment`,
  `format_doctor_report`), `readalign batch` (library, paired folders, CSV/JSON manifests,
  `--resume`), `readalign watch`, `Dockerfile` / `docker-compose.yml` (with optional
  `INSTALL_CUDA=1` build arg), and an optional Calibre plugin under `contrib/calibre-plugin/`
  (never writes outputs inside Calibre's library).
- Fixed: Windows CUDA cuDNN DLL conflict between `ctranslate2` and `torch` when running `MMS_FA`
  or `qwen3` forced-alignment refinement after ASR (`_safe_torch_inference_context` disables
  cuDNN during torch CUDA inference when `ctranslate2` is already loaded).
- Fixed: `batch --library` pairs flat directories containing multiple books by stem via shared
  `pair_stem_files` instead of merging all audio files into the first book, and `batch --summary`
  defaults to `<--out>/batch-summary.json` (including 0-job runs).
- Fixed: local `proof.html` audio players point to real source audio via relative POSIX paths
  (with `file:` fallback across drives), apply `source_offset` for split-track seeking, preload
  metadata (`preload="metadata"`), and defer `currentTime` seeks until `loadedmetadata` fires (with
  rapid-click cancellation) while blocking untrusted URI schemes.
- Fixed: `patch_epub` reserves explicit `--work-dir` paths via `fs.reserve_work_paths` to
  prevent overwriting input audio, ebooks, or `align.json`; `batch` and `watch` reject explicit
  `--proof-report PATH` values to avoid overwriting one shared HTML file across multiple books
  (bare `--proof-report` writes per-book reports).
- Fixed: unmatched `--skip-doc` patterns, skipped documents in `proof-report.json` extras, and
  alignment warnings (such as out-of-order chapter maps) surface in reports.

## 1.6.0 - 2026-12-20

- New: `--aligner qwen3` forced-alignment backend in `readalign.refine` supporting Apache-2.0
  `Qwen/Qwen3-ForcedAligner-0.6B` behind the optional `readalign[qwen3]` extra, providing a
  commercial-safe alternative to the `CC BY-NC 4.0` `MMS_FA` backend while preserving the existing
  `refine()` interface and `--refine` defaults.
- New: `--granularity word` option in `readalign.smil` and `readalign.package` wrapping readable
  words in nested `<span id="...-wN">` elements and emitting word-level SMIL `<par>` timing nodes
  inside sentence `<seq>` containers via streaming `lxml.etree.xmlfile` serialization so peak DOM
  memory stays bounded on long chapters. Default remains `--granularity sentence`.
- New: `--external-audio-base URL` option in `readalign.package` for lightweight EPUB 3 remote
  audio manifests with strict `http://`/`https://` URL validation, `properties="remote-resources"`
  on SMIL manifest items, and remote manifest validation in `readalign check`.

## 1.5.1 - 2026-12-20

- Fixed: EPUB 2 OPF upgrade now deduplicates unrefined `dcterms:modified` entries, ignores refined
  `dcterms:modified` when ensuring package-level modified metadata, migrates legacy
  `<dcterms:modified>` elements from the `dcterms` namespace, strips stray `name`/`content`
  attributes, and validates calendar UTC timestamps.
- Fixed: `unique-identifier` handling drops empty duplicate required `<dc:*>` elements, validates
  XML NCName syntax, preserves existing valid ids on `<dc:identifier>`, cleans up refinements
  targeting removed elements, avoids duplicating existing refinements, normalizes uppercase
  3-letter MARC relator codes, and matches `<meta name="cover">` against resolved relative or
  percent-encoded hrefs.
- Fixed: `toc.ncx` parsing now applies encoding fallbacks, DOCTYPE stripping, and HTML named-entity
  resolution; `<guide>` references are validated against manifested content documents and dangling
  fragments are stripped; empty or invalid `spine/@toc` attributes are removed even when a
  Navigation Document already exists.
- Fixed: XHTML5 upgrade preserves per-document `xml:lang`/`lang` attributes, strips additional
  obsolete HTML4 attributes (`head@profile`, `meta@scheme`, non-HTML5 `<meta http-equiv>`, and
  legacy form/object/list attributes), cleans empty or whitespace-containing `id` attributes,
  handles leading UTF-8 BOMs cleanly, detects `<form>` for `properties="scripted"`, and ensures
  `<body>` exists.
- Fixed: moved the `EPUB 2 input` section in `README.md` so it no longer splits the
  `--audio-format mp3` documentation.

## 1.5.0 - 2026-12-20

- New: automatic in-memory EPUB 2.0/2.0.1 to EPUB 3.3 upgrade during `readalign build`, so classic
  EPUB 2 ebooks work directly without an external Calibre conversion step and without modifying the
  source file on disk.
- New: `readalign.upgrade.upgrade_epub2_in_memory()` upgrades the OPF package to `version="3.0"`,
  ensures required Dublin Core metadata and `dcterms:modified`, converts `<meta name="cover">` to
  `properties="cover-image"`, migrates `opf:role` and `opf:file-as` to EPUB 3 refinements while
  stripping legacy `opf:*` attributes and broken `<guide>` references, synthesizes an XHTML5
  Navigation Document from `toc.ncx` (or spine `<title>` / headings when NCX is missing or empty)
  while keeping `toc.ncx` in the manifest, and upgrades XHTML content documents to XHTML5 with
  UTF-8 entities, `<meta charset="utf-8"/>`, unique `id` migration from `<a name>`, and legacy tag
  cleanup without altering visible text tokens.
- New: `--no-upgrade-epub2` flag on `readalign build` restores strict EPUB 2 refusal on demand.
  `EpubPackage` and `readalign-report.json` now record `source_epub_version` and
  `upgraded_from_epub2`, and the CLI prints a concise one-line status when upgrading in memory.

## 1.4.0 - 2026-12-09

- New: `--split-chapters {auto,always,never}` (default `auto`) and `--max-track-minutes N`
  (default `45`, `0` disables duration splitting when chapters are absent) split monolithic
  audiobooks into per-chapter or silence-bounded EPUB audio segments (`audio/partNNN.*`).
- Fixed: `prepare_tracks()` probes each emitted segment's actual container duration so
  cumulative track offsets match real packet-aligned durations for SMIL continuity and
  `readalign check`, while stripping stale container chapters (`-map_chapters -1`) on split
  pieces.
- Fixed: `--work-dir` collision checks reserve paths across all planned split tracks before
  writing audio or WAV files, `--dry-run` prints the split track plan, and the JSON report
  records `split_chapters`, `source_files`, and `prepared_tracks`.

## 1.3.3 - 2026-12-05

- Fixed: consecutive aligned sentences clustered within 50ms of a track's end could step
  backwards during monotonic clamping and fail SMIL clip validation. `enforce_monotonic` now
  preserves non-decreasing starts and is shared with `--refine`, removing a separate boundary
  repair path that could produce zero-length or out-of-track spans.
- Fixed: word normalisation now splits on em-dashes, en-dashes, horizontal bars, ASCII
  double-dashes and slashes, and strips underscores, so phrases like `dark—the`, `1890–1910`
  and `and/or` match spoken words while keeping compound hyphens (`To-morrow`) and apostrophes
  intact.
- Fixed: ASR word timestamps and probabilities are clamped to finite valid bounds before
  writing the transcript cache so edge-case model outputs never poison cached entries.
- Fixed: `--verify` now counts `FATAL(` lines alongside `ERROR(` in epubcheck output.
- Fixed: the sidecar directory CLI test resolves the bundled Aesop sample relative to the test
  file instead of the working directory.

## 1.3.2 - 2026-10-25

- Maintenance: Linux CI installs ffmpeg without optional recommended packages. Package
  downloads, dependency installation and CI jobs now have bounded timeouts so a slow
  package mirror cannot leave release verification waiting indefinitely.
- No application behavior changes from 1.3.1.

## 1.3.1 - 2026-10-25

- Fixed: SMIL playback no longer skips audio between consecutive aligned sentences, including
  chapter boundaries and gaps spanning audio files. Gaps play with the preceding sentence's
  highlight; file-local clip bounds and overlay duration metadata include the recovered audio.
  Alignment reports and WebVTT timestamps remain unchanged. Audio outside the first-to-last
  aligned range stays excluded to preserve excerpt behavior. Regenerate existing EPUBs to apply.
- Fixed: overlapping sentence timings no longer replay audio. Millisecond-collapsed clips are
  omitted and duration metadata uses the exact serialized file-local clocks. Invalid, nonfinite
  or backward timing data and inconsistent track timelines fail with readable input errors.
- Enhanced: `check` warns about forward gaps and backward jumps across clips and chapter
  boundaries without rejecting intentional third-party discontinuities. It counts unique text
  targets separately from audio clips, so splitting a sentence across files does not inflate
  the reported sentence count.

## 1.3.0 - 2026-10-25

- Fixed: work-directory audio/WAV paths cannot overwrite the input ebook, output EPUB or
  report. Inputs must stay outside the generated sidecar directory when sidecars are enabled.
- Fixed: chapter-derived subtitle names cannot escape the sidecar directory through Windows
  separators or use reserved device names. Sanitized names still receive collision handling.
- Added a real surround-AAC to stereo-MP3 regression checking retained chapter marks and
  unchanged source bytes.
- New: `--audio-format mp3` stream-copies existing MP3 sources and transcodes other codecs
  to MP3 for readers with AAC/Opus decoder limitations. The default `auto` retains the existing
  behavior. Timing uses the prepared audio and the report records the selected format.
- Fixed: streamed audiobook entries now declare their size before ZIP writing so large files
  select ZIP64 headers instead of failing at the end of the write. Small entries retain their
  existing archive format.
- Added long-book packaging regressions and evidence-linked reader guidance distinguishing
  codec support, large-track loading, sentence highlighting and narration-position restoration.

## 1.2.0 - 2026-10-22

- New: `--report PATH` selects a separate JSON report for each batch build, with guards
  against overwriting input audio, the input/output EPUB or generated sidecars.
- Fixed: colliding overlay names and URL-special characters in EPUB resource paths.
  Generated audio and CSS also avoid overwriting unrelated existing resources.
- Fixed: transcript cache identity now hashes prepared audio bytes and includes chapter
  boundaries and the effective language. Malformed cached words are ignored instead of crashing.
- Fixed: EPUB, report and cache writes replace their destinations only after a complete write.
- Fixed: work-directory audio aliases, invalid durations, chapter marks and beam sizes are
  rejected; missing epubcheck paths fail before transcription.
- Fixed: `check` rejects unmanifested audio, overlays pointing outside their associated document,
  empty overlays, duplicate manifest ids and mismatched durations. Corrupt archives produce
  readable errors; audio-probe scratch filenames never come from archive member names.
- New: `--min-token-match FRACTION` optionally gates builds on the fraction of book tokens
  matched to narration. Values range from 0 to 1; the default 0 preserves existing behaviour.
  A failed gate exits 5 after writing the EPUB, report and enabled sidecars. Its threshold and
  verdict are recorded under `token_match_gate`; drift and epubcheck failures retain precedence.
- Fixed: chapters with identical basenames in different EPUB directories could overwrite each
  other's WebVTT sidecars. Colliding names now gain a numeric suffix, including case-only
  collisions on Windows, without changing filenames for non-colliding exports.
- Fixed: the ebook overwrite guard now recognises symbolic links, hard links and path aliases.
- Fixed: non-finite drift thresholds such as NaN and infinity are rejected before processing.

## 1.1.0 - 2026-10-04

- New: `--verify [JAR]` runs epubcheck on the result right after the build, prints its verdict,
  records it under `verify` in the report, and exits 4 when it finds errors. epubcheck needs
  Java, so the flag is opt-in: with a path it uses that jar, without one it searches `PATH`,
  `EPUBCHECK_HOME` and `JAVA_HOME`.
- New: every unaligned region in the report carries an `excerpt` quoting the book's own words,
  so a stretch that never matched the narration is recognisable without a token diff.
- Fixed: `--audio` accepted a glob in the documentation but not in the code, so a pattern like
  `book-*.mp3` failed with "audio not found" on Windows (and anywhere the shell was not asked
  to expand it). Patterns are now expanded by readalign itself, in natural order, with the same
  DRM refusal as a directory.
- Fixed: `readalign check` raised a raw traceback on input that was a valid zip but broken XML:
  an unparseable `META-INF/container.xml` or package document is now one line and exit 1, and
  an unparseable overlay or content document is reported as a finding like any other fault
  instead of crashing the walk.
- Fixed: rebuilding over an EPUB that already carried overlays kept the previous run's audio
  manifest item, so a re-run whose prepared audio changed name or format shipped the old file
  as dead weight (a full extra audiobook when the suffix drifted). A re-run now drops the
  previous audio and reuses the same manifest ids, the way it already did for overlays and the
  stylesheet.
- Fixed: manifest items added while writing an output were not registered in the package's
  manifest index, so two builds over one package could hand out the same item id twice.
- Fixed: the transcript cache key ignored `--beam-size` (and the window plan), so changing the
  beam silently served a transcript made with the old setting. Keys now cover every setting
  that changes the transcription, which invalidates caches written by 1.0.0 once.
- Fixed: a sentence ending in the word "no" never split from the next one ("He said no. She
  left."), because "no" sat in the abbreviation table. Numbered labels like "No. 5" still stay
  together: the digit after the period is not an uppercase word.
- Fixed: the warning for a failed cache write bypassed the `--quiet` log and printed straight
  to stderr; it now goes through the log like every other progress line.
- DRM refusals name the file they refused, which matters when a directory of audio contains
  one protected straggler.
- `readalign check` says "and N more" after its first twenty warnings, as it already did for
  errors, instead of truncating silently.

## 1.0.0 - 2026-09-18

First release.

- `readalign build` turns a DRM-free audiobook and the matching DRM-free EPUB into one EPUB 3
  with conformant Media Overlays: SMIL per content document, `media-overlay` on the manifest
  items, `media:duration` per overlay plus a total, active-class metadata and a highlight
  stylesheet. The overlay's `seq` elements mirror the document's nesting, so both skippability
  (footnotes, endnotes, page numbers, sidebars, annotations) and escapability (tables, lists,
  figures) work. The archive is written mimetype-first and uncompressed as OCF requires.
- `readalign check` validates the overlays in any EPUB: fragment ids resolve, audio is
  manifested, no `clipEnd` runs past the duration ffprobe reports, declared durations match the
  clips. `--json` for scripting.
- Transcription with faster-whisper, CUDA when available and CPU otherwise, word timestamps,
  and a per-file transcript cache keyed by content and settings. A GPU that reports itself
  present but cannot load its CUDA libraries falls back to the CPU with one warning line
  naming what to install, rather than a traceback.
- Anchored alignment: unique shared n-grams, longest increasing subsequence, diff only in the
  gaps. No global dynamic-programming matrix, and audio is streamed rather than buffered on the
  way both in and out, so a 7.5 hour book builds in about 130 MB of memory and opening the
  205 MB result costs 33 MB. Two runs of the same build produce byte-identical archives.
- Sidecars: one WebVTT per chapter and audio file, plus `align.json`. `readalign-report.json`
  records coverage, drift, per-document statistics and every region that did not match.
- Handles one file spanning several chapters, several files in one chapter, audio chapter counts
  that disagree with the spine, narrator front and back matter with no text counterpart, notes
  and page-break markers, existing ids, non-UTF8 XHTML, and clip ends past the real duration.
- DRM-protected input (`.aax`, `.aa`, `.acsm`, an encrypted EPUB) exits 2 and is never opened.
- Wrong input gets one line and an exit code, never a traceback: a missing file, an unzipped
  book passed as a directory, something that is not a zip, an EPUB 2 package, an empty audio
  directory, or a file ffprobe cannot read.
- Optional `readalign[refine]` extra adds a CTC forced-alignment pass behind `--refine`. The
  MMS-300m aligner it uses is CC BY-NC 4.0, so it is never downloaded by the default path.
