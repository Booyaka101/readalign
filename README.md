# readalign

Turn an audiobook you own and the matching ebook you own into a single EPUB 3 with conformant
Media Overlays: the words highlight as the narrator reads them, in any reading system that
supports EPUB 3 read-aloud.

Everything runs on your machine. There is no account, no API key and no upload. The only network
access is the one-time download of the speech model.

## Easiest ways to start

1. **Browser Studio workbench** (drag and drop your EPUB and audiobook, live environment badges,
   presets, and built-in proof viewer):

   ```
   readalign ui
   ```

2. **One short command** (auto-detects the EPUB and audio in either order and writes
   `<epub-stem>-readalong.epub` in the current directory):

   ```
   readalign build book.epub audiobook.m4b
   ```

3. **Check your setup** (verifies Python, ffmpeg/ffprobe, GPU acceleration, optional extras, and
   epubcheck):

   ```
   readalign doctor
   ```

The explicit flag syntax (`readalign build --audio audiobook/ --epub book.epub --out read-along.epub`)
remains supported everywhere.

## What it produces

- **an EPUB 3.3 file** containing your ebook, the audio, one SMIL overlay per chapter, the
  `media-overlay` links, `media:duration` metadata and a highlight stylesheet. It passes
  epubcheck 5.2.1 with zero messages.
- **`readalign-report.json`** next to the output: coverage, drift, per-document statistics, which
  documents got no overlay and which regions never matched, each quoted with a short excerpt of
  the book's own words so a bad match is obvious without opening the JSON.
- **sidecars** (`<name>-sidecars/`): one WebVTT file per chapter and audio file, plus `align.json`
  with every sentence's id, clip times, confidence and text. A rerun clears the `.vtt` files and
  `align.json` it wrote last time, so nothing stale is left behind. Turn them off with
  `--no-sidecars`.

## Requirements

- Python 3.11 or newer
- **ffmpeg and ffprobe on `PATH`** (readalign shells out to them; it does not vendor a copy).
  Get them from <https://ffmpeg.org/download.html>.
- An NVIDIA GPU is optional. With one, a 7 hour book transcribes in about 12 minutes. On CPU the
  same book takes hours, so use a smaller `--model` there. If a GPU is present but its CUDA
  libraries will not load, readalign says so and carries on on the CPU.

## Install

```
pip install readalign
```

or, without installing anything permanently:

```
uvx readalign build --audio ... --epub ... --out ...
```

## Quick start

A public-domain pair is bundled in `examples/aesop`: two minutes of a LibriVox recording and the
matching Project Gutenberg text. From a checkout:

```
readalign build \
    --audio examples/aesop/aesop-section-37.mp3 \
    --epub examples/aesop/aesop-two-fables.epub \
    --out aligned.epub --model tiny.en --language en --device cpu
```

Two minutes of audio is not worth spinning up a GPU for, hence `--device cpu`. Real output
from that command, on a cold cache:

```
readalign 1.7.0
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

Run it again and the transcribing lines become `298 words from cache`.

The recording opens and closes with the LibriVox announcement, which has no counterpart in the
text. readalign trims it: the first overlay starts at 20.5 seconds.

To fetch the sample yourself, or a full-length pair to try:

```
python scripts/fetch_samples.py short    # rebuilds examples/aesop
python scripts/fetch_samples.py long     # Frankenstein, 7.5 hours over 25 files
```

## Checking the result

```
$ readalign check aligned.epub
checking D:\Repos\ideas\readalign\aligned.epub
  overlays       2
  sentences      18
  clip time      0.02 hours
  media:duration 0.02 hours declared
  result         ok
```

`check` walks the package document, opens every overlay, and verifies that each `text` element
points at a fragment that exists in a manifested content document, that each `audio` element
points at a manifested audio file, that `clipEnd` never runs past the real duration ffprobe
reports for that file, and that the declared `media:duration` values match the clips. It exits
non-zero if anything fails, and takes `--json` if you want to script it.

It is worth running the official validator too:

```
java -jar epubcheck.jar aligned.epub
```

Or let readalign do it: `--verify` runs epubcheck on the result right after writing it, prints
its verdict, records it in the report, and exits 4 if it found errors. It needs Java and the
epubcheck jar, which is why it is opt-in: pass the jar's path (`--verify C:/tools/epubcheck.jar`)
or leave the value off and readalign will look for one on `PATH`, in `EPUBCHECK_HOME` and in
`JAVA_HOME`.

## A full-length run

The 25-file LibriVox recording of *Frankenstein* (7 h 26 m) against the Standard Ebooks edition,
on an RTX 4090:

```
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

Twelve minutes of transcription, about ninety seconds for everything else. The result passes
epubcheck with no messages and `readalign check` reports the same 3250 sentences the build wrote.

That run exits 3, not 0, and the reason is worth understanding. The 8 documents with no overlay
are the title page, the imprint, Shelley's 1831 introduction, the preface, the dedication, the
epigraph, the colophon and the copyright page. The narrator reads none of them, so readalign
times none of them. The 153 untimed sentences are the same material. The max drift of 3.98s comes
from two sentences in the endnotes, which the narrator also never reads: one endnote matched a
phrase in the closing credits, so the endnote heading next to it got placed inside a 4 second
window instead of being left alone. Everything the narrator actually reads has a drift of zero.
`--drift-threshold 4` makes that run exit 0; the report tells you exactly which sentences moved
the number, so you can decide rather than guess.

## Drift, and what the number means

Drift is how far a sentence's start could be wrong, in seconds.

- A sentence anchored on its own narrated words has drift **0**. Its start is a word timestamp
  from the recogniser, accurate to a few tens of milliseconds.
- A sentence the narrator skipped, or garbled past recognition, is placed proportionally in the
  gap between its neighbours. Its drift is the width of that gap: the worst it can be out by.
- A sentence whose start had to be pushed forward to keep the overlay in order carries the
  distance it was pushed. That is the signal for text matched to the wrong occurrence of itself.

`--drift-threshold` (default 2.5s) is a gate on the maximum, not the average. The EPUB is always
written; exceeding the threshold only changes the exit code to 3 so a script can catch it.

For batch builds, `--min-token-match 0.9` also requires at least 90% of the ebook's normalised
tokens to match the narration. This optional gate defaults to 0 (disabled). A failed gate exits 5
but keeps the EPUB, report and enabled sidecars for inspection. The report's `token_match_gate`
records the threshold and verdict using the unrounded match fraction. Unnarrated front matter
and abridgements lower this score, so choose a threshold appropriate to your books. This is a
screening aid, not proof that every sentence is correctly timed. Drift and epubcheck failures
take precedence over this gate when more than one check fails.

## How it works

1. **ffprobe** reads every audio file. FLAC, WAV, ALAC and WMA are transcoded to AAC because
   EPUB 3 only takes MP3, MP4 audio and Opus; MP3, M4A/M4B and Opus are stream-copied, so no
   audio is re-encoded unless it has to be.
2. **faster-whisper** transcribes with word timestamps. Transcripts are cached per file, keyed by
   a streamed SHA-256 of the prepared audio, chapter boundaries and recogniser settings.
   A second run avoids transcription, but still prepares and hashes the audio. Older cache keys
   are invalidated once; malformed entries are ignored and rebuilt.
3. Both sides are normalised to comparable tokens: case folded, accents stripped, punctuation
   dropped, digits and roman numerals spelled out ("Chapter XVIII" and "chapter eighteen" become
   the same tokens).
4. **Alignment** pins the two streams together with n-grams that occur exactly once on each side,
   keeps the longest increasing chain of them, and runs a real diff only in the small regions
   between anchors. That is what lets a 20 hour book align in a few hundred megabytes rather than
   needing a 200k x 200k dynamic programming matrix.
5. The XHTML is rewritten so each sentence is wrapped in `<span id="ra-1-7">`. Existing ids are
   never touched, and sentence boundaries that fall inside `<em>` or `<a>` are split without
   changing a character of the text.
6. The overlay's `seq` elements mirror the document's own nesting. Footnotes, endnotes, page
   numbers, sidebars and annotations carry their `epub:type`, so a reading system that offers
   "skip footnotes" can, and tables, lists and figures nest the same way, so "escape this table"
   works from three levels in.
7. Overlays, manifest items and metadata go into the package document, and the archive is
   written mimetype-first and uncompressed as OCF requires.

## Options

```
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

Multiple files are ordered by natural sort, so `part2.mp3` comes before `part10.mp3`. A single
file covering the whole book is fine, and so is a chapter split over several files; readalign
works from a continuous timeline and does not assume one file per chapter.

By default (`--split-chapters auto`), a single-file audiobook with two or more embedded chapters
is split into one prepared track (`audio/partNNN.*`) per chapter, and any track or chapter longer
than `--max-track-minutes` (default 45; `0` disables duration cuts) is subdivided at silences.
Use `--split-chapters always` to force chapter splitting whenever two or more chapters exist, or
`--split-chapters never` to keep each input file as one track. Each emitted segment's real
container duration is probed so track offsets remain exact across packet boundaries, and
transcripts are cached per prepared segment.

For a reader that cannot decode AAC or Opus, select MP3 output:

The `--audio-format` option requires readalign 1.3.0 or later.

```
readalign build --audio book.m4b --epub book.epub --out read-along.epub --audio-format mp3
```

Existing MP3 sources are stream-copied. Other codecs are re-encoded with ffmpeg's `libmp3lame`
encoder at `--audio-bitrate` (default 96k). Re-encoding takes time and can reduce quality; it
does not change your source files. Timings are measured against the prepared MP3, not the
original AAC/Opus track. Changing the prepared audio also changes the transcript cache key,
so the first build in this mode may need to transcribe again. The report records the requested
`audio_format` and which source files were transcoded. This option does not fix reader resume
bugs; combine it with chapter splitting (enabled by default) when a reader struggles with a
single multi-hour track.

Use a dedicated `--work-dir`: its `audio/partNNN.mp3`, `.m4a`, `.opus` and
`wav/partNNN.wav` paths are reserved for generated files. Builds refuse aliases of the input
ebook, source audio, output EPUB or report at those paths before preparing audio. The generated
`<output-name>-sidecars/` directory must also be separate from your inputs and report; previous
`align.json` and `.vtt` files there are replaced on a rerun. Chapter-derived VTT filenames are
sanitized for safe local paths, while `align.json` retains the original document hrefs.

### EPUB 2 input

Since readalign 1.5.0, EPUB 2.0 and 2.0.1 ebooks are upgraded to EPUB 3.3 in memory before Media
Overlays are added, without touching your input file on disk or requiring Calibre first:

```
readalign build --audio audiobook.m4b --epub classic-epub2.epub --out read-along.epub
```

The upgrader updates the package document to version 3.0, adds `dcterms:modified`, converts
`<meta name="cover">` to `properties="cover-image"`, migrates `opf:role` and `opf:file-as` to
EPUB 3 refinements, synthesizes an XHTML5 Navigation Document from `toc.ncx` (or from spine titles
and headings when NCX is missing) while keeping `toc.ncx` for legacy readers, and upgrades XHTML
content documents to XHTML5 with UTF-8 entities and cleaned legacy markup. `readalign-report.json`
records `source_epub_version` and `upgraded_from_epub2`. Pass `--no-upgrade-epub2` if you want
builds to refuse EPUB 2 inputs instead.

### Optional forced-alignment refinement (`--aligner qwen3` / `--refine`)

Two opt-in forced-alignment backends can sharpen Whisper's sentence and word boundaries:

- **`--aligner qwen3` (Apache-2.0, commercial-safe):** install `pip install 'readalign[qwen3]'`
  to run `Qwen/Qwen3-ForcedAligner-0.6B` locally over bounded 40-second chunks.
- **`--refine` / `--aligner mms` (CC BY-NC 4.0, non-commercial only):** install
  `pip install 'readalign[refine]'` to run torchaudio's `MMS_FA` CTC aligner. It is never
  downloaded unless requested, and any run that uses it records the non-commercial notice in the
  report's warnings.

### Word-level Media Overlays (`--granularity word`)

By default (`--granularity sentence`), each sentence gets one `<span id="...">` and one SMIL
`<par>` node. Pass `--granularity word` to wrap individual words in nested `<span id="...-wN">`
elements and emit word-level `<par>` timing nodes inside each sentence's `<seq>` using streaming
SMIL serialization. Word-level sidecars include karaoke timestamps in WebVTT and per-word rows in
`align.json`.

### Multilingual support, MLX, and batched Whisper

- Non-English sentence splitting handles Spanish, French, German, Italian, and Portuguese
  abbreviations as well as CJK, Arabic, and Devanagari punctuation. Install
  `pip install 'readalign[multilingual]'` to enable optional `num2words` normalization for digits.
- On Apple Silicon with `mlx-whisper` installed (`pip install 'readalign[mlx]'`),
  `--asr-backend auto` selects MLX automatically (or force `--asr-backend mlx` /
  `--asr-backend faster-whisper`).
- Pass `--batch-size N` to run faster-whisper through `BatchedInferencePipeline` when supported.

### Highlight styling, accessibility metadata, and presets

- Default highlight CSS includes both light and `@media (prefers-color-scheme: dark)` rules.
  Customize it with `--highlight-color` or `--highlight-css path/to/custom.css`.
- `--accessibility-metadata` adds EPUB Accessibility 1.1 `schema:*` metadata entries.
- `--preset apple-books` applies Apple Books Read Aloud metadata, FXL `rendition:` prefix
  handling, and soft-blue highlight defaults. With `--audio-format auto`, incompatible Opus inputs
  are automatically transcoded to AAC `.m4a` so `check --a11y --preset apple-books` passes.
- Audit outputs with `readalign check --a11y --preset apple-books book.epub` (also works with
  `--json`).

### Subcommands and ecosystem integrations

- **`readalign ui`**: launch the local Studio Web Workbench (`--port`, default `8780`; `--no-open`;
  `--work-dir`) on `127.0.0.1` for drag-and-drop Build and Proof jobs, live doctor status badges,
  presets, and Range-capable proof playback.
- **`readalign doctor`**: check Python, `ffmpeg`/`ffprobe`, CUDA/MLX/CPU acceleration,
  `faster-whisper`, optional extras, `epubcheck`, and the transcript cache (`--json` for scripts).
- **`readalign view <proof.html>`**: serve an existing proof report over a Range-capable loopback
  HTTP server (`--port`, default `0` for a free port; `--no-open`) so audio seeking works cleanly
  in any browser.
- **`readalign patch`**: rebuild overlays from an existing `align.json` without re-running ASR:
  `readalign patch --epub book.epub --audio audio/ --align align.json` (`--out` defaults to
  `<epub-stem>-patched.epub`; accepts packaging flags including `--granularity`, `--audio-format`,
  `--highlight-color`, `--highlight-css`, `--accessibility-metadata`, `--preset`, plus `--skip-doc`,
  `--language`, and `--use-clip-times` when editing `clip_begin`/`clip_end` instead of
  `start`/`end`).
- **`readalign proof`**: open the Editorial Studio Proofing & Read-Along Workbench (`proof.html`)
  alongside `proof-report.json`, `pickups.md`, `pickups.csv`, and DAW markers
  (`--daw reaper|audition|protools`) in `--out-dir` (defaults to `<epub-stem>-proof` with
  positional shorthand `readalign proof book.epub audiobook.m4b`). Pass `--open` to serve and view
  `proof.html` immediately, or `--include-low-confidence` to include low-ASR-confidence guesses in
  pickup sheets and DAW markers (hidden from exports by default; always kept in
  `proof-report.json` and toggleable in `proof.html`). Features global token-stream diffing,
  compound/hyphenation suppression, heading pause suppression, warm light/dark themes, a Read-Along
  live view, clip/continuous playback transport, keyboard shortcuts, and client-side triage exports.
- **`readalign batch`**: discover and build pairs from `--library`, `--ebooks` + `--audiobooks`,
  or `--manifest` into `--out` with `--resume`/`--no-resume`, `--fail-fast`, and `--summary`,
  forwarding build flags (use bare `--proof-report` for per-book HTML reports).
- **`readalign watch`**: poll `--in` for settled EPUB + audio pairs (including nested folders) and
  build them into `--out` (`--poll`, `--settle`, `--once`, `--state`, plus build flags; bare
  `--proof-report` only).
- **Document controls**: skip front/back matter with repeatable `--skip-doc PATTERN` (unmatched
  patterns are reported as warnings), pin chapters to audio tracks or time windows with
  `--chapters map.json`, and extract text from fixed-layout EPUBs.
- **Python API**: import `BuildOptions`, `BuildResult`, `PatchOptions`, `ProofOptions`,
  `build_book`, `check_book`, `patch_book`, `proof_book`, `batch_build`, `diagnose_environment`,
  and `format_doctor_report` directly from `readalign`.
- **Docker watch folder**: `Dockerfile` and `docker-compose.yml` run `readalign watch` against
  `/in`, `/out`, and `/cache`.
- **Calibre plugin**: see `contrib/calibre-plugin/README.md` for installing the InterfaceAction
  plugin.

### Remote audio manifests (`--external-audio-base URL`)

By default, readalign embeds prepared audio inside the EPUB so it works completely offline. Pass
`--external-audio-base https://cdn.example.com/books/voyage/` to keep the EPUB lightweight: audio
tracks are declared in the OPF manifest as absolute remote URLs, omitted from the ZIP archive, and
each overlay item declares `properties="remote-resources"` per EPUB 3.3. Note that offline and
retail reading systems may block remote audio.

## Limitations

- **No DRM, ever.** An `.aax`, `.aa` or `.acsm` file, or an EPUB with an `META-INF/encryption.xml`,
  exits 2 with `readalign does not handle DRM-protected files`. readalign will not strip
  protection and has no plans to.
- Output is only as good as the recognition. Heavy accents, music beds, dramatised multi-voice
  productions and poetry read with long pauses all lower the token match rate; watch that number
  in the report.
- Abridged recordings work, in the sense that the parts that are read get timed and the rest is
  reported as untimed. They will never reach full coverage.
- By default, audio is embedded in the EPUB, so the file is as large as the audiobook.
  Frankenstein at 64 kbps is 205 MB. Pass `--external-audio-base <url>` to emit a lightweight
  EPUB 3 remote audio manifest instead (reader support for remote audio varies).
- Media overlays preserve all audio between the first aligned sentence's start and the last
  aligned sentence's end. Gaps between sentence timings play under the preceding sentence's
  highlight, including across chapters and audio files. A gap that crosses files gets separate
  file-local clips; even an intervening file with no matched words is included. Audio outside
  that aligned range remains excluded, so an ebook excerpt does not play unrelated opening or
  closing narration. Regenerate existing EPUBs to apply this fix.
- The alignment report and WebVTT sidecars keep the original matched sentence times; only the
  EPUB playback clips are extended. Overlay `media:duration` includes the recovered audio.
  Overlapping sentence timings are joined at the next sentence's start instead of replaying
  audio. SMIL uses millisecond precision: collapsed boundaries do not create empty clips, and
  duration metadata sums the exact serialized file-local clips. Invalid or backward alignment
  timestamps fail with an input error rather than silently dropping audio.
- `readalign check` warns about forward gaps and backward jumps between clips, including chapter
  transitions in the same audio file. These are warnings, not failures, because third-party
  books may intentionally omit or replay audio. It counts unique text targets as `sentences`
  and reports `clips` separately; one text target can have several file-local playback clips.
- Sentence splitting supports English, European abbreviations (Spanish, French, German, Italian,
  and Portuguese), and CJK, Arabic, and Devanagari punctuation. Other scripts with distinct
  boundary conventions (such as Thai) still align, though units may differ from native breaks.

## Reader support

Media Overlays are part of EPUB 3, but support is uneven. Text rendering, audio decoding,
sentence highlighting and saving the narration position are separate capabilities. A silent
book can mean an unsupported codec or a reader bug, not just missing overlay support.

### Compatibility evidence (October 25, 2026)

This is a record of available evidence, **not a personally tested reader certification table**.
Reader fixes merged upstream may not yet be in the version you have installed.

| Reader / platform | Evidence and limits |
| --- | --- |
| Calibre and Thorium, reporter's PC | A [Readest reporter](https://github.com/readest/readest/issues/6989) says their large narrated EPUB plays in both. Versions and complete seek/reopen behavior were not recorded. |
| Readest, web and desktop | [#7004](https://github.com/readest/readest/pull/7004) fixes loading a large stored audio entry without copying it all into memory. Upstream tested a 921 MB shared MP3, including an eight-hour seek. This is upstream testing, not a readalign reader test. |
| Readest, Android and iOS | [#7010](https://github.com/readest/readest/pull/7010) and [#7019](https://github.com/readest/readest/pull/7019) extend direct audio access to native players. Upstream tests are described in those PRs; they do not establish playback of every readalign book. |
| Readest, Linux app | The maintainer [reports no AAC decoder](https://github.com/readest/readest/issues/6989#issuecomment-6357568308). Try `--audio-format mp3`; updating for large-track fixes alone does not resolve that codec limitation. |
| Episteme, Android | An [independent readalign-output user](https://github.com/Aryan-Raj3112/episteme/issues/579) reports narration restarting at the beginning of a long section after reopening. The same book highlights sentences correctly on PC. No readalign-side fix is established. |
| Apple Books and other readers | Overlay support alone is not proof of long-track seeking or saved narration position. These behaviors have not been verified here. |
| Kindle | EPUB Media Overlays are not supported. |

### Long books and playback troubleshooting

1. Run `readalign check read-along.epub` and, if available, epubcheck. A clean result checks
   package structure and clip bounds, not whether a specific reader plays or resumes correctly.
2. Check the reader version and audio codec. MP3 output is an option for AAC/Opus decoder
   limitations; an EPUB can be valid while a reader cannot decode its narration.
3. For large books, use a reader version containing its large-track fixes. readalign stores
   prepared MP3/M4A/Opus entries without ZIP compression so readers can seek directly, and
   `--split-chapters auto` (the default) splits single-file audiobooks at embedded chapters or
   silence boundaries so readers do not have to load one multi-hour track at once. If you already
   own chapter-sized narration files, pass their directory; they are naturally sorted.
4. Test a later chapter, cross a chapter boundary, pause/resume, then close and reopen the book.
   Saving the text position is not the same as saving the narration sentence and audio offset.
   Re-encoding to MP3 is not a guaranteed workaround for narration-position loss.
5. Compare the same EPUB in another overlay-capable reader. If only one reader fails, include
   that comparison when reporting it rather than assuming the EPUB generation is defective.

When reporting a problem, include readalign's version, reader version, OS/device, audio format,
approximate track duration/size, the chapter and sentence where it happens, and whether it is
startup, seeking, highlighting or reopening that fails. Include the output of `readalign check`
and a short public-domain reproduction if possible. Reports and sidecars can contain local paths
and quoted book text: inspect them before sharing. Do not upload a copyrighted book or narration
unless you have permission.

readalign's sample output is validated against epubcheck 5.2.1, and `readalign check` is validated
against the reference Media Overlays title from the EPUB test suite at
<https://epubtest.org/test-books>.

## Exit codes

| code | meaning |
| ---- | ------- |
| 0 | success |
| 1 | bad input, missing file, missing ffmpeg, nothing could be aligned |
| 2 | the input is DRM-protected |
| 3 | the EPUB was written but max drift exceeded `--drift-threshold` |
| 4 | the EPUB was written but epubcheck reported problems (only with `--verify`) |
| 5 | the EPUB was written but token match was below `--min-token-match` |
| 130 | interrupted |

Failures print one line, not a traceback.

## Development

```
git clone https://github.com/Booyaka101/readalign
cd readalign
pip install -e '.[dev]'
python -m pytest tests -q
python -m ruff check .
```

The suite needs neither a GPU nor network access; it builds its own
EPUBs and synthesises word timings. A few cases need ffmpeg and skip without it, and one is
skipped unless `READALIGN_MO_TESTBOOK` points at a copy of the epubtest.org Media Overlays book.
Long-book packaging tests cover shared 16-hour timelines, separate-track clock resets, stored
audio entries and ZIP64 selection using a lowered size threshold. Synthetic timings and a lowered
threshold do not substitute for a real multi-gigabyte book or reader playback test.

## Distribution

The first distribution step is PyPI: `python -m build` then `twine upload dist/*`, which makes
`pip install readalign` and `uvx readalign` work for everyone. Nothing else in the project depends
on a hosted service.

## Support

If `readalign` turns your audiobook and ebook into a clean read-along EPUB without manual timing work, consider [sponsoring on GitHub](https://github.com/sponsors/Booyaka101).

## Licence

MIT. See [LICENSE](LICENSE).

The bundled sample in `examples/aesop` is public domain: the recording from LibriVox, the text
from Project Gutenberg. See `examples/aesop/README.md` for the sources.
