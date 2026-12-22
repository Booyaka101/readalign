"""Rewrite the package document and write the finished EPUB.

The OPF gains the audio and overlay manifest items, the ``media-overlay`` attribute on every
narrated content document, and the ``media:`` metadata EPUB 3.3 section 9.3.5 requires. The
archive is written mimetype-first, with that entry stored as OCF demands.
"""

from __future__ import annotations

import os
import posixpath
import re
import shutil
import zipfile
import zlib
from urllib.parse import quote, unquote, urlsplit

from lxml import etree

from .a11y import PRESETS, append_meta, apply_accessibility_metadata, apply_preset_metadata
from .align import TimedSentence
from .audio import AudioTrack
from .clock import format_clock
from .epub import (
    OPF_NS,
    EpubPackage,
    ManifestItem,
    free_id,
    free_resource_href,
    local_name,
)
from .errors import InputError
from .fs import atomic_output, ensure_directory, unique_filenames
from .members import Member, MemberReader, SourceFile
from .smil import (
    GRANULARITIES,
    annotate_word_spans,
    build_smil,
    continuous_clips,
    is_remote_url,
    overlay_duration,
    relative_href,
)

AUDIO_DIR = "audio"
OVERLAY_DIR = "media-overlays"

ACTIVE_CLASS = "-epub-media-overlay-active"
PLAYBACK_ACTIVE_CLASS = "-epub-media-overlay-playback-active"

DEFAULT_LIGHT_HIGHLIGHT = "rgba(255, 224, 96, 0.45)"
DEFAULT_DARK_HIGHLIGHT = "rgba(96, 165, 250, 0.32)"


def _render_highlight_css(light_bg: str, dark_bg: str | None = None) -> str:
    resolved_dark = light_bg if dark_bg is None else dark_bg
    return (
        f".{ACTIVE_CLASS} {{\n"
        f"\tbackground-color: {light_bg};\n"
        f"\tcolor: inherit;\n"
        f"}}\n"
        f"@media (prefers-color-scheme: dark) {{\n"
        f"\t.{ACTIVE_CLASS} {{\n"
        f"\t\tbackground-color: {resolved_dark};\n"
        f"\t\tcolor: inherit;\n"
        f"\t}}\n"
        f"}}\n"
    )


#: Default highlight stylesheet using semi-transparent fills that inherit reader text color.
ACTIVE_CLASS_CSS = _render_highlight_css(DEFAULT_LIGHT_HIGHLIGHT, DEFAULT_DARK_HIGHLIGHT)

_SAFE_COLOR_RE = re.compile(
    r"^(?:#(?:[0-9a-fA-F]{3,4}|[0-9a-fA-F]{6}|[0-9a-fA-F]{8})"
    r"|[a-zA-Z]{3,32}"
    r"|(?:rgb|rgba|hsl|hsla|oklch|oklab)\([0-9.,%\s/\-+]{1,80}\))$"
)
_UNSAFE_CSS_RE = re.compile(
    r"</style|<script|\x00|@import\b|(?<![A-Za-z0-9-])url\s*\(|(?<![A-Za-z0-9-])expression\s*\(",
    re.IGNORECASE,
)


def _has_balanced_braces(css: str) -> bool:
    """Return True when CSS braces, comments, and quoted strings are balanced."""
    depth = 0
    quote: str | None = None
    in_comment = False
    index = 0
    length = len(css)
    while index < length:
        ch = css[index]
        nxt = css[index + 1] if index + 1 < length else ""
        if in_comment:
            if ch == "*" and nxt == "/":
                in_comment = False
                index += 2
                continue
        elif quote is not None:
            if ch == "\\":
                index += 2
                continue
            if ch == quote:
                quote = None
        else:
            if ch == "/" and nxt == "*":
                in_comment = True
                index += 2
                continue
            if ch in ("'", '"'):
                quote = ch
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth < 0:
                    return False
        index += 1
    return depth == 0 and not in_comment and quote is None


def _validate_css_color(color: str) -> str:
    cleaned = color.strip()
    if not cleaned or not _SAFE_COLOR_RE.fullmatch(cleaned):
        raise InputError(f"invalid CSS highlight color: {color!r}")
    return cleaned


def build_highlight_css(
    color: str | None = None,
    custom_css: str | None = None,
    *,
    dark_color: str | None = None,
) -> str:
    """Build the injected media-overlay stylesheet with safe color and CSS validation."""
    if color is not None:
        safe_light = _validate_css_color(color)
        safe_dark = _validate_css_color(dark_color) if dark_color is not None else safe_light
        base = _render_highlight_css(safe_light, safe_dark)
    else:
        base = ACTIVE_CLASS_CSS

    if custom_css is None:
        return base
    if _UNSAFE_CSS_RE.search(custom_css):
        raise InputError(
            "custom highlight CSS contains forbidden markup, directives, or null bytes"
        )
    if not _has_balanced_braces(custom_css):
        raise InputError("custom highlight CSS has unbalanced braces, strings, or comments")
    stripped = custom_css.strip()
    if not stripped:
        return base
    if color is None and ACTIVE_CLASS in stripped:
        return stripped + "\n"
    return base.rstrip() + "\n\n" + stripped + "\n"

_MEDIA_TYPES_BY_SUFFIX = {
    ".mp3": "audio/mpeg",
    ".m4a": "audio/mp4",
    ".opus": "audio/ogg; codecs=opus",
}

def _manifest_element(package: EpubPackage) -> etree._Element:
    root = package.opf_tree.getroot()
    manifest = root.find(f"{{{OPF_NS}}}manifest")
    if manifest is None:
        raise InputError("the package document has no <manifest>")
    return manifest


def _metadata_element(package: EpubPackage) -> etree._Element:
    root = package.opf_tree.getroot()
    metadata = root.find(f"{{{OPF_NS}}}metadata")
    if metadata is None:
        raise InputError("the package document has no <metadata>")
    return metadata


def _free_id(package: EpubPackage, base: str) -> str:
    return free_id(package.manifest, base)


def validate_external_audio_base(url: str) -> str:
    """Validate and normalise ``--external-audio-base`` for EPUB 3 remote audio manifests."""
    raw = (url or "").strip()
    if not raw:
        raise InputError("--external-audio-base must be a non-empty http:// or https:// URL")
    if any(ch.isspace() or ord(ch) < 0x20 or ord(ch) == 0x7F for ch in raw):
        raise InputError(
            f"--external-audio-base cannot contain whitespace or control characters: {raw!r}"
        )
    parts = urlsplit(raw)
    scheme = parts.scheme.lower()
    if scheme not in {"http", "https"}:
        raise InputError(
            f"--external-audio-base must use the http:// or https:// scheme (got {raw!r})"
        )
    if not parts.netloc or not parts.hostname:
        raise InputError(f"--external-audio-base must include a host name (got {raw!r})")
    if parts.query or parts.fragment:
        raise InputError(
            "--external-audio-base must not contain a query string or fragment; "
            f"track filenames are appended to its path (got {raw!r})"
        )
    return raw if raw.endswith("/") else raw + "/"


def _add_manifest_item(
    package: EpubPackage,
    manifest: etree._Element,
    item_id: str,
    href: str,
    media_type: str,
    *,
    properties: str | None = None,
) -> etree._Element:
    element = etree.SubElement(manifest, f"{{{OPF_NS}}}item")
    element.set("id", item_id)
    element.set("href", href)
    element.set("media-type", media_type)
    if properties:
        element.set("properties", properties)
    # Registered in package.manifest as well, or _free_id cannot see ids this build added and
    # hands the same id out twice.
    package.manifest[item_id] = ManifestItem(
        id=item_id, href=href, media_type=media_type, properties=properties, element=element
    )
    return element


def _is_previous_audio_item(item: ManifestItem) -> bool:
    """Whether a manifest item is audio a previous readalign run added (embedded or remote)."""
    return item.id.startswith("readalign-audio-") and item.media_type.startswith("audio/")


def _free_resource_href(package: EpubPackage, files: Member, href: str) -> str:
    """Do not overwrite unrelated resources that happen to use a generated filename."""
    reserved = {path.casefold() for path in files}
    reserved.update(
        package.resolve(item.href).casefold()
        for item in package.manifest.values()
        if not is_remote_url(item.href)
    )
    return free_resource_href(package.opf_dir, reserved, href)


def _strip_previous_run(package: EpubPackage, manifest: etree._Element) -> set[str]:
    """Drop a previous run's overlays and audio, so a re-run replaces rather than stacks."""
    removed: set[str] = set()
    for item in list(package.manifest.values()):
        if item.media_type == "application/smil+xml" or _is_previous_audio_item(item):
            manifest.remove(item.element)
            package.manifest.pop(item.id, None)
            if not is_remote_url(item.href):
                removed.add(package.resolve(item.href))
        elif item.element.get("media-overlay"):
            del item.element.attrib["media-overlay"]
    return removed


def _drop_existing_overlay_metadata(metadata: etree._Element) -> None:
    for element in list(metadata):
        if element.tag == f"{{{OPF_NS}}}meta" and (element.get("property") or "").startswith(
            "media:"
        ):
            metadata.remove(element)


def _links_to(doc, css_path: str) -> list[etree._Element]:
    """The <link> elements in one document that point at ``css_path``."""
    found = []
    for element in doc.tree.getroot().iter():
        if local_name(element.tag) != "link":
            continue
        href = element.get("href")
        if not href:
            continue
        resolved = posixpath.normpath(
            posixpath.join(posixpath.dirname(doc.zip_path), unquote(href))
        )
        if resolved == css_path:
            found.append(element)
    return found


def _strip_previous_stylesheet(
    package: EpubPackage, manifest: etree._Element
) -> set[str]:
    """Drop an earlier run's stylesheet, so re-running replaces the link rather than stacking."""
    removed = set()
    for item in list(package.manifest.values()):
        if item.media_type == "text/css" and item.id.startswith("readalign-css"):
            css_path = package.resolve(item.href)
            manifest.remove(item.element)
            package.manifest.pop(item.id, None)
            removed.add(css_path)
            for doc in package.docs:
                for link in _links_to(doc, css_path):
                    link.getparent().remove(link)
    return removed


def _inject_stylesheet(
    package: EpubPackage, manifest: etree._Element, href: str, css_path: str
) -> None:
    _add_manifest_item(package, manifest, _free_id(package, "readalign-css"), href, "text/css")
    for doc in package.docs:
        root = doc.tree.getroot()
        head = next(
            (element for element in root.iter() if local_name(element.tag) == "head"),
            None,
        )
        if head is None:
            continue
        namespace = root.tag[: root.tag.index("}") + 1] if root.tag.startswith("{") else ""
        link = etree.SubElement(head, f"{namespace}link")
        link.set("rel", "stylesheet")
        link.set("type", "text/css")
        link.set("href", relative_href(doc.zip_path, css_path))


def build_output(
    package: EpubPackage,
    entries_by_doc: dict[str, list[TimedSentence]],
    tracks: list[AudioTrack],
    *,
    narrator: str | None = None,
    granularity: str = "sentence",
    external_audio_base: str | None = None,
    highlight_color: str | None = None,
    highlight_css: str | None = None,
    accessibility_metadata: bool = False,
    preset: str | None = None,
) -> tuple[Member, dict]:
    """Produce the member-name-to-bytes map of the output EPUB, and a summary of what changed."""
    if granularity not in GRANULARITIES:
        raise InputError(
            f"unknown SMIL granularity '{granularity}': expected one of {', '.join(GRANULARITIES)}"
        )
    if preset is not None and preset not in PRESETS:
        raise InputError(f"unknown preset '{preset}': expected one of {', '.join(PRESETS)}")
    # Validate highlight options before mutating the package document.
    build_highlight_css(color=highlight_color, custom_css=highlight_css)
    remote_base = (
        validate_external_audio_base(external_audio_base)
        if external_audio_base is not None
        else None
    )

    # Normalize across the whole spine, not separately per chapter: readers also
    # skip unreferenced audio between two different overlay documents.
    entries = continuous_clips([
        entry for doc in package.docs for entry in entries_by_doc.get(doc.manifest_id, [])
    ], tracks)
    doc_ids = {index: doc.manifest_id for index, doc in enumerate(package.docs)}
    entries_by_doc = {}
    for entry in entries:
        entries_by_doc.setdefault(doc_ids[entry.sentence.doc_index], []).append(entry)

    manifest = _manifest_element(package)
    metadata = _metadata_element(package)
    _drop_existing_overlay_metadata(metadata)
    previous = _strip_previous_run(package, manifest)
    previous.update(_strip_previous_stylesheet(package, manifest))

    by_index = {track.index: track for track in tracks}
    used_tracks = sorted(
        {entry.track_index for entries in entries_by_doc.values() for entry in entries}
    )
    audio_paths: dict[int, str] = {}
    audio_hrefs: dict[int, str] = {}
    # A filename alone does not establish ownership of the ebook's existing resources.
    files: Member = {
        name: data
        for name, data in package.files.items()
        if name not in previous
    }

    for index in used_tracks:
        track = by_index[index]
        suffix = os.path.splitext(track.path)[1].lower()
        media_type = _MEDIA_TYPES_BY_SUFFIX.get(suffix, track.media_type)
        if remote_base is not None:
            remote_href = f"{remote_base}{quote(f'part{index:03d}{suffix}')}"
            audio_paths[index] = remote_href
            audio_hrefs[index] = remote_href
            _add_manifest_item(
                package,
                manifest,
                _free_id(package, f"readalign-audio-{index:03d}"),
                remote_href,
                media_type,
            )
        else:
            href = _free_resource_href(
                package, files, posixpath.join(AUDIO_DIR, f"part{index:03d}{suffix}")
            )
            zip_path = package.resolve(href)
            audio_paths[index] = zip_path
            audio_hrefs[index] = href
            files[zip_path] = SourceFile(track.path)
            _add_manifest_item(
                package,
                manifest,
                _free_id(package, f"readalign-audio-{index:03d}"),
                href,
                media_type,
            )

    effective_color = highlight_color
    effective_dark_color: str | None = None
    if preset is not None:
        preset_info = apply_preset_metadata(package, metadata, preset, narrator=narrator)
        if highlight_color is None and highlight_css is None:
            effective_color = preset_info.get("highlight_color")
            effective_dark_color = preset_info.get("dark_highlight_color")
    elif accessibility_metadata:
        apply_accessibility_metadata(metadata, narrator=narrator)

    css_text = build_highlight_css(
        color=effective_color,
        custom_css=highlight_css,
        dark_color=effective_dark_color,
    )
    css_href = _free_resource_href(package, files, posixpath.join("css", "readalign.css"))
    css_path = package.resolve(css_href)
    files[css_path] = css_text.encode("utf-8")
    _inject_stylesheet(package, manifest, css_href, css_path)

    overlays: list[tuple[str, float]] = []
    total = 0.0
    overlay_names = unique_filenames([
        posixpath.splitext(posixpath.basename(doc.zip_path))[0] + ".smil"
        for doc in package.docs
    ])
    overlay_properties = "remote-resources" if remote_base is not None else None
    for doc, name in zip(package.docs, overlay_names, strict=True):
        doc_entries = entries_by_doc.get(doc.manifest_id) or []
        if not doc_entries:
            continue
        word_ids_by_sentence = (
            annotate_word_spans(doc.tree, doc_entries) if granularity == "word" else None
        )
        href = _free_resource_href(package, files, quote(posixpath.join(OVERLAY_DIR, name)))
        smil_path = package.resolve(href)
        files[smil_path] = build_smil(
            smil_path,
            doc.zip_path,
            doc_entries,
            by_index,
            audio_paths,
            granularity=granularity,
            word_ids_by_sentence=word_ids_by_sentence,
        )
        overlay_id = _free_id(package, f"readalign-smil-{doc.manifest_id}")
        _add_manifest_item(
            package,
            manifest,
            overlay_id,
            href,
            "application/smil+xml",
            properties=overlay_properties,
        )
        package.manifest[doc.manifest_id].element.set("media-overlay", overlay_id)
        duration = overlay_duration(doc_entries, by_index)
        overlays.append((overlay_id, duration))
        total += duration

    for overlay_id, duration in overlays:
        append_meta(metadata, "media:duration", format_clock(duration), refines=f"#{overlay_id}")
    append_meta(metadata, "media:duration", format_clock(total))
    append_meta(metadata, "media:active-class", ACTIVE_CLASS)
    append_meta(metadata, "media:playback-active-class", PLAYBACK_ACTIVE_CLASS)
    if narrator:
        append_meta(metadata, "media:narrator", narrator)

    for doc in package.docs:
        files[doc.zip_path] = doc.serialize()
    files[package.opf_path] = etree.tostring(
        package.opf_tree, xml_declaration=True, encoding="utf-8"
    )

    summary = {
        "overlays": len(overlays),
        "total_duration": format_clock(total),
        "audio_files": len(audio_paths),
        "audio_hrefs": audio_hrefs,
        "active_class": ACTIVE_CLASS,
        "granularity": granularity,
        **({"external_audio_base": remote_base} if remote_base is not None else {}),
        **({"accessibility_metadata": True} if accessibility_metadata or preset else {}),
        **({"preset": preset} if preset is not None else {}),
    }
    return files, summary


def write_epub(path: str, files: Member, original_order: list[str]) -> None:
    """Write an OCF archive: mimetype first and stored, audio stored for direct seeking."""
    ordered: list[str] = []
    seen = set()
    for name in ["mimetype", "META-INF/container.xml", *original_order]:
        if name in files and name not in seen:
            ordered.append(name)
            seen.add(name)
    ordered.extend(sorted(name for name in files if name not in seen))

    ensure_directory(os.path.dirname(os.path.abspath(path)))

    try:
        with atomic_output(path) as temporary:
            _write_archive(temporary, files, ordered)
    except (OSError, zipfile.BadZipFile, zlib.error, NotImplementedError, RuntimeError) as exc:
        raise InputError(f"cannot write {path}: {exc}") from exc


def _write_archive(path: str, files: Member, ordered: list[str]) -> None:
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive, MemberReader() as read:
        for name in ordered:
            data = files[name]
            if name == "mimetype":
                # OCF requires the first entry to be an uncompressed "mimetype".
                info = zipfile.ZipInfo("mimetype")
                info.compress_type = zipfile.ZIP_STORED
                info.external_attr = 0o644 << 16
                archive.writestr(info, data)
                continue
            info = zipfile.ZipInfo(name)
            info.external_attr = 0o644 << 16
            info.compress_type = (
                zipfile.ZIP_STORED
                if posixpath.splitext(name)[1].lower() in _MEDIA_TYPES_BY_SUFFIX
                else zipfile.ZIP_DEFLATED
            )
            if isinstance(data, bytes):
                archive.writestr(info, data)
            else:
                # zipfile must reserve a ZIP64 header before streaming a large audiobook.
                info.file_size = read.size(data)
                with read.open(data) as source, archive.open(info, "w") as target:
                    shutil.copyfileobj(source, target, 1 << 20)


def ensure_mimetype(files: Member) -> None:
    """Set the OCF mimetype. It is fixed for EPUB, so the input's copy is never carried over."""
    files["mimetype"] = b"application/epub+zip"
