"""EPUB Accessibility 1.1 metadata, reader presets, and readiness audits.

This module adds schema.org synchronized-audio metadata in EPUB 3.3 OPF format,
applies reader presets (currently ``apple-books``), and provides static audits
for accessibility and Apple Books Read Aloud readiness.
"""

from __future__ import annotations

import os
import posixpath
import re
import zipfile
from urllib.parse import unquote

from lxml import etree

from .epub import CONTAINER_NS, DC_NS, OPF_NS, local_name
from .errors import InputError
from .smil import SMIL_NS, is_remote_url, resolve_zip_href

#: Supported packaging presets for ``build_output(..., preset=...)``.
PRESETS = ("apple-books",)

#: Canonical rendition vocabulary URI (EPUB 3.3 reserved prefix).
_RENDITION_PREFIX = "rendition: http://www.idpf.org/vocab/rendition/#"

#: High-contrast soft blue tint suited to Apple Books light mode.
APPLE_BOOKS_HIGHLIGHT_COLOR = "#cfe5ff"

#: Semi-transparent dark-mode highlight suited to Apple Books dark themes.
APPLE_BOOKS_DARK_HIGHLIGHT_COLOR = "rgba(96, 165, 250, 0.32)"

_DEFAULT_SUMMARY = "This publication includes synchronized audio and text."
_ACCESS_MODE_VALUES = ("textual", "auditory")
_ACCESS_MODE_SUFFICIENT_VALUES = ("textual", "textual,auditory")
_AUDIO_APPLE_BOOKS_OK = {"audio/mpeg", "audio/mp4", "audio/x-m4a"}
_VIEWPORT_WIDTH_RE = re.compile(r"\bwidth\s*=\s*\d+", re.IGNORECASE)
_VIEWPORT_HEIGHT_RE = re.compile(r"\bheight\s*=\s*\d+", re.IGNORECASE)
_PREFIX_TOKEN_RE = re.compile(r"([A-Za-z][A-Za-z0-9._-]*)\s*:\s*(\S+)")


def _norm_meta_value(prop: str, value: str) -> str:
    collapsed = " ".join(value.split())
    if prop == "schema:accessModeSufficient":
        return ",".join(part.strip().lower() for part in collapsed.split(",") if part.strip())
    return collapsed


def _existing_meta_values(metadata: etree._Element, prop: str) -> list[tuple[etree._Element, str]]:
    found: list[tuple[etree._Element, str]] = []
    for element in metadata:
        if element.tag == f"{{{OPF_NS}}}meta" and element.get("property") == prop:
            found.append((element, _norm_meta_value(prop, element.text or "")))
    return found


def append_meta(
    metadata: etree._Element,
    prop: str,
    value: str,
    refines: str | None = None,
) -> etree._Element:
    """Append a ``<meta property="...">`` element to an OPF metadata container."""
    element = etree.SubElement(metadata, f"{{{OPF_NS}}}meta")
    element.set("property", prop)
    if refines:
        element.set("refines", refines)
    element.text = value
    return element


def _ensure_multi_meta(metadata: etree._Element, prop: str, value: str) -> None:
    target = _norm_meta_value(prop, value)
    if any(existing == target for _, existing in _existing_meta_values(metadata, prop)):
        return
    append_meta(metadata, prop, value)


def _is_fixed_layout_opf(opf_root: etree._Element) -> bool:
    for meta in opf_root.iter(f"{{{OPF_NS}}}meta"):
        if meta.get("property") == "rendition:layout":
            return (meta.text or "").strip().lower() == "pre-paginated"
    return False


def _ensure_rendition_prefix(opf_root: etree._Element) -> None:
    """Ensure the package element declares the ``rendition:`` prefix for FXL compatibility."""
    raw = (opf_root.get("prefix") or "").strip()
    declared = {match.group(1) for match in _PREFIX_TOKEN_RE.finditer(raw)}
    if "rendition" in declared:
        return
    opf_root.set("prefix", f"{raw} {_RENDITION_PREFIX}".strip() if raw else _RENDITION_PREFIX)


def apply_accessibility_metadata(
    metadata: etree._Element,
    *,
    narrator: str | None = None,
    summary: str | None = None,
) -> None:
    """Add or update non-duplicate EPUB Accessibility 1.1 schema.org metadata entries."""
    _ensure_multi_meta(metadata, "schema:accessibilityFeature", "synchronizedAudioText")
    for mode in _ACCESS_MODE_VALUES:
        _ensure_multi_meta(metadata, "schema:accessMode", mode)
    for sufficient in _ACCESS_MODE_SUFFICIENT_VALUES:
        _ensure_multi_meta(metadata, "schema:accessModeSufficient", sufficient)

    existing_summaries = _existing_meta_values(metadata, "schema:accessibilitySummary")
    if summary is not None:
        cleaned = " ".join(summary.split())
        if existing_summaries:
            existing_summaries[0][0].text = cleaned
            for duplicate, _ in existing_summaries[1:]:
                metadata.remove(duplicate)
        else:
            append_meta(metadata, "schema:accessibilitySummary", cleaned)
    elif not existing_summaries:
        default_text = (
            f"This publication includes synchronized audio and text narrated by {narrator}."
            if narrator
            else _DEFAULT_SUMMARY
        )
        append_meta(metadata, "schema:accessibilitySummary", default_text)


def apply_preset_metadata(
    package,
    metadata: etree._Element,
    preset: str,
    *,
    narrator: str | None = None,
) -> dict:
    """Apply preset-specific OPF metadata and return preset styling defaults."""
    if preset not in PRESETS:
        raise InputError(f"unknown preset '{preset}': expected one of {', '.join(PRESETS)}")

    opf_root = package.opf_tree.getroot()
    fixed_layout = _is_fixed_layout_opf(opf_root)
    if preset == "apple-books":
        if fixed_layout:
            _ensure_rendition_prefix(opf_root)
        apply_accessibility_metadata(metadata, narrator=narrator)
        return {
            "preset": preset,
            "fixed_layout": fixed_layout,
            "highlight_color": APPLE_BOOKS_HIGHLIGHT_COLOR,
            "dark_highlight_color": APPLE_BOOKS_DARK_HIGHLIGHT_COLOR,
        }
    raise InputError(f"unknown preset '{preset}': expected one of {', '.join(PRESETS)}")


def _xml_parse(data: bytes) -> etree._Element:
    parser = etree.XMLParser(resolve_entities=False)
    return etree.fromstring(data, parser)


def _read_epub_package(
    archive: zipfile.ZipFile, epub_path: str
) -> tuple[str, etree._Element, set[str]]:
    """Parse container.xml and OPF from an open EPUB archive."""
    names = set(archive.namelist())
    if "META-INF/container.xml" not in names:
        raise InputError(f"{epub_path}: missing META-INF/container.xml")
    try:
        container = _xml_parse(archive.read("META-INF/container.xml"))
    except etree.XMLSyntaxError as exc:
        raise InputError(f"{epub_path}: invalid container.xml: {exc}") from exc
    rootfile = container.find(f".//{{{CONTAINER_NS}}}rootfile")
    if rootfile is None or not rootfile.get("full-path"):
        raise InputError(f"{epub_path}: container.xml has no rootfile full-path")
    opf_path = posixpath.normpath(unquote(rootfile.get("full-path", "")))
    if opf_path not in names:
        raise InputError(f"{epub_path}: package document missing from archive: {opf_path}")
    try:
        opf = _xml_parse(archive.read(opf_path))
    except etree.XMLSyntaxError as exc:
        raise InputError(f"{epub_path}: invalid package document XML: {exc}") from exc
    return opf_path, opf, names


def _open_epub(epub_path: str) -> zipfile.ZipFile:
    try:
        return zipfile.ZipFile(epub_path, "r")
    except (OSError, zipfile.BadZipFile) as exc:
        raise InputError(f"cannot open EPUB '{epub_path}': {exc}") from exc


def _collect_meta_map(opf: etree._Element) -> dict[str, list[tuple[str, str | None]]]:
    meta_map: dict[str, list[tuple[str, str | None]]] = {}
    for meta in opf.iter(f"{{{OPF_NS}}}meta"):
        prop = meta.get("property")
        if not prop:
            continue
        meta_map.setdefault(prop, []).append(((meta.text or "").strip(), meta.get("refines")))
    return meta_map


def _has_active_class_css(
    archive: zipfile.ZipFile,
    opf_path: str,
    opf: etree._Element,
    names: set[str],
    active_class: str,
) -> tuple[bool, bool]:
    """Return ``(has_selector, has_dark_mode_rule)`` for ``active_class`` in manifested CSS."""
    if not active_class:
        return False, False
    selector_re = re.compile(re.escape(f".{active_class}") + r"(?![A-Za-z0-9_-])")
    found_selector = False
    found_dark = False
    for item in opf.iter(f"{{{OPF_NS}}}item"):
        if item.get("media-type") != "text/css":
            continue
        href = item.get("href") or ""
        if is_remote_url(href):
            continue
        css_path = resolve_zip_href(opf_path, href)
        if css_path not in names:
            continue
        css_text = archive.read(css_path).decode("utf-8", errors="replace")
        if selector_re.search(css_text):
            found_selector = True
            if "prefers-color-scheme" in css_text and "dark" in css_text:
                found_dark = True
    return found_selector, found_dark


def _doc_fragment_ids(
    archive: zipfile.ZipFile, doc_path: str, cache: dict[str, set[str] | None]
) -> set[str] | None:
    if doc_path in cache:
        return cache[doc_path]
    try:
        root = _xml_parse(archive.read(doc_path))
    except (KeyError, etree.XMLSyntaxError):
        cache[doc_path] = None
        return None
    ids = {elem.get("id") for elem in root.iter() if isinstance(elem.tag, str) and elem.get("id")}
    cache[doc_path] = ids
    return ids


def check_accessibility(epub_path: str) -> dict:
    """Audit an EPUB for EPUB Accessibility 1.1 synchronized-audio readiness."""
    errors: list[str] = []
    warnings: list[str] = []
    with _open_epub(epub_path) as archive:
        opf_path, opf, names = _read_epub_package(archive, epub_path)
        meta_map = _collect_meta_map(opf)

        languages = [
            (elem.text or "").strip()
            for elem in opf.iter(f"{{{DC_NS}}}language")
            if (elem.text or "").strip()
        ]
        features = [val for val, _ in meta_map.get("schema:accessibilityFeature", []) if val]
        access_modes = [val for val, _ in meta_map.get("schema:accessMode", []) if val]
        sufficient_raw = [val for val, _ in meta_map.get("schema:accessModeSufficient", []) if val]
        sufficient_norm = [
            _norm_meta_value("schema:accessModeSufficient", val) for val in sufficient_raw
        ]
        summaries = [val for val, _ in meta_map.get("schema:accessibilitySummary", []) if val]
        total_durations = [
            val for val, refines in meta_map.get("media:duration", []) if not refines and val
        ]
        active_classes = [
            val for val, refines in meta_map.get("media:active-class", []) if not refines and val
        ]
        active_class = active_classes[0] if active_classes else ""
        has_css, has_dark = _has_active_class_css(archive, opf_path, opf, names, active_class)

    checks = {
        "synchronized_audio_text": "synchronizedAudioText" in features,
        "access_mode_textual": "textual" in access_modes,
        "access_mode_auditory": "auditory" in access_modes,
        "access_mode_sufficient_textual": "textual" in sufficient_norm,
        "access_mode_sufficient_combined": "textual,auditory" in sufficient_norm,
        "accessibility_summary": bool(summaries),
        "language": bool(languages),
        "media_duration": bool(total_durations),
        "active_class_css": has_css,
    }
    messages = {
        "synchronized_audio_text": (
            "missing schema:accessibilityFeature 'synchronizedAudioText'"
        ),
        "access_mode_textual": "missing schema:accessMode 'textual'",
        "access_mode_auditory": "missing schema:accessMode 'auditory'",
        "access_mode_sufficient_textual": "missing schema:accessModeSufficient 'textual'",
        "access_mode_sufficient_combined": (
            "missing schema:accessModeSufficient 'textual,auditory'"
        ),
        "accessibility_summary": "missing schema:accessibilitySummary",
        "language": "missing dc:language",
        "media_duration": "missing unrefined package media:duration",
        "active_class_css": "missing media:active-class declaration or matching CSS selector",
    }
    for key, passed in checks.items():
        if not passed:
            errors.append(messages[key])
    if has_css and not has_dark:
        warnings.append(
            f"active-class CSS for '.{active_class}' lacks a @media (prefers-color-scheme: dark) "
            "rule"
        )

    return {
        "epub": os.path.abspath(epub_path),
        "ok": not errors,
        "checks": checks,
        "metadata": {
            "language": languages,
            "access_mode": access_modes,
            "access_mode_sufficient": sufficient_raw,
            "accessibility_feature": features,
            "accessibility_summary": summaries[0] if summaries else None,
            "media_active_class": active_class or None,
            "media_duration": total_durations[0] if total_durations else None,
        },
        "errors": errors,
        "warnings": warnings,
    }


def _check_fxl_viewports(
    archive: zipfile.ZipFile,
    opf_path: str,
    spine: list[str],
    items: dict[str, etree._Element],
    names: set[str],
    meta_map: dict[str, list[tuple[str, str | None]]],
    errors: list[str],
    warnings: list[str],
) -> bool:
    """Validate viewport meta tags for pre-paginated EPUB content documents."""
    viewport_ok = True
    for idref in spine:
        item = items.get(idref)
        if item is None or item.get("media-type") != "application/xhtml+xml":
            continue
        doc_path = resolve_zip_href(opf_path, item.get("href", ""))
        if doc_path not in names:
            continue
        try:
            doc_root = _xml_parse(archive.read(doc_path))
        except etree.XMLSyntaxError:
            viewport_ok = False
            errors.append(f"{doc_path}: invalid XHTML while checking FXL viewport")
            continue
        content = ""
        for meta in doc_root.iter():
            if local_name(meta.tag) == "meta" and (meta.get("name") or "").lower() == "viewport":
                content = meta.get("content") or ""
                break
        if not (_VIEWPORT_WIDTH_RE.search(content) and _VIEWPORT_HEIGHT_RE.search(content)):
            viewport_ok = False
            errors.append(
                f"{doc_path}: fixed-layout page is missing viewport width/height meta tag"
            )
    if "rendition:orientation" not in meta_map:
        warnings.append("fixed-layout EPUB has no rendition:orientation metadata")
    if "rendition:spread" not in meta_map:
        warnings.append("fixed-layout EPUB has no rendition:spread metadata")
    return viewport_ok


def _check_smil_links(
    archive: zipfile.ZipFile,
    opf_path: str,
    spine: list[str],
    items: dict[str, etree._Element],
    manifested: dict[str, str],
    names: set[str],
    errors: list[str],
) -> tuple[bool, int]:
    """Validate media-overlay SMIL references and fragment targets."""
    frag_cache: dict[str, set[str] | None] = {}
    smil_ok = True
    overlays = 0
    for idref in spine:
        item = items.get(idref)
        overlay_id = item.get("media-overlay") if item is not None else None
        if not overlay_id:
            continue
        overlays += 1
        overlay = items.get(overlay_id)
        if overlay is None or overlay.get("media-type") != "application/smil+xml":
            smil_ok = False
            errors.append(f"'{idref}' references missing or non-SMIL overlay '{overlay_id}'")
            continue
        smil_path = resolve_zip_href(opf_path, overlay.get("href", ""))
        if smil_path not in names:
            smil_ok = False
            errors.append(f"overlay '{overlay_id}' missing from archive: {smil_path}")
            continue
        try:
            smil = _xml_parse(archive.read(smil_path))
        except etree.XMLSyntaxError as exc:
            smil_ok = False
            errors.append(f"{smil_path}: invalid SMIL XML: {exc}")
            continue
        for par in smil.iter(f"{{{SMIL_NS}}}par"):
            text_el = par.find(f"{{{SMIL_NS}}}text")
            audio_el = par.find(f"{{{SMIL_NS}}}audio")
            text_src = text_el.get("src", "") if text_el is not None else ""
            audio_src = audio_el.get("src", "") if audio_el is not None else ""
            if not text_src or not audio_src:
                smil_ok = False
                errors.append(f"{smil_path}: par is missing text or audio src")
                continue
            doc_path = resolve_zip_href(smil_path, text_src)
            if doc_path not in names:
                smil_ok = False
                errors.append(f"{smil_path}: missing text target {doc_path}")
            elif "#" in text_src:
                fragment = unquote(text_src.split("#", 1)[1])
                ids = _doc_fragment_ids(archive, doc_path, frag_cache)
                if ids is None or fragment not in ids:
                    smil_ok = False
                    errors.append(f"{smil_path}: missing fragment '{fragment}' in {doc_path}")
            if is_remote_url(audio_src):
                if not manifested.get(audio_src, "").startswith("audio/"):
                    smil_ok = False
                    errors.append(f"{smil_path}: unmanifested remote audio target {audio_src}")
            else:
                audio_path = resolve_zip_href(smil_path, audio_src)
                if audio_path not in names or not manifested.get(audio_path, "").startswith(
                    "audio/"
                ):
                    smil_ok = False
                    errors.append(f"{smil_path}: invalid or missing audio target {audio_path}")
    if overlays == 0:
        smil_ok = False
        errors.append("no spine document has a media-overlay attribute")
    return smil_ok, overlays


def check_apple_books(epub_path: str) -> dict:
    """Audit an EPUB for Apple Books Read Aloud readiness."""
    errors: list[str] = []
    warnings: list[str] = []
    audio_types: set[str] = set()

    with _open_epub(epub_path) as archive:
        opf_path, opf, names = _read_epub_package(archive, epub_path)
        meta_map = _collect_meta_map(opf)
        version = (opf.get("version") or "").strip()
        try:
            epub3_ok = float(version.split(".", 1)[0]) >= 3
        except ValueError:
            epub3_ok = False
        if not epub3_ok:
            errors.append(f"EPUB version '{version}' is not EPUB 3 or newer")

        items = {item.get("id"): item for item in opf.iter(f"{{{OPF_NS}}}item") if item.get("id")}
        manifested = {
            (
                item.get("href", "")
                if is_remote_url(item.get("href", ""))
                else resolve_zip_href(opf_path, item.get("href", ""))
            ): item.get("media-type", "")
            for item in items.values()
        }
        spine = [ref.get("idref") for ref in opf.iter(f"{{{OPF_NS}}}itemref") if ref.get("idref")]

        codecs_ok = True
        for item in items.values():
            media_type = (item.get("media-type") or "").strip().lower()
            href = (item.get("href") or "").lower()
            if not media_type.startswith("audio/"):
                continue
            audio_types.add(media_type)
            if media_type not in _AUDIO_APPLE_BOOKS_OK:
                codecs_ok = False
                errors.append(
                    f"audio item '{item.get('id')}' uses unsupported Apple Books media type "
                    f"'{media_type}'"
                )
            elif media_type == "audio/mp4" and href.endswith(".m4a"):
                warnings.append(
                    f"audio item '{item.get('id')}' uses 'audio/mp4' for .m4a "
                    "(kept for EPUB 3 / epubcheck 5.2.1 compliance)"
                )

        fixed_layout = _is_fixed_layout_opf(opf)
        viewport_ok = (
            _check_fxl_viewports(archive, opf_path, spine, items, names, meta_map, errors, warnings)
            if fixed_layout
            else True
        )

        active_classes = [
            val for val, refines in meta_map.get("media:active-class", []) if not refines and val
        ]
        active_class = active_classes[0] if active_classes else ""
        has_css, _ = _has_active_class_css(archive, opf_path, opf, names, active_class)
        if not has_css:
            errors.append("missing media:active-class highlight CSS rule")

        smil_ok, overlays = _check_smil_links(
            archive, opf_path, spine, items, manifested, names, errors
        )

    return {
        "epub": os.path.abspath(epub_path),
        "ok": not errors,
        "epub_version": version,
        "fixed_layout": fixed_layout,
        "audio_types": sorted(audio_types),
        "overlays": overlays,
        "checks": {
            "epub3": epub3_ok,
            "audio_codecs": codecs_ok,
            "viewport": viewport_ok,
            "active_class_css": has_css,
            "smil_links": smil_ok,
        },
        "errors": errors,
        "warnings": warnings,
    }
