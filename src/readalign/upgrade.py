"""Upgrade EPUB 2.0 / 2.0.1 packages to EPUB 3.3 in memory without touching disk.

Everything here operates on the parsed OPF tree and the in-memory archive map so
:func:`readalign.epub.load_epub` can feed EPUB 2 books straight into the Media Overlays pipeline
without asking the user to convert them in Calibre first.
"""

from __future__ import annotations

import html.entities
import posixpath
import re
import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime
from urllib.parse import quote, unquote

from lxml import etree

from .epub import (
    _ID_SAFE,
    DC_NS,
    EPUB_NS,
    OPF_NS,
    XHTML_NS,
    _decode_candidates,
    _strip_declaration,
    element_ids,
    free_id,
    free_resource_href,
    local_name,
    resolve_href,
)
from .errors import InputError
from .members import Member, MemberReader
from .smil import relative_href

XML_NS = "http://www.w3.org/XML/1998/namespace"
XSI_NS = "http://www.w3.org/2001/XMLSchema-instance"
SVG_NS = "http://www.w3.org/2000/svg"
MATHML_NS = "http://www.w3.org/1998/Math/MathML"

_XML_PREDEFINED_ENTITIES = {"amp", "lt", "gt", "quot", "apos"}
_XML_ESCAPE = {"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&apos;"}
_ENTITY_RE = re.compile(r"&([A-Za-z][A-Za-z0-9]*);")
_CDATA_SPLIT_RE = re.compile(r"(<!\[CDATA\[.*?\]\]>)", re.DOTALL)
_DOCTYPE_RE = re.compile(r"<!DOCTYPE\b[^>\[]*(?:\[[^\]]*\])?\s*>", re.IGNORECASE | re.DOTALL)
_MARC_RELATOR_RE = re.compile(r"^[a-z]{3}$")
_ISO_UTC_SECONDS_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")

_HEADING_TAGS = {"h1", "h2", "h3", "h4", "h5", "h6"}
_PHRASING_PARENTS = {
    "a", "abbr", "b", "bdi", "bdo", "cite", "code", "data", "del", "dfn", "em", "h1", "h2", "h3",
    "h4", "h5", "h6", "i", "ins", "kbd", "label", "mark", "p", "q", "rp", "rt", "ruby", "s",
    "samp", "small", "span", "strong", "sub", "sup", "time", "u", "var",
}

#: Obsolete HTML4 / XHTML 1.1 elements rewritten to EPUB 3.3 / HTML5 equivalents without
#: touching their visible text tokens.
_LEGACY_TAG_MAP = {
    "acronym": "abbr",
    "big": "span",
    "dir": "ul",
    "font": "span",
    "nobr": "span",
    "strike": "s",
    "tt": "code",
}

#: Obsolete HTML4 attributes that trigger epubcheck 5.2.1 schema errors in EPUB 3.3.
_OBSOLETE_ATTRS: dict[str, set[str]] = {
    "a": {"charset", "coords", "rev", "shape"},
    "body": {
        "alink", "background", "bgcolor", "bottommargin", "leftmargin", "link", "marginheight",
        "marginwidth", "rightmargin", "text", "topmargin", "vlink",
    },
    "br": {"clear"},
    "caption": {"align"},
    "col": {"align", "char", "charoff", "valign", "width"},
    "colgroup": {"align", "char", "charoff", "valign", "width"},
    "div": {"align"},
    "font": {"color", "face", "size"},
    "h1": {"align"},
    "h2": {"align"},
    "h3": {"align"},
    "h4": {"align"},
    "h5": {"align"},
    "h6": {"align"},
    "hr": {"align", "color", "noshade", "size", "width"},
    "iframe": {"align", "frameborder", "longdesc", "marginheight", "marginwidth", "scrolling"},
    "img": {"align", "border", "hspace", "longdesc", "name", "vspace"},
    "li": {"type"},
    "link": {"charset", "rev", "target"},
    "ol": {"compact"},
    "p": {"align"},
    "pre": {"width"},
    "script": {"charset", "language"},
    "table": {
        "align", "background", "bgcolor", "border", "cellpadding", "cellspacing", "frame",
        "height", "rules", "summary", "width",
    },
    "tbody": {"align", "char", "charoff", "valign"},
    "td": {
        "abbr", "align", "axis", "background", "bgcolor", "char", "charoff", "height", "nowrap",
        "scope", "valign", "width",
    },
    "tfoot": {"align", "char", "charoff", "valign"},
    "th": {
        "align", "axis", "background", "bgcolor", "char", "charoff", "height", "nowrap",
        "valign", "width",
    },
    "thead": {"align", "char", "charoff", "valign"},
    "tr": {"align", "background", "bgcolor", "char", "charoff", "valign"},
    "ul": {"compact", "type"},
}


@dataclass
class UpgradeResult:
    """Summary of what :func:`upgrade_epub2_in_memory` changed."""

    source_version: str
    target_version: str = "3.0"
    nav_href: str | None = None
    nav_zip_path: str | None = None
    synthesized_nav: bool = False
    upgraded_docs: list[str] = field(default_factory=list)
    recovered_docs: set[str] = field(default_factory=set)
    reencoded_docs: dict[str, str] = field(default_factory=dict)


@dataclass
class _TocEntry:
    label: str
    href: str | None
    children: list[_TocEntry] = field(default_factory=list)


def _read_member_bytes(files: Member, zip_path: str, reader: MemberReader) -> bytes | None:
    member = files.get(zip_path)
    if member is None:
        return None
    if isinstance(member, bytes):
        return member
    with reader.open(member) as handle:
        return handle.read()


def _add_property(element: etree._Element, prop: str) -> None:
    tokens = (element.get("properties") or "").split()
    if prop not in tokens:
        tokens.append(prop)
        element.set("properties", " ".join(tokens))


def _all_opf_ids(root: etree._Element) -> set[str]:
    return {
        element.get("id")
        for element in root.iter()
        if isinstance(element.tag, str) and element.get("id")
    }


def _ensure_dc_element(
    metadata: etree._Element, name: str, default_value: str
) -> etree._Element:
    for element in metadata.findall(f"{{{DC_NS}}}{name}"):
        if element.text and element.text.strip():
            return element
    existing = metadata.find(f"{{{DC_NS}}}{name}")
    if existing is not None:
        existing.text = default_value
        return existing
    nsmap = None if DC_NS in (metadata.nsmap or {}).values() else {"dc": DC_NS}
    element = etree.SubElement(metadata, f"{{{DC_NS}}}{name}", nsmap=nsmap)
    element.text = default_value
    return element


def _upgrade_opf_metadata(
    root: etree._Element,
    metadata: etree._Element,
    manifest: etree._Element,
    opf_path: str,
) -> tuple[str, str]:
    """Upgrade OPF package attributes and metadata to EPUB 3.3."""
    root.set("version", "3.0")
    opf_ids = _all_opf_ids(root)

    # Ensure required Dublin Core elements exist and unique-identifier resolves.
    default_uid = f"urn:uuid:{uuid.uuid5(uuid.NAMESPACE_URL, opf_path)}"
    first_identifier = _ensure_dc_element(metadata, "identifier", default_uid)
    unique_id = (root.get("unique-identifier") or "").strip()
    identifiers = metadata.findall(f"{{{DC_NS}}}identifier")
    if unique_id:
        if not any(el.get("id") == unique_id for el in identifiers):
            if unique_id in opf_ids:
                uid_attr = free_id(opf_ids, "uid")
                opf_ids.add(uid_attr)
                first_identifier.set("id", uid_attr)
                root.set("unique-identifier", uid_attr)
            else:
                first_identifier.set("id", unique_id)
                opf_ids.add(unique_id)
    else:
        existing_id = next((el.get("id") for el in identifiers if el.get("id")), None)
        if existing_id:
            root.set("unique-identifier", existing_id)
        else:
            uid_attr = free_id(opf_ids, "uid")
            opf_ids.add(uid_attr)
            first_identifier.set("id", uid_attr)
            root.set("unique-identifier", uid_attr)

    title_el = _ensure_dc_element(metadata, "title", "Untitled")
    lang_el = _ensure_dc_element(metadata, "language", "en")
    book_title = (title_el.text or "Untitled").strip() or "Untitled"
    language = (lang_el.text or "en").strip() or "en"

    # Migrate <meta name="cover" content="..."/> to properties="cover-image" on the image item.
    items_by_id = {
        item.get("id"): item
        for item in manifest.findall(f"{{{OPF_NS}}}item")
        if item.get("id")
    }
    items_by_href = {
        item.get("href"): item
        for item in manifest.findall(f"{{{OPF_NS}}}item")
        if item.get("href")
    }
    has_cover_image = any(
        "cover-image" in (item.get("properties") or "").split()
        for item in manifest.findall(f"{{{OPF_NS}}}item")
    )
    for meta in list(metadata.findall(f"{{{OPF_NS}}}meta")):
        name = (meta.get("name") or "").strip()
        if name.lower() == "cover":
            content = (meta.get("content") or "").strip()
            target = items_by_id.get(content)
            if target is None:
                target = items_by_href.get(content)
            if (
                target is not None
                and not has_cover_image
                and (target.get("media-type") or "").startswith("image/")
            ):
                _add_property(target, "cover-image")
                has_cover_image = True
            metadata.remove(meta)
        elif not meta.get("property") and (not name or not (meta.get("content") or "").strip()):
            metadata.remove(meta)

    # Strip legacy opf:* / xsi:type attributes on <dc:*>, migrating role and file-as refinements.
    dc_dates: list[tuple[etree._Element, str]] = []
    refinements: list[tuple[str, str, str, str | None]] = []
    for element in list(metadata):
        if not isinstance(element.tag, str) or not element.tag.startswith(f"{{{DC_NS}}}"):
            continue
        tag = local_name(element.tag)
        role_val = (element.attrib.pop(f"{{{OPF_NS}}}role", "") or "").strip()
        file_as_val = (element.attrib.pop(f"{{{OPF_NS}}}file-as", "") or "").strip()
        event_val = (element.attrib.pop(f"{{{OPF_NS}}}event", "") or "").strip().lower()
        element.attrib.pop(f"{{{OPF_NS}}}scheme", None)
        for attr in list(element.attrib):
            if attr.startswith(f"{{{OPF_NS}}}") or attr == f"{{{XSI_NS}}}type":
                del element.attrib[attr]

        if role_val or file_as_val:
            elem_id = element.get("id")
            if not elem_id:
                elem_id = free_id(opf_ids, tag)
                opf_ids.add(elem_id)
                element.set("id", elem_id)
            if role_val:
                scheme = "marc:relators" if _MARC_RELATOR_RE.match(role_val) else None
                refinements.append((f"#{elem_id}", "role", role_val, scheme))
            if file_as_val:
                refinements.append((f"#{elem_id}", "file-as", file_as_val, None))

        if tag == "date":
            if (element.text or "").strip():
                dc_dates.append((element, event_val))
            else:
                metadata.remove(element)

    # EPUB 3.3 allows at most one dc:date; prefer the publication date if multiple exist.
    if len(dc_dates) > 1:
        keeper = next(
            (el for el, event in dc_dates if event == "publication"),
            dc_dates[0][0],
        )
        for el, _ in dc_dates:
            if el is not keeper:
                metadata.remove(el)

    for refines, prop, value, scheme in refinements:
        meta = etree.SubElement(metadata, f"{{{OPF_NS}}}meta")
        meta.set("refines", refines)
        meta.set("property", prop)
        if scheme:
            meta.set("scheme", scheme)
        meta.text = value

    # Ensure dcterms:modified exists in UTC ISO-8601 seconds format.
    modified_now = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    modified = next(
        (
            meta
            for meta in metadata.findall(f"{{{OPF_NS}}}meta")
            if meta.get("property") == "dcterms:modified"
        ),
        None,
    )
    if modified is None:
        modified = etree.SubElement(metadata, f"{{{OPF_NS}}}meta")
        modified.set("property", "dcterms:modified")
        modified.text = modified_now
    elif not _ISO_UTC_SECONDS_RE.fullmatch((modified.text or "").strip()):
        modified.text = modified_now

    return language, book_title


def _clean_guide(root: etree._Element, files: Member, opf_dir: str) -> None:
    """Drop <guide> references whose targets are missing; remove <guide> if empty."""
    for guide in list(root.findall(f"{{{OPF_NS}}}guide")):
        for ref in list(guide.findall(f"{{{OPF_NS}}}reference")):
            href = (ref.get("href") or "").strip()
            ref_type = (ref.get("type") or "").strip()
            if not href or not ref_type or resolve_href(opf_dir, href) not in files:
                guide.remove(ref)
        if not list(guide.findall(f"{{{OPF_NS}}}reference")):
            root.remove(guide)


def _resolve_html_entities(text: str) -> str:
    """Replace HTML4/HTML5 named entities (outside XML's 5 predefined ones) with UTF-8."""
    def replace(match: re.Match[str]) -> str:
        name = match.group(1)
        if name in _XML_PREDEFINED_ENTITIES:
            return match.group(0)
        resolved = html.entities.html5.get(f"{name};")
        if resolved is None:
            return match.group(0)
        return "".join(_XML_ESCAPE.get(ch, ch) for ch in resolved)

    parts = _CDATA_SPLIT_RE.split(text)
    for index in range(0, len(parts), 2):
        parts[index] = _ENTITY_RE.sub(replace, parts[index])
    return "".join(parts)


def _decode_xhtml_text(data: bytes) -> tuple[str, str | None]:
    """Decode XHTML bytes using declared encoding or fallbacks, returning (text, reencoded_from)."""
    candidates = _decode_candidates(data)
    declared = candidates[0] if candidates else None
    for index, encoding in enumerate(candidates):
        try:
            text = data.decode(encoding)
        except (UnicodeDecodeError, LookupError):
            continue
        reencoded = encoding if (index > 0 or (declared and declared.lower() != "utf-8")) else None
        if encoding.lower() in {"utf-8", "utf-8-sig"} and index == 0:
            reencoded = None
        return text, reencoded
    return data.decode("latin-1", errors="replace"), "latin-1"


def _parse_upgradable_xhtml(data: bytes, what: str) -> tuple[etree._Element, bool, str | None]:
    """Decode, strip legacy DOCTYPE, resolve HTML entities, and parse as XML."""
    text, reencoded = _decode_xhtml_text(data)
    cleaned = _strip_declaration(text).decode("utf-8")
    cleaned = _DOCTYPE_RE.sub("", cleaned, count=1).lstrip()
    cleaned = _resolve_html_entities(cleaned)
    payload = cleaned.encode("utf-8")

    strict = etree.XMLParser(resolve_entities=False, huge_tree=True)
    try:
        return etree.fromstring(payload, strict), False, reencoded
    except etree.XMLSyntaxError:
        pass
    recovering = etree.XMLParser(resolve_entities=False, recover=True, huge_tree=True)
    root = etree.fromstring(payload, recovering)
    if root is None:
        raise InputError(f"{what} could not be parsed as XHTML during EPUB 2 upgrade")
    return root, True, reencoded


def _replace_entity_nodes(root: etree._Element) -> None:
    """Collapse any surviving lxml entity reference nodes into plain UTF-8 text."""
    for node in list(root.iter(etree.Entity)):
        parent = node.getparent()
        if parent is None:
            continue
        name = (node.name or "").strip()
        resolved = html.entities.html5.get(f"{name};", "") if name else ""
        replacement = resolved + (node.tail or "")
        previous = node.getprevious()
        if previous is not None:
            previous.tail = (previous.tail or "") + replacement
        else:
            parent.text = (parent.text or "") + replacement
        parent.remove(node)


def _rebuild_xhtml_root(old_root: etree._Element, language: str) -> etree._Element:
    """Rebuild the root <html> element with XHTML5 + EPUB namespaces and xml:lang."""
    nsmap: dict[str | None, str] = {}
    for prefix, uri in (old_root.nsmap or {}).items():
        if prefix is not None and uri not in {XHTML_NS, EPUB_NS}:
            nsmap[prefix] = uri
    nsmap[None] = XHTML_NS
    nsmap["epub"] = EPUB_NS

    new_root = etree.Element(f"{{{XHTML_NS}}}html", nsmap=nsmap)
    for attr, value in old_root.attrib.items():
        if attr == "version":
            continue
        new_root.set(attr, value)
    new_root.set(f"{{{XML_NS}}}lang", language)
    new_root.set("lang", language)
    new_root.text = old_root.text
    for child in list(old_root):
        new_root.append(child)
    return new_root


def _normalize_xhtml_namespaces(element: etree._Element) -> None:
    """Put unnamespaced HTML tags into XHTML_NS while leaving foreign (SVG/MathML) trees intact."""
    if not isinstance(element.tag, str):
        return
    if element.tag.startswith("{"):
        if not element.tag.startswith(f"{{{XHTML_NS}}}"):
            return
    else:
        element.tag = f"{{{XHTML_NS}}}{element.tag.lower()}"
    for child in element:
        _normalize_xhtml_namespaces(child)


def _first_heading_text(root: etree._Element) -> str | None:
    body = next((el for el in root.iter() if local_name(el.tag) == "body"), root)
    for element in body.iter():
        if isinstance(element.tag, str) and local_name(element.tag) in _HEADING_TAGS:
            text = " ".join("".join(element.itertext()).split())
            if text:
                return text
    return None


def _remove_preserving_tail(element: etree._Element) -> None:
    parent = element.getparent()
    if parent is None:
        return
    if element.tail:
        previous = element.getprevious()
        if previous is not None:
            previous.tail = (previous.tail or "") + element.tail
        else:
            parent.text = (parent.text or "") + element.tail
    parent.remove(element)


def _upgrade_single_xhtml(
    data: bytes, what: str, language: str, book_title: str
) -> tuple[bytes, etree._ElementTree, bool, str | None, set[str]]:
    """Upgrade one XHTML content document to EPUB 3.3 XHTML5 without altering visible text."""
    old_root, recovered, reencoded = _parse_upgradable_xhtml(data, what)
    _replace_entity_nodes(old_root)
    root = _rebuild_xhtml_root(old_root, language)
    _normalize_xhtml_namespaces(root)

    # Ensure <head>, <meta charset="utf-8"/>, and a non-empty <title>.
    head = root.find(f"{{{XHTML_NS}}}head")
    if head is None:
        head = etree.Element(f"{{{XHTML_NS}}}head")
        root.insert(0, head)

    charset_meta = None
    for meta in list(head.findall(f"{{{XHTML_NS}}}meta")):
        http_equiv = (meta.get("http-equiv") or "").strip().lower()
        if http_equiv == "content-type":
            head.remove(meta)
            continue
        if meta.get("charset") is not None:
            if charset_meta is None:
                meta.set("charset", "utf-8")
                charset_meta = meta
            else:
                head.remove(meta)
    if charset_meta is None:
        charset_meta = etree.Element(f"{{{XHTML_NS}}}meta")
        charset_meta.set("charset", "utf-8")
        head.insert(0, charset_meta)

    title_el = head.find(f"{{{XHTML_NS}}}title")
    if title_el is None or not (title_el.text or "").strip():
        fallback_title = _first_heading_text(root) or book_title or "Untitled"
        if title_el is None:
            title_el = etree.SubElement(head, f"{{{XHTML_NS}}}title")
        title_el.text = fallback_title

    # Track unique ids (and deduplicate any duplicate ids already in the document).
    taken_ids: set[str] = set()
    for element in root.iter():
        if not isinstance(element.tag, str):
            continue
        existing = element.get("id")
        if existing:
            if existing in taken_ids:
                deduped = free_id(taken_ids, _ID_SAFE.sub("-", existing) or "id")
                element.set("id", deduped)
                taken_ids.add(deduped)
            else:
                taken_ids.add(existing)

    # Clean obsolete elements/attributes and detect manifest properties (svg, mathml, scripted).
    required_properties: set[str] = set()
    for element in list(root.iter()):
        if not isinstance(element.tag, str):
            continue
        if element.tag.startswith(f"{{{SVG_NS}}}"):
            required_properties.add("svg")
            continue
        if element.tag.startswith(f"{{{MATHML_NS}}}"):
            required_properties.add("mathml")
            continue
        if not element.tag.startswith(f"{{{XHTML_NS}}}"):
            continue

        tag = local_name(element.tag)
        if tag == "script":
            required_properties.add("scripted")

        if tag == "basefont":
            _remove_preserving_tail(element)
            continue

        # Convert obsolete <a name="..."> to unique id before attribute cleanup.
        if tag == "a" and "name" in element.attrib:
            name_val = element.attrib.pop("name").strip()
            if name_val and not element.get("id"):
                sanitized = _ID_SAFE.sub("-", name_val)
                if sanitized:
                    chosen = free_id(taken_ids, sanitized)
                    taken_ids.add(chosen)
                    element.set("id", chosen)

        # Strip obsolete HTML4 attributes for the original tag name.
        obsolete = _OBSOLETE_ATTRS.get(tag)
        if obsolete:
            for attr in obsolete:
                element.attrib.pop(attr, None)
        element.attrib.pop(f"{{{XML_NS}}}space", None)

        if tag == "img" and element.get("alt") is None:
            element.set("alt", "")

        # Rewrite obsolete HTML4 elements to HTML5 equivalents without altering text.
        if tag == "center":
            parent = element.getparent()
            parent_tag = local_name(parent.tag) if parent is not None else ""
            replacement = "span" if parent_tag in _PHRASING_PARENTS else "div"
            element.tag = f"{{{XHTML_NS}}}{replacement}"
        elif tag in _LEGACY_TAG_MAP:
            element.tag = f"{{{XHTML_NS}}}{_LEGACY_TAG_MAP[tag]}"

    tree = etree.ElementTree(root)
    serialized = etree.tostring(
        root, xml_declaration=True, encoding="utf-8", doctype="<!DOCTYPE html>"
    )
    return serialized, tree, recovered, reencoded, required_properties


def _toc_entries_from_ncx(
    ncx_bytes: bytes,
    ncx_zip_path: str,
    nav_zip_path: str,
    files: Member,
    doc_ids: dict[str, set[str]],
    valid_targets: set[str],
) -> list[_TocEntry]:
    """Recursively convert NCX <navMap>/<navPoint> elements into TOC entries."""
    parser = etree.XMLParser(resolve_entities=False, huge_tree=True)
    try:
        ncx_root = etree.fromstring(ncx_bytes, parser)
    except etree.XMLSyntaxError:
        recovering = etree.XMLParser(resolve_entities=False, recover=True, huge_tree=True)
        ncx_root = etree.fromstring(ncx_bytes, recovering)
        if ncx_root is None:
            return []

    nav_map = next((el for el in ncx_root.iter() if local_name(el.tag) == "navMap"), None)
    if nav_map is None:
        return []

    ncx_dir = posixpath.dirname(ncx_zip_path)

    def rewrite_src(raw_src: str) -> str | None:
        raw_src = raw_src.strip()
        if not raw_src:
            return None
        path_part, frag = [*raw_src.split("#", 1), ""][:2]
        target_zip = resolve_href(ncx_dir, path_part)
        if target_zip not in files or target_zip not in valid_targets:
            return None
        rel = relative_href(nav_zip_path, target_zip)
        if frag:
            decoded_frag = unquote(frag)
            known_ids = doc_ids.get(target_zip)
            if known_ids is None or decoded_frag in known_ids:
                return f"{rel}#{quote(decoded_frag, safe='')}"
        return rel

    def walk(container: etree._Element) -> list[_TocEntry]:
        entries: list[_TocEntry] = []
        for child in container:
            if local_name(child.tag) != "navPoint":
                continue
            label = ""
            for sub in child:
                if local_name(sub.tag) == "navLabel":
                    text_el = next((el for el in sub if local_name(el.tag) == "text"), None)
                    if text_el is not None:
                        label = " ".join("".join(text_el.itertext()).split())
                    break
            content_el = next((el for el in child if local_name(el.tag) == "content"), None)
            href = rewrite_src(content_el.get("src", "")) if content_el is not None else None
            sub_entries = walk(child)
            if not href and not sub_entries:
                continue
            if not label:
                label = (
                    posixpath.splitext(posixpath.basename(unquote(href.split("#", 1)[0])))[0]
                    if href
                    else "Section"
                )
            entries.append(_TocEntry(label=label, href=href, children=sub_entries))
        return entries

    return walk(nav_map)


def _document_toc_label(tree: etree._ElementTree, zip_path: str) -> str:
    root = tree.getroot()
    head = next((el for el in root.iter() if local_name(el.tag) == "head"), None)
    if head is not None:
        title_el = next((el for el in head.iter() if local_name(el.tag) == "title"), None)
        if title_el is not None:
            title_text = " ".join("".join(title_el.itertext()).split())
            if title_text:
                return title_text
    heading = _first_heading_text(root)
    if heading:
        return heading
    return posixpath.splitext(posixpath.basename(zip_path))[0] or "Section"


def _toc_entries_from_spine(
    spine: etree._Element | None,
    manifest_by_id: dict[str, etree._Element],
    nav_zip_path: str,
    opf_dir: str,
    files: Member,
    doc_trees: dict[str, etree._ElementTree],
) -> list[_TocEntry]:
    """Fallback TOC entries from spine itemrefs when NCX is missing or empty."""
    if spine is None:
        return []
    entries: list[_TocEntry] = []
    for itemref in spine.findall(f"{{{OPF_NS}}}itemref"):
        idref = itemref.get("idref")
        item = manifest_by_id.get(idref or "")
        if item is None or item.get("media-type") != "application/xhtml+xml":
            continue
        href = item.get("href") or ""
        zip_path = resolve_href(opf_dir, href)
        if zip_path not in files:
            continue
        tree = doc_trees.get(zip_path)
        label = (
            _document_toc_label(tree, zip_path)
            if tree is not None
            else posixpath.splitext(posixpath.basename(zip_path))[0]
        )
        entries.append(_TocEntry(label=label, href=relative_href(nav_zip_path, zip_path)))
    return entries


def _build_nav_document(entries: list[_TocEntry], language: str, book_title: str) -> bytes:
    """Serialize an EPUB 3.3 Navigation Document from TOC entries."""
    nsmap = {None: XHTML_NS, "epub": EPUB_NS}
    html_el = etree.Element(f"{{{XHTML_NS}}}html", nsmap=nsmap)
    html_el.set(f"{{{XML_NS}}}lang", language)
    html_el.set("lang", language)

    head = etree.SubElement(html_el, f"{{{XHTML_NS}}}head")
    meta = etree.SubElement(head, f"{{{XHTML_NS}}}meta")
    meta.set("charset", "utf-8")
    title = etree.SubElement(head, f"{{{XHTML_NS}}}title")
    title.text = book_title or "Table of Contents"

    body = etree.SubElement(html_el, f"{{{XHTML_NS}}}body")
    nav = etree.SubElement(body, f"{{{XHTML_NS}}}nav")
    nav.set(f"{{{EPUB_NS}}}type", "toc")
    nav.set("id", "toc")
    h1 = etree.SubElement(nav, f"{{{XHTML_NS}}}h1")
    h1.text = "Table of Contents"

    def populate_ol(parent: etree._Element, items: list[_TocEntry]) -> None:
        ol = etree.SubElement(parent, f"{{{XHTML_NS}}}ol")
        for entry in items:
            li = etree.SubElement(ol, f"{{{XHTML_NS}}}li")
            if entry.href:
                anchor = etree.SubElement(li, f"{{{XHTML_NS}}}a")
                anchor.set("href", entry.href)
                anchor.text = entry.label
            else:
                span = etree.SubElement(li, f"{{{XHTML_NS}}}span")
                span.text = entry.label
            if entry.children:
                populate_ol(li, entry.children)

    populate_ol(nav, entries)
    return etree.tostring(
        html_el,
        xml_declaration=True,
        encoding="utf-8",
        doctype="<!DOCTYPE html>",
        pretty_print=True,
    )


def _locate_ncx_item(
    spine: etree._Element | None, manifest: etree._Element
) -> etree._Element | None:
    items = manifest.findall(f"{{{OPF_NS}}}item")
    items_by_id = {item.get("id"): item for item in items if item.get("id")}
    if spine is not None:
        toc_id = (spine.get("toc") or "").strip()
        if toc_id:
            item = items_by_id.get(toc_id)
            if item is not None and item.get("media-type") == "application/x-dtbncx+xml":
                return item
            # Broken or non-NCX spine/@toc fails epubcheck; remove it when invalid.
            del spine.attrib["toc"]
    return next(
        (item for item in items if item.get("media-type") == "application/x-dtbncx+xml"),
        None,
    )


def upgrade_epub2_in_memory(
    opf_tree: etree._ElementTree, opf_path: str, files: Member
) -> UpgradeResult:
    """Transform an EPUB 2.0/2.0.1 package into a conformant EPUB 3.3 archive in memory."""
    root = opf_tree.getroot()
    source_version = root.get("version", "")
    metadata = root.find(f"{{{OPF_NS}}}metadata")
    manifest = root.find(f"{{{OPF_NS}}}manifest")
    spine = root.find(f"{{{OPF_NS}}}spine")
    if metadata is None:
        raise InputError("the package document has no <metadata>")
    if manifest is None:
        raise InputError("the package document has no <manifest>")

    opf_dir = posixpath.dirname(opf_path)
    result = UpgradeResult(source_version=source_version)

    # 1. OPF package & metadata cleanup.
    language, book_title = _upgrade_opf_metadata(root, metadata, manifest, opf_path)
    _clean_guide(root, files, opf_dir)

    # 2. Upgrade manifested XHTML documents to XHTML5.
    doc_trees: dict[str, etree._ElementTree] = {}
    doc_ids: dict[str, set[str]] = {}
    manifest_items = manifest.findall(f"{{{OPF_NS}}}item")
    manifest_by_id = {item.get("id"): item for item in manifest_items if item.get("id")}

    with MemberReader() as reader:
        for item in manifest_items:
            if item.get("media-type") != "application/xhtml+xml":
                continue
            href = item.get("href") or ""
            zip_path = resolve_href(opf_dir, href)
            raw = _read_member_bytes(files, zip_path, reader)
            if raw is None:
                continue
            upgraded, tree, recovered, reencoded, props = _upgrade_single_xhtml(
                raw, zip_path, language, book_title
            )
            files[zip_path] = upgraded
            doc_trees[zip_path] = tree
            doc_ids[zip_path] = element_ids(tree)
            result.upgraded_docs.append(zip_path)
            if recovered:
                result.recovered_docs.add(zip_path)
            if reencoded:
                result.reencoded_docs[zip_path] = reencoded
            for prop in sorted(props):
                _add_property(item, prop)

        # 3. Synthesize EPUB 3 Navigation Document if no manifest item already has properties="nav".
        existing_nav = next(
            (item for item in manifest_items if "nav" in (item.get("properties") or "").split()),
            None,
        )
        if existing_nav is None:
            reserved = {path.casefold() for path in files}
            reserved.update(
                resolve_href(opf_dir, item.get("href") or "").casefold()
                for item in manifest_items
                if item.get("href")
            )
            nav_href = free_resource_href(opf_dir, reserved, "nav.xhtml")
            nav_zip_path = resolve_href(opf_dir, nav_href)
            nav_id = free_id(_all_opf_ids(root), "nav")

            valid_targets = {
                resolve_href(opf_dir, item.get("href") or "")
                for item in manifest_items
                if item.get("href")
                and item.get("media-type") in {"application/xhtml+xml", "image/svg+xml"}
            }
            entries: list[_TocEntry] = []
            ncx_item = _locate_ncx_item(spine, manifest)
            if ncx_item is not None and ncx_item.get("href"):
                ncx_zip_path = resolve_href(opf_dir, ncx_item.get("href", ""))
                ncx_bytes = _read_member_bytes(files, ncx_zip_path, reader)
                if ncx_bytes is not None:
                    entries = _toc_entries_from_ncx(
                        ncx_bytes, ncx_zip_path, nav_zip_path, files, doc_ids, valid_targets
                    )
                elif spine is not None and spine.get("toc") == ncx_item.get("id"):
                    del spine.attrib["toc"]

            if not entries:
                entries = _toc_entries_from_spine(
                    spine, manifest_by_id, nav_zip_path, opf_dir, files, doc_trees
                )

            if entries:
                files[nav_zip_path] = _build_nav_document(entries, language, book_title)
                nav_el = etree.SubElement(manifest, f"{{{OPF_NS}}}item")
                nav_el.set("id", nav_id)
                nav_el.set("href", nav_href)
                nav_el.set("media-type", "application/xhtml+xml")
                nav_el.set("properties", "nav")
                result.nav_href = nav_href
                result.nav_zip_path = nav_zip_path
                result.synthesized_nav = True
        else:
            result.nav_href = existing_nav.get("href")
            if result.nav_href:
                result.nav_zip_path = resolve_href(opf_dir, result.nav_href)

    files[opf_path] = etree.tostring(opf_tree, xml_declaration=True, encoding="utf-8")
    return result
