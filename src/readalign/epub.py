"""Read an EPUB, find its readable text, and give every sentence an addressable fragment id.

Nothing here writes to the user's file: the package is loaded into memory, content documents are
modified in that copy, and :mod:`readalign.package` writes the result somewhere new.
"""

from __future__ import annotations

import fnmatch
import posixpath
import re
import zipfile
import zlib
from collections.abc import Collection
from dataclasses import dataclass, field
from urllib.parse import unquote

from lxml import etree

from .errors import DRMError, InputError
from .members import ArchiveMember, Member, open_archive
from .sentences import split_sentences
from .textnorm import split_raw_words

XHTML_NS = "http://www.w3.org/1999/xhtml"
OPF_NS = "http://www.idpf.org/2007/opf"
DC_NS = "http://purl.org/dc/elements/1.1/"
CONTAINER_NS = "urn:oasis:names:tc:opendocument:xmlns:container"
ENC_NS = "http://www.w3.org/2001/04/xmlenc#"
EPUB_NS = "http://www.idpf.org/2007/ops"

#: Encryption algorithms that mean "obfuscated font", not "DRM".
_FONT_OBFUSCATION = {
    "http://www.idpf.org/2008/embedding",
    "http://ns.adobe.com/pdf/enc#RC4SHA1",
}

_BLOCK_TAGS = {
    "address", "article", "aside", "blockquote", "body", "caption", "details", "dialog", "div",
    "dl", "dd", "dt", "fieldset", "figcaption", "figure", "footer", "form", "h1", "h2", "h3",
    "h4", "h5", "h6", "header", "hgroup", "li", "main", "nav", "ol", "p", "section", "table",
    "tbody", "td", "tfoot", "th", "thead", "tr", "ul",
}
_HEADING_TAGS = {"h1", "h2", "h3", "h4", "h5", "h6"}
_SKIP_TAGS = {"script", "style", "head", "title", "audio", "video", "iframe", "template"}
_ATOMIC_TAGS = {"svg", "math"}

#: epub:type values a reading system may let the user skip; copied onto the matching SMIL nodes.
SKIPPABLE_TYPES = {
    "footnote", "endnote", "note", "rearnote", "pagebreak", "noteref", "annotation", "sidebar",
}

#: XHTML elements a reading system may let the user escape out of, and the epub:type naming the
#: structure. The overlay mirrors these as nested seq elements, which is what escapability means.
ESCAPABLE_TAGS = {
    "table": "table",
    "tr": "table-row",
    "td": "table-cell",
    "th": "table-cell",
    "ol": "list",
    "ul": "list",
    "li": "list-item",
    "figure": "figure",
}

#: epub:type values that mark a reference, not narration. Their text is left out of the
#: sentence stream so a footnote marker cannot glue two sentences together.
_MARKER_TYPES = {"noteref", "pagebreak"}

_ID_SAFE = re.compile(r"[^A-Za-z0-9._-]")
_POSITION_STYLE_RE = re.compile(
    r"(?:^|;)\s*(?:position\s*:\s*(?:absolute|fixed)|left\s*:|right\s*:|top\s*:|bottom\s*:|transform\s*:)",
    re.IGNORECASE,
)
_CLOSING_PUNCT = frozenset(".,;:!?)]}»\u201d\u2019")
_OPENING_PUNCT = frozenset("([{\"\u00ab\u201c\u2018")


def _is_marker(element: etree._Element) -> bool:
    types = (element.get(f"{{{EPUB_NS}}}type") or "").split()
    return any(value in _MARKER_TYPES for value in types)


def local_name(tag: object) -> str:
    """The tag name without its namespace, or "" for comments and processing instructions."""
    if not isinstance(tag, str):
        return ""
    return tag.rsplit("}", 1)[-1]


def _namespace_of(element: etree._Element) -> str:
    tag = element.tag
    if isinstance(tag, str) and tag.startswith("{"):
        return tag[: tag.index("}") + 1]
    return ""


@dataclass(frozen=True)
class Structure:
    """One ancestor the overlay has to mirror, as a SMIL ``seq`` carrying these two values."""

    epub_type: str
    container_id: str


@dataclass
class Sentence:
    """One narratable unit of text and the fragment id a SMIL ``text`` element points at."""

    doc_index: int
    index: int
    fragment_id: str
    text: str
    words: list[str]
    #: Enclosing structures, outermost first, whether skippable or merely escapable.
    structure: tuple[Structure, ...] = ()
    #: True when the sentence comes from a heading element (h1-h6).
    is_heading: bool = False


@dataclass
class ContentDoc:
    manifest_id: str
    zip_path: str
    href: str
    tree: etree._ElementTree
    sentences: list[Sentence] = field(default_factory=list)
    recovered: bool = False
    reencoded_from: str | None = None

    def serialize(self) -> bytes:
        return etree.tostring(self.tree, xml_declaration=True, encoding="utf-8")


@dataclass
class ManifestItem:
    id: str
    href: str
    media_type: str
    properties: str | None
    element: etree._Element


def resolve_href(base_dir: str, href: str) -> str:
    """Resolve an archive-relative href (stripping any fragment) against ``base_dir``."""
    target = unquote(href.split("#", 1)[0])
    joined = posixpath.join(base_dir, target) if base_dir else target
    return posixpath.normpath(joined)


def free_id(taken: Collection[str], base: str) -> str:
    """Return ``base`` or ``base-N`` that does not collide with ``taken``."""
    if base not in taken:
        return base
    suffix = 2
    while f"{base}-{suffix}" in taken:
        suffix += 1
    return f"{base}-{suffix}"


def free_resource_href(opf_dir: str, reserved: set[str], href: str) -> str:
    """Return ``href`` or ``stem.N.ext`` whose resolved path is absent from ``reserved``."""
    stem, extension = posixpath.splitext(href)
    candidate = href
    suffix = 2
    while resolve_href(opf_dir, candidate).casefold() in reserved:
        candidate = f"{stem}.{suffix}{extension}"
        suffix += 1
    return candidate


@dataclass
class EpubPackage:
    source: str
    #: Every member of the input archive. Parsed ones hold bytes; the rest, which includes any
    #: audio a previous run embedded, are references copied through at write time.
    files: Member
    order: list[str]
    opf_path: str
    opf_tree: etree._ElementTree
    version: str
    manifest: dict[str, ManifestItem]
    spine_ids: list[str]
    docs: list[ContentDoc]
    source_epub_version: str = ""
    upgraded_from_epub2: bool = False
    fixed_layout: bool = False
    skipped_docs: list[str] = field(default_factory=list)
    unmatched_skip_docs: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.source_epub_version:
            self.source_epub_version = self.version

    @property
    def opf_dir(self) -> str:
        return posixpath.dirname(self.opf_path)

    def resolve(self, href: str) -> str:
        """Turn an href relative to the package document into a path inside the archive."""
        return resolve_href(self.opf_dir, href)

    def title(self) -> str | None:
        for element in self.opf_tree.getroot().iter(f"{{{DC_NS}}}title"):
            if element.text and element.text.strip():
                return element.text.strip()
        return None

    def language(self) -> str | None:
        for element in self.opf_tree.getroot().iter(f"{{{DC_NS}}}language"):
            if element.text and element.text.strip():
                return element.text.strip()
        return None


def _parse_xml(data: bytes, what: str) -> etree._ElementTree:
    parser = etree.XMLParser(resolve_entities=False, huge_tree=True)
    try:
        return etree.ElementTree(etree.fromstring(data, parser))
    except etree.XMLSyntaxError as exc:
        raise InputError(f"{what} is not well-formed XML: {exc}") from exc


def _decode_candidates(data: bytes) -> list[str]:
    match = re.search(rb'encoding=["\']([\w-]+)["\']', data[:200])
    declared = match[1].decode("ascii", "ignore") if match else None
    ordered = [declared, "utf-8", "utf-8-sig", "cp1252", "latin-1"]
    seen: list[str] = []
    for encoding in ordered:
        if encoding and encoding.lower() not in {item.lower() for item in seen}:
            seen.append(encoding)
    return seen


def _strip_declaration(text: str) -> bytes:
    return re.sub(r"^﻿?<\?xml[^>]*\?>", "", text, count=1).lstrip().encode("utf-8")


def parse_content_document(data: bytes, what: str) -> tuple[etree._ElementTree, bool, str | None]:
    """Parse an XHTML content document, surviving a mislabelled or broken encoding.

    Returns the tree, whether a recovering parse was needed, and the encoding that finally
    worked when it was not the declared one.
    """
    parser = etree.XMLParser(resolve_entities=False, huge_tree=True)
    try:
        return etree.ElementTree(etree.fromstring(data, parser)), False, None
    except etree.XMLSyntaxError:
        pass
    for encoding in _decode_candidates(data):
        try:
            text = data.decode(encoding)
        except (UnicodeDecodeError, LookupError):
            continue
        try:
            tree = etree.ElementTree(etree.fromstring(_strip_declaration(text), parser))
        except etree.XMLSyntaxError:
            continue
        return tree, False, encoding
    recovering = etree.XMLParser(resolve_entities=False, recover=True, huge_tree=True)
    for encoding in _decode_candidates(data):
        try:
            text = data.decode(encoding, errors="replace")
        except LookupError:
            continue
        root = etree.fromstring(_strip_declaration(text), recovering)
        if root is not None:
            return etree.ElementTree(root), True, encoding
    raise InputError(f"{what} could not be parsed as XHTML in any known encoding")


def _check_drm(files: dict[str, bytes]) -> None:
    if "META-INF/rights.xml" in files:
        raise DRMError("readalign does not handle DRM-protected files")
    encryption = files.get("META-INF/encryption.xml")
    if encryption is None:
        return
    try:
        root = etree.fromstring(encryption, etree.XMLParser(resolve_entities=False))
    except etree.XMLSyntaxError:
        raise DRMError("readalign does not handle DRM-protected files") from None
    for method in root.iter(f"{{{ENC_NS}}}EncryptionMethod"):
        if method.get("Algorithm") not in _FONT_OBFUSCATION:
            raise DRMError("readalign does not handle DRM-protected files")


def is_fixed_layout(opf_tree: etree._ElementTree) -> bool:
    """Return True if the package OPF declares rendition:layout as pre-paginated."""
    root = opf_tree.getroot()
    for element in root.iter(f"{{{OPF_NS}}}meta"):
        prop = (element.get("property") or "").strip().lower()
        if prop == "rendition:layout" and not element.get("refines"):
            return (element.text or "").strip().lower() == "pre-paginated"
    return False


def _matching_skip_patterns(
    item: ManifestItem, zip_path: str, patterns: tuple[str, ...]
) -> list[str]:
    if not patterns:
        return []
    href_raw = item.href.replace("\\", "/")
    href_decoded = unquote(href_raw)
    zip_norm = zip_path.replace("\\", "/")
    candidates = (
        href_raw.casefold(),
        href_decoded.casefold(),
        zip_norm.casefold(),
        posixpath.basename(href_decoded).casefold(),
        posixpath.basename(zip_norm).casefold(),
    )
    matched: list[str] = []
    for pattern in patterns:
        pat = pattern.replace("\\", "/").casefold()
        if any(fnmatch.fnmatchcase(candidate, pat) for candidate in candidates):
            matched.append(pattern)
    return matched


def load_epub(
    path: str,
    *,
    upgrade_epub2: bool = True,
    skip_docs: Collection[str] = (),
    language: str | None = None,
) -> EpubPackage:
    """Load an EPUB package (upgrading EPUB 2 in memory when allowed) and annotate its spine."""
    if path.lower().endswith(".acsm"):
        raise DRMError("readalign does not handle DRM-protected files")
    with open_archive(path) as archive:
        try:
            return _load_open(
                path,
                archive,
                upgrade_epub2=upgrade_epub2,
                skip_docs=skip_docs,
                language=language,
            )
        except (zipfile.BadZipFile, zlib.error, NotImplementedError, RuntimeError) as exc:
            # A corrupt member survives the central directory and only fails on read.
            raise InputError(f"{path} is not a readable EPUB: {exc}") from None


def _load_open(
    path: str,
    archive: zipfile.ZipFile,
    *,
    upgrade_epub2: bool = True,
    skip_docs: Collection[str] = (),
    language: str | None = None,
) -> EpubPackage:
    order = archive.namelist()
    files: Member = {
        name: ArchiveMember(path, name) for name in order if not name.endswith("/")
    }
    for name in files:
        if name.startswith("META-INF/"):
            files[name] = archive.read(name)

    _check_drm(files)

    container = files.get("META-INF/container.xml")
    if container is None:
        raise InputError(f"not an EPUB: {path} has no META-INF/container.xml")
    rootfiles = list(_parse_xml(container, "META-INF/container.xml")
                     .getroot().iter(f"{{{CONTAINER_NS}}}rootfile"))
    opf_path = next(
        (
            element.get("full-path")
            for element in rootfiles
            if element.get("media-type") == "application/oebps-package+xml"
            or (element.get("full-path") or "").endswith(".opf")
        ),
        None,
    )
    if not opf_path:
        raise InputError("META-INF/container.xml names no package document")
    if opf_path not in files:
        raise InputError(f"package document {opf_path} is missing from the archive")
    files[opf_path] = archive.read(opf_path)

    opf_tree = _parse_xml(files[opf_path], opf_path)
    root = opf_tree.getroot()
    source_version = root.get("version", "").strip()
    upgraded_from_epub2 = False
    upgrade_result = None
    if source_version.startswith("2") and upgrade_epub2:
        from .upgrade import upgrade_epub2_in_memory

        upgrade_result = upgrade_epub2_in_memory(opf_tree, opf_path, files)
        upgraded_from_epub2 = True
        version = root.get("version", "3.0")
    elif source_version.startswith("3"):
        version = source_version
    else:
        raise InputError(
            f"{path} is an EPUB {source_version or '2'} package; media overlays need EPUB 3. "
            "Convert it to EPUB 3 first (Calibre can do this)."
        )

    manifest: dict[str, ManifestItem] = {}
    for element in root.iter(f"{{{OPF_NS}}}item"):
        item_id = element.get("id")
        href = element.get("href")
        if item_id and href:
            manifest[item_id] = ManifestItem(
                id=item_id,
                href=href,
                media_type=element.get("media-type", ""),
                properties=element.get("properties"),
                element=element,
            )
    spine_ids = [
        element.get("idref")
        for element in root.iter(f"{{{OPF_NS}}}itemref")
        if element.get("idref")
    ]
    if not spine_ids:
        raise InputError(f"{path} has an empty spine")

    package = EpubPackage(
        source=path,
        files=files,
        order=order,
        opf_path=opf_path,
        opf_tree=opf_tree,
        version=version,
        manifest=manifest,
        spine_ids=spine_ids,
        docs=[],
        source_epub_version=source_version,
        upgraded_from_epub2=upgraded_from_epub2,
        fixed_layout=is_fixed_layout(opf_tree),
    )
    _load_documents(
        package, archive, upgrade_result=upgrade_result, skip_docs=skip_docs, language=language
    )
    if not package.docs:
        if package.skipped_docs:
            raise InputError(
                f"{path} has no XHTML content documents left after applying skip_docs"
            )
        raise InputError(f"{path} has no XHTML content documents in its spine")
    return package


def _load_documents(
    package: EpubPackage,
    archive: zipfile.ZipFile,
    *,
    upgrade_result=None,
    skip_docs: Collection[str] = (),
    language: str | None = None,
) -> None:
    recovered_docs = upgrade_result.recovered_docs if upgrade_result is not None else set()
    reencoded_docs = upgrade_result.reencoded_docs if upgrade_result is not None else {}
    effective_language = language if language is not None else package.language()
    patterns = tuple(pattern.strip() for pattern in skip_docs if pattern and pattern.strip())
    matched_patterns: set[str] = set()
    for item_id in package.spine_ids:
        item = package.manifest.get(item_id)
        if item is None or item.media_type != "application/xhtml+xml":
            continue
        zip_path = package.resolve(item.href)
        if zip_path not in package.files:
            continue
        hits = _matching_skip_patterns(item, zip_path, patterns)
        if hits:
            matched_patterns.update(hits)
            package.skipped_docs.append(item.href)
            continue
        existing = package.files[zip_path]
        data = existing if isinstance(existing, bytes) else archive.read(zip_path)
        package.files[zip_path] = data
        tree, recovered, encoding = parse_content_document(data, zip_path)
        doc_index = len(package.docs)
        doc = ContentDoc(
            manifest_id=item_id,
            zip_path=zip_path,
            href=item.href,
            tree=tree,
            recovered=recovered or (zip_path in recovered_docs),
            reencoded_from=encoding or reencoded_docs.get(zip_path),
        )
        doc.sentences = annotate_document(
            doc.tree, doc_index, fixed_layout=package.fixed_layout, language=effective_language
        )
        package.docs.append(doc)
    seen_unmatched: set[str] = set()
    for pattern in patterns:
        if pattern not in matched_patterns and pattern not in seen_unmatched:
            seen_unmatched.add(pattern)
            package.unmatched_skip_docs.append(pattern)


# --- sentence extraction and id assignment ---------------------------------------------------


@dataclass
class _Item:
    """One piece of a block's flat content: its own text, a child element, or a child's tail."""

    kind: str
    node: etree._Element
    text: str
    start: int

    @property
    def end(self) -> int:
        return self.start + len(self.text)


def _is_positioned(element: etree._Element) -> bool:
    style = element.get("style")
    return bool(style and _POSITION_STYLE_RE.search(style))


def _needs_separator(prev_text: str, next_text: str) -> bool:
    return bool(
        prev_text
        and next_text
        and not prev_text[-1].isspace()
        and not next_text[0].isspace()
        and next_text[0] not in _CLOSING_PUNCT
        and prev_text[-1] not in _OPENING_PUNCT
    )


def _should_insert_separator(
    prev_elem: etree._Element | None,
    curr_elem: etree._Element,
    prev_text: str,
    curr_text: str,
    *,
    fixed_layout: bool = False,
) -> bool:
    if prev_elem is None or not _needs_separator(prev_text, curr_text):
        return False
    if _is_positioned(prev_elem) or _is_positioned(curr_elem):
        return True
    return (
        fixed_layout
        and local_name(prev_elem.tag) == "span"
        and local_name(curr_elem.tag) == "span"
    )


def _element_text(element: etree._Element, *, fixed_layout: bool = False) -> str:
    """Return an element's text, separating adjacent positioned runs so words do not merge."""
    if not isinstance(element.tag, str):
        return ""
    parts: list[str] = []
    prev_elem: etree._Element | None = None
    prev_text = ""
    if element.text:
        parts.append(element.text)
        prev_text = element.text
    for child in element:
        if isinstance(child.tag, str):
            child_text = _element_text(child, fixed_layout=fixed_layout)
            if child_text:
                if _should_insert_separator(
                    prev_elem, child, prev_text, child_text, fixed_layout=fixed_layout
                ):
                    parts.append(" ")
                parts.append(child_text)
                prev_text = child_text
                prev_elem = child
        if child.tail:
            parts.append(child.tail)
            prev_text = child.tail
            prev_elem = None
    return "".join(parts)


def _collect_items(block: etree._Element, *, fixed_layout: bool = False) -> list[_Item]:
    items: list[_Item] = []
    position = 0
    prev_elem: etree._Element | None = None
    prev_text = ""
    if block.text:
        items.append(_Item("text", block, block.text, position))
        position += len(block.text)
        prev_text = block.text
    for child in block:
        if not isinstance(child.tag, str):
            if child.tail:
                items.append(_Item("text", child, child.tail, position))
                position += len(child.tail)
                prev_text = child.tail
                prev_elem = None
            continue
        skip = local_name(child.tag) in _SKIP_TAGS or _is_marker(child)
        text = "" if skip else _element_text(child, fixed_layout=fixed_layout)
        if text and _should_insert_separator(
            prev_elem, child, prev_text, text, fixed_layout=fixed_layout
        ):
            items.append(_Item("sep", child, " ", position))
            position += 1
        items.append(_Item("elem", child, text, position))
        position += len(text)
        if text:
            prev_text = text
            prev_elem = child
        if child.tail:
            items.append(_Item("text", child, child.tail, position))
            position += len(child.tail)
            prev_text = child.tail
            prev_elem = None
    return items


def _piece_text(piece: str | etree._Element) -> str:
    """The narratable text of one child or text fragment, empty for anything not read aloud."""
    if isinstance(piece, str):
        return piece
    if not isinstance(piece.tag, str):
        return ""
    if local_name(piece.tag) in _SKIP_TAGS or _is_marker(piece):
        return ""
    return "".join(piece.itertext())


def _blocks_and_loose_runs(element: etree._Element) -> list[etree._Element]:
    """The block children of ``element``, in order, with a holder for each run of text beside them.

    Text sitting directly in ``<li>one<ol>…</ol></li>`` belongs to no block of its own, and
    without a holder the walk descends past it and the narration skips it. A run that is already
    a single element is used as it stands, so the markup only gains a span for bare text.
    """
    pieces: list[str | etree._Element] = []
    if element.text:
        pieces.append(element.text)
    for child in element:
        pieces.append(child)
        if child.tail:
            pieces.append(child.tail)

    namespace = _namespace_of(element)
    sequence: list[str | etree._Element] = []
    blocks: list[etree._Element] = []
    run: list[str | etree._Element] = []

    def flush() -> None:
        if any(_piece_text(piece).strip() for piece in run):
            carriers = [piece for piece in run if not isinstance(piece, str)]
            bare = any(isinstance(piece, str) and piece.strip() for piece in run)
            if len(carriers) == 1 and not bare:
                blocks.append(carriers[0])
                sequence.extend(run)
            else:
                span = etree.Element(f"{namespace}span")
                _fill(span, list(run))
                blocks.append(span)
                sequence.append(span)
        else:
            sequence.extend(run)
        run.clear()

    for piece in pieces:
        if not isinstance(piece, str) and local_name(piece.tag) in _BLOCK_TAGS:
            flush()
            sequence.append(piece)
            blocks.append(piece)
        else:
            run.append(piece)
    flush()
    _fill(element, sequence)
    return blocks


def _iter_text_blocks(element: etree._Element):
    """Yield the deepest elements that hold running text, skipping non-readable subtrees."""
    tag = local_name(element.tag)
    if tag in _SKIP_TAGS or tag in _ATOMIC_TAGS:
        return
    has_blocks = any(
        isinstance(child.tag, str) and local_name(child.tag) in _BLOCK_TAGS for child in element
    )
    if not has_blocks:
        if "".join(element.itertext()).strip():
            yield element
        return
    for block in _blocks_and_loose_runs(element):
        if local_name(block.tag) in _BLOCK_TAGS:
            yield from _iter_text_blocks(block)
        else:
            yield block


def _snap_to_elements(boundaries: list[int], items: list[_Item]) -> list[int]:
    """Move split points that land inside a child element out to that element's edge.

    A sentence starting or ending inside ``<i>…</i>`` cannot be wrapped in a single span without
    breaking the markup, so it merges with its neighbour instead.
    """
    snapped: list[int] = []
    for boundary in boundaries:
        for item in items:
            if item.kind == "elem" and item.start < boundary < item.end:
                boundary = item.end
                break
        if not snapped or boundary > snapped[-1]:
            snapped.append(boundary)
    return snapped


def element_ids(node: etree._Element | etree._ElementTree) -> set[str]:
    """Every id already in a tree or element, so generated ones never collide with them."""
    root = node.getroot() if isinstance(node, etree._ElementTree) else node
    return {
        element.get("id")
        for element in root.iter()
        if isinstance(element.tag, str) and element.get("id")
    }


def _unique_id(candidate: str, taken: set[str]) -> str:
    identifier = free_id(taken, _ID_SAFE.sub("-", candidate))
    taken.add(identifier)
    return identifier


def _slice_items(items: list[_Item], start: int, end: int) -> list[str | etree._Element]:
    """The content of character range ``[start, end)`` as text fragments and whole elements."""
    pieces: list[str | etree._Element] = []
    for item in items:
        if item.kind == "sep":
            continue
        if item.start == item.end:
            # An element contributing no text (a note marker, a page break) has no range to
            # overlap, so it is placed by position instead. Without this it falls between two
            # slices and is dropped.
            if item.kind == "elem" and start <= item.start < end:
                pieces.append(item.node)
            continue
        if item.end <= start or item.start >= end:
            continue
        if item.kind == "elem":
            pieces.append(item.node)
        else:
            pieces.append(
                item.text[max(0, start - item.start): min(len(item.text), end - item.start)]
            )
    return pieces


def _fill(container: etree._Element, pieces: list[str | etree._Element]) -> None:
    container.text = None
    for child in list(container):
        container.remove(child)
    for piece in pieces:
        if isinstance(piece, str):
            if not piece:
                continue
            if len(container):
                container[-1].tail = (container[-1].tail or "") + piece
            else:
                container.text = (container.text or "") + piece
        else:
            piece.tail = None
            container.append(piece)


def _structure_type(element: etree._Element) -> str | None:
    """The epub:type for the seq mirroring this element, or None if it needs no seq of its own."""
    for value in (element.get(f"{{{EPUB_NS}}}type") or "").split():
        if value in SKIPPABLE_TYPES:
            return value
    return ESCAPABLE_TAGS.get(local_name(element.tag))


def _structure_chain(
    block: etree._Element, body: etree._Element, label: int, taken: set[str], groups: int
) -> tuple[tuple[Structure, ...], int]:
    """Structures enclosing one block, outermost first, giving each an id where it has none."""
    chain: list[Structure] = []
    node: etree._Element | None = block
    while node is not None and node is not body and isinstance(node.tag, str):
        epub_type = _structure_type(node)
        if epub_type is not None:
            identifier = node.get("id")
            if not identifier:
                groups += 1
                identifier = _unique_id(f"ra-{label}-group-{groups}", taken)
                node.set("id", identifier)
            chain.append(Structure(epub_type, identifier))
        node = node.getparent()
    chain.reverse()
    return tuple(chain), groups


def _is_heading_block(block: etree._Element, body: etree._Element) -> bool:
    """Return True when ``block`` is a heading element (h1-h6) or sits inside one."""
    node: etree._Element | None = block
    while node is not None and node is not body and isinstance(node.tag, str):
        if local_name(node.tag).lower() in _HEADING_TAGS:
            return True
        node = node.getparent()
    return False


def _rewrite_block(
    block: etree._Element,
    items: list[_Item],
    units: list[tuple[int, int]],
    label: int,
    counter: int,
    taken: set[str],
) -> tuple[list[tuple[str, str]], int]:
    """Give every unit in ``block`` an id, wrapping in spans only where one is needed."""
    total = items[-1].end if items else 0
    joined = "".join(item.text for item in items)
    results: list[tuple[str, str]] = []
    if len(units) == 1 and not joined[: units[0][0]].strip() and not joined[units[0][1]:].strip():
        identifier = block.get("id")
        if not identifier:
            counter += 1
            identifier = _unique_id(f"ra-{label}-{counter}", taken)
            block.set("id", identifier)
        return [(identifier, joined[units[0][0]: units[0][1]])], counter

    # Detaching children first means moving them into spans cannot disturb the sibling walk.
    children = list(block)
    for child in children:
        block.remove(child)

    sequence: list[str | etree._Element] = []
    cursor = 0
    namespace = _namespace_of(block)
    for start, end in units:
        sequence.extend(_slice_items(items, cursor, start))
        pieces = _slice_items(items, start, end)
        single = pieces[0] if len(pieces) == 1 else None
        if single is not None and not isinstance(single, str) and single.get("id"):
            identifier = single.get("id")
            single.tail = None
            sequence.append(single)
        else:
            counter += 1
            identifier = _unique_id(f"ra-{label}-{counter}", taken)
            span = etree.Element(f"{namespace}span")
            span.set("id", identifier)
            _fill(span, pieces)
            sequence.append(span)
        results.append((identifier, joined[start:end]))
        cursor = end
    # total + 1 so a zero-length element sitting at the very end of the block is kept.
    sequence.extend(_slice_items(items, cursor, total + 1))
    _fill(block, sequence)
    return results, counter


def annotate_document(
    tree: etree._ElementTree,
    doc_index: int,
    *,
    fixed_layout: bool = False,
    language: str | None = None,
) -> list[Sentence]:
    """Split a content document into sentences and ensure each one has a fragment id.

    ``doc_index`` is the document's position in the spine, counted from zero, and is what
    ``package.docs`` is indexed by. Generated ids count from one, so the first document's
    sentences read ``ra-1-1`` rather than ``ra-0-1``.
    """
    label = doc_index + 1
    taken = element_ids(tree)
    root = tree.getroot()
    body = next((element for element in root.iter() if local_name(element.tag) == "body"), root)
    sentences: list[Sentence] = []
    counter = 0
    groups = 0
    for block in list(_iter_text_blocks(body)):
        items = _collect_items(block, fixed_layout=fixed_layout)
        joined = "".join(item.text for item in items)
        ranges = split_sentences(joined, language=language)
        if not ranges:
            continue
        boundaries = _snap_to_elements([end for _, end in ranges[:-1]], items)
        units: list[tuple[int, int]] = []
        cursor = ranges[0][0]
        for boundary in [*boundaries, ranges[-1][1]]:
            if boundary <= cursor:
                continue
            # Keep the whitespace between sentences outside the spans so a highlight starts
            # on the first letter rather than on the gap after the previous sentence.
            start = cursor
            while start < boundary and joined[start].isspace():
                start += 1
            end = boundary
            while end > start and joined[end - 1].isspace():
                end -= 1
            if end > start:
                units.append((start, end))
            cursor = boundary
        if not units:
            continue
        structure, groups = _structure_chain(block, body, label, taken, groups)
        is_heading = _is_heading_block(block, body)
        produced, counter = _rewrite_block(block, items, units, label, counter, taken)
        for identifier, text in produced:
            words = split_raw_words(text, language=language)
            if not words:
                continue
            sentences.append(
                Sentence(
                    doc_index=doc_index,
                    index=len(sentences),
                    fragment_id=identifier,
                    text=" ".join(text.split()),
                    words=words,
                    structure=structure,
                    is_heading=is_heading,
                )
            )
    return sentences
