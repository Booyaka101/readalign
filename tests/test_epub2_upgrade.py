"""Automatic in-memory EPUB 2 to EPUB 3.3 upgrade tests."""

from __future__ import annotations

import json
import re
import shutil
import zipfile
from pathlib import Path

import pytest
from lxml import etree

from conftest import build_epub, speak
from readalign.cli import check_epub, main
from readalign.epub import DC_NS, EPUB_NS, OPF_NS, XHTML_NS, load_epub, local_name
from readalign.errors import InputError
from readalign.upgrade import XML_NS, upgrade_epub2_in_memory
from readalign.verify import find_epubcheck

has_ffmpeg = shutil.which("ffmpeg") and shutil.which("ffprobe")
AESOP_DIR = Path(__file__).resolve().parent.parent / "examples" / "aesop"

_TINY_PNG = (
    b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
    b"\x08\x06\x00\x00\x00\x1f\x15\xc4\x89\x00\x00\x00\nIDATx\x9cc\x00\x01"
    b"\x00\x00\x05\x00\x01\r\n-\xb4\x00\x00\x00\x00IEND\xaeB`\x82"
)

_CONTAINER_OEBPS = """<?xml version="1.0" encoding="UTF-8"?>
<container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">
  <rootfiles>
    <rootfile full-path="OEBPS/content.opf" media-type="application/oebps-package+xml"/>
  </rootfiles>
</container>
"""


def _write_zip(path: Path, members: dict[str, bytes | str]) -> str:
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        info = zipfile.ZipInfo("mimetype")
        info.compress_type = zipfile.ZIP_STORED
        archive.writestr(info, b"application/epub+zip")
        for name, data in members.items():
            if name == "mimetype":
                continue
            archive.writestr(name, data.encode("utf-8") if isinstance(data, str) else data)
    return str(path)


def _make_rich_epub2(path: Path) -> str:
    """Build a realistic EPUB 2.0.1 book with nested NCX, legacy metadata, and XHTML 1.1 markup."""
    opf = """<?xml version="1.0" encoding="UTF-8"?>
<package xmlns="http://www.idpf.org/2007/opf" version="2.0.1" unique-identifier="BookId">
  <metadata xmlns:dc="http://purl.org/dc/elements/1.1/" xmlns:opf="http://www.idpf.org/2007/opf">
    <dc:title>Twenty Thousand Leagues</dc:title>
    <dc:creator opf:role="aut" opf:file-as="Verne, Jules">Jules Verne</dc:creator>
    <dc:contributor id="tr1" opf:role="trl" opf:file-as="Mercier, Lewis">
      Lewis Mercier
    </dc:contributor>
    <dc:language>en-GB</dc:language>
    <dc:identifier id="BookId" opf:scheme="ISBN">978-0-00-000000-0</dc:identifier>
    <dc:date opf:event="publication">1870-01-01</dc:date>
    <dc:date opf:event="modification">1871-05-01</dc:date>
    <meta name="cover" content="cover-img"/>
  </metadata>
  <manifest>
    <item id="ncx" href="ncx/toc.ncx" media-type="application/x-dtbncx+xml"/>
    <item id="cover-img" href="images/cover.png" media-type="image/png"/>
    <item id="ch1" href="Text/ch1.xhtml" media-type="application/xhtml+xml"/>
    <item id="ch2" href="Text/ch2.xhtml" media-type="application/xhtml+xml"/>
  </manifest>
  <spine toc="ncx">
    <itemref idref="ch1"/>
    <itemref idref="ch2"/>
  </spine>
  <guide>
    <reference type="text" title="Start" href="Text/ch1.xhtml"/>
    <reference type="cover" title="Missing Cover" href="Text/missing-cover.xhtml"/>
  </guide>
</package>
"""
    ncx = """<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE ncx PUBLIC "-//NISO//DTD ncx 2005-1//EN" "http://www.daisy.org/z3986/2005/ncx-2005-1.dtd">
<ncx xmlns="http://www.daisy.org/z3986/2005/ncx/" version="2005-1">
  <head><meta name="dtb:uid" content="978-0-00-000000-0"/></head>
  <docTitle><text>Twenty Thousand Leagues</text></docTitle>
  <navMap>
    <navPoint id="np-1" playOrder="1">
      <navLabel><text>Part One</text></navLabel>
      <content src="../Text/ch1.xhtml"/>
      <navPoint id="np-1-1" playOrder="2">
        <navLabel><text>A Shifting Reef</text></navLabel>
        <content src="../Text/ch1.xhtml#sec1"/>
      </navPoint>
    </navPoint>
    <navPoint id="np-2" playOrder="3">
      <navLabel><text>Part Two</text></navLabel>
      <content src="../Text/ch2.xhtml"/>
    </navPoint>
  </navMap>
</ncx>
"""
    ch1 = """<?xml version="1.0" encoding="utf-8"?>
<!DOCTYPE html PUBLIC "-//W3C//DTD XHTML 1.1//EN"
  "http://www.w3.org/TR/xhtml11/DTD/xhtml11.dtd">
<html xmlns="http://www.w3.org/1999/xhtml">
<head>
  <meta http-equiv="Content-Type" content="application/xhtml+xml; charset=iso-8859-1"/>
  <title>Chapter One</title>
</head>
<body bgcolor="#ffffff">
  <center><h1><a name="sec1"></a>Chapter&nbsp;One</h1></center>
  <p align="center">
    <font face="serif" size="3">The year 1866&mdash;was marked by a <big>bizarre</big>
    development.</font>
  </p>
  <p>We heard &ldquo;rumours&rdquo; &amp; saw <tt>signals</tt>,
    <strike>old</strike> <acronym title="Nautilus">NT</acronym>.</p>
  <table border="1" cellpadding="4"><tr><td align="left">Log entry one.</td></tr></table>
  <p><img src="../images/cover.png"/></p>
</body>
</html>
"""
    ch2 = """<?xml version="1.0" encoding="utf-8"?>
<!DOCTYPE html PUBLIC "-//W3C//DTD XHTML 1.1//EN"
  "http://www.w3.org/TR/xhtml11/DTD/xhtml11.dtd">
<html xmlns="http://www.w3.org/1999/xhtml">
<head>
  <title>Chapter Two</title>
</head>
<body>
  <h1 id="dup">Chapter Two</h1>
  <p><a name="dup"></a><center>Pro and con&rsquo;s debate began.</center></p>
</body>
</html>
"""
    return _write_zip(
        path,
        {
            "META-INF/container.xml": _CONTAINER_OEBPS,
            "OEBPS/content.opf": opf,
            "OEBPS/ncx/toc.ncx": ncx,
            "OEBPS/images/cover.png": _TINY_PNG,
            "OEBPS/Text/ch1.xhtml": ch1,
            "OEBPS/Text/ch2.xhtml": ch2,
        },
    )


def test_rich_epub2_upgrades_metadata_ncx_and_xhtml5_in_memory(tmp_path):
    epub_path = Path(tmp_path / "classic.epub")
    _make_rich_epub2(epub_path)
    original_bytes = epub_path.read_bytes()

    package = load_epub(str(epub_path))

    # Input file on disk is untouched.
    assert epub_path.read_bytes() == original_bytes
    assert package.version == "3.0"
    assert package.source_epub_version == "2.0.1"
    assert package.upgraded_from_epub2 is True

    root = package.opf_tree.getroot()
    assert root.get("version") == "3.0"
    assert root.get("unique-identifier") == "BookId"

    # Metadata cleanup: dcterms:modified, cover-image, opf:* removed and role/file-as refined.
    metadata = root.find(f"{{{OPF_NS}}}metadata")
    modified = [
        meta.text
        for meta in metadata.findall(f"{{{OPF_NS}}}meta")
        if meta.get("property") == "dcterms:modified"
    ]
    assert len(modified) == 1
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z", modified[0])

    # <meta name="cover"> converted to properties="cover-image" on cover-img and removed.
    assert not any(
        (meta.get("name") or "").lower() == "cover"
        for meta in metadata.findall(f"{{{OPF_NS}}}meta")
    )
    assert "cover-image" in (package.manifest["cover-img"].properties or "").split()

    # No legacy opf:* attributes remain on any <dc:*> element.
    for elem in metadata:
        if isinstance(elem.tag, str) and elem.tag.startswith(f"{{{DC_NS}}}"):
            assert not any(attr.startswith(f"{{{OPF_NS}}}") for attr in elem.attrib)

    # opf:role and opf:file-as migrated to EPUB 3 refinements.
    creator = metadata.find(f"{{{DC_NS}}}creator")
    creator_id = creator.get("id")
    assert creator_id
    refinements = {
        (meta.get("refines"), meta.get("property")): (meta.text, meta.get("scheme"))
        for meta in metadata.findall(f"{{{OPF_NS}}}meta")
        if meta.get("refines")
    }
    assert refinements[(f"#{creator_id}", "role")] == ("aut", "marc:relators")
    assert refinements[(f"#{creator_id}", "file-as")] == ("Verne, Jules", None)
    assert refinements[("#tr1", "role")] == ("trl", "marc:relators")
    assert refinements[("#tr1", "file-as")] == ("Mercier, Lewis", None)

    # Multiple dc:date collapsed to publication date.
    dates = metadata.findall(f"{{{DC_NS}}}date")
    assert len(dates) == 1
    assert dates[0].text == "1870-01-01"

    # Broken <guide> reference dropped, valid reference preserved.
    refs = root.findall(f".//{{{OPF_NS}}}guide/{{{OPF_NS}}}reference")
    assert [ref.get("href") for ref in refs] == ["Text/ch1.xhtml"]

    # Navigation Document synthesized and toc.ncx kept in manifest.
    assert "ncx" in package.manifest
    assert package.manifest["ncx"].media_type == "application/x-dtbncx+xml"
    nav_items = [
        item for item in package.manifest.values()
        if "nav" in (item.properties or "").split()
    ]
    assert len(nav_items) == 1
    nav_item = nav_items[0]
    assert nav_item.href == "nav.xhtml"
    nav_bytes = package.files["OEBPS/nav.xhtml"]
    assert isinstance(nav_bytes, bytes)
    assert b"<!DOCTYPE html>" in nav_bytes
    nav_root = etree.fromstring(nav_bytes)
    assert nav_root.get(f"{{{XML_NS}}}lang") == "en-GB"
    toc = nav_root.find(f".//{{{XHTML_NS}}}nav[@{{{EPUB_NS}}}type='toc']")
    assert toc is not None
    assert toc.get("id") == "toc"
    top_ol = toc.find(f"{{{XHTML_NS}}}ol")
    top_lis = top_ol.findall(f"{{{XHTML_NS}}}li")
    assert len(top_lis) == 2
    assert top_lis[0].find(f"{{{XHTML_NS}}}a").get("href") == "Text/ch1.xhtml"
    assert top_lis[0].find(f"{{{XHTML_NS}}}a").text == "Part One"
    nested_a = top_lis[0].find(f"{{{XHTML_NS}}}ol/{{{XHTML_NS}}}li/{{{XHTML_NS}}}a")
    assert nested_a.get("href") == "Text/ch1.xhtml#sec1"
    assert nested_a.text == "A Shifting Reef"
    assert top_lis[1].find(f"{{{XHTML_NS}}}a").get("href") == "Text/ch2.xhtml"

    # XHTML5 upgrade checks on chapter 1 and chapter 2.
    ch1_bytes = package.docs[0].serialize()
    assert b"<!DOCTYPE html>" in ch1_bytes
    assert b"http-equiv" not in ch1_bytes.lower()
    assert b'charset="utf-8"' in ch1_bytes
    assert b"&nbsp;" not in ch1_bytes
    assert b"&mdash;" not in ch1_bytes
    assert b"&ldquo;" not in ch1_bytes
    ch1_root = package.docs[0].tree.getroot()
    assert ch1_root.tag == f"{{{XHTML_NS}}}html"
    assert ch1_root.nsmap[None] == XHTML_NS
    assert ch1_root.nsmap["epub"] == EPUB_NS
    assert ch1_root.get(f"{{{XML_NS}}}lang") == "en-GB"
    assert any(el.get("id") == "sec1" for el in ch1_root.iter())
    assert not any(el.get("name") for el in ch1_root.iter() if local_name(el.tag) == "a")
    for obsolete_tag in ("center", "font", "tt", "big", "strike", "acronym"):
        assert not any(local_name(el.tag) == obsolete_tag for el in ch1_root.iter())
    table = next(el for el in ch1_root.iter() if local_name(el.tag) == "table")
    assert "border" not in table.attrib and "cellpadding" not in table.attrib
    img = next(el for el in ch1_root.iter() if local_name(el.tag) == "img")
    assert img.get("alt") == ""

    # Visible text tokens preserved (including resolved Unicode entities).
    ch1_text = " ".join("".join(ch1_root.itertext()).split())
    assert "Chapter One" in ch1_text
    assert "The year 1866\u2014was marked by a bizarre development." in ch1_text
    assert "We heard \u201crumours\u201d & saw signals, old NT." in ch1_text
    assert "Log entry one." in ch1_text

    # Colliding <a name="dup"> gets unique id "dup-2", and <center> inside <p> becomes <span>.
    ch2_root = package.docs[1].tree.getroot()
    ids_ch2 = [el.get("id") for el in ch2_root.iter() if el.get("id")]
    assert "dup" in ids_ch2
    assert "dup-2" in ids_ch2
    assert len(ids_ch2) == len(set(ids_ch2))
    assert not any(local_name(el.tag) == "center" for el in ch2_root.iter())
    ch2_text = " ".join("".join(ch2_root.itertext()).split())
    assert "Pro and con\u2019s debate began." in ch2_text


def test_missing_or_empty_ncx_synthesizes_toc_from_spine_titles_and_headings(tmp_path):
    opf = """<?xml version="1.0" encoding="UTF-8"?>
<package xmlns="http://www.idpf.org/2007/opf" version="2.0" unique-identifier="uid">
  <metadata xmlns:dc="http://purl.org/dc/elements/1.1/">
    <dc:identifier id="uid">urn:uuid:no-ncx</dc:identifier>
    <dc:title>No NCX Book</dc:title>
    <dc:language>en</dc:language>
  </metadata>
  <manifest>
    <item id="c1" href="ch1.xhtml" media-type="application/xhtml+xml"/>
    <item id="c2" href="ch2.xhtml" media-type="application/xhtml+xml"/>
  </manifest>
  <spine>
    <itemref idref="c1"/>
    <itemref idref="c2"/>
  </spine>
</package>
"""
    ch1 = (
        '<html xmlns="http://www.w3.org/1999/xhtml">'
        "<head><title>Title From Head</title></head>"
        "<body><p>Opening paragraph of chapter one.</p></body></html>"
    )
    ch2 = (
        '<html xmlns="http://www.w3.org/1999/xhtml">'
        "<head><title>   </title></head>"
        "<body><h2>Heading From Body</h2><p>Second chapter body text.</p></body></html>"
    )
    path = _write_zip(
        tmp_path / "noncx.epub",
        {
            "META-INF/container.xml": _CONTAINER_OEBPS,
            "OEBPS/content.opf": opf,
            "OEBPS/ch1.xhtml": ch1,
            "OEBPS/ch2.xhtml": ch2,
        },
    )

    package = load_epub(path)
    nav_item = next(
        item for item in package.manifest.values()
        if "nav" in (item.properties or "").split()
    )
    nav_root = etree.fromstring(package.files[package.resolve(nav_item.href)])
    xpath = f".//{{{XHTML_NS}}}nav/{{{XHTML_NS}}}ol/{{{XHTML_NS}}}li/{{{XHTML_NS}}}a"
    links = [(a.get("href"), a.text) for a in nav_root.findall(xpath)]
    assert links == [
        ("ch1.xhtml", "Title From Head"),
        ("ch2.xhtml", "Heading From Body"),
    ]


def test_empty_ncx_navmap_falls_back_to_spine(tmp_path):
    opf = """<?xml version="1.0" encoding="UTF-8"?>
<package xmlns="http://www.idpf.org/2007/opf" version="2.0" unique-identifier="uid">
  <metadata xmlns:dc="http://purl.org/dc/elements/1.1/">
    <dc:identifier id="uid">urn:uuid:empty-ncx</dc:identifier>
    <dc:title>Empty NCX</dc:title>
    <dc:language>en</dc:language>
  </metadata>
  <manifest>
    <item id="ncx" href="toc.ncx" media-type="application/x-dtbncx+xml"/>
    <item id="c1" href="ch1.xhtml" media-type="application/xhtml+xml"/>
  </manifest>
  <spine toc="ncx">
    <itemref idref="c1"/>
  </spine>
</package>
"""
    ncx = '<ncx xmlns="http://www.daisy.org/z3986/2005/ncx/" version="2005-1"><navMap/></ncx>'
    ch1 = (
        '<html xmlns="http://www.w3.org/1999/xhtml">'
        "<head></head><body><h1>Fallback Heading</h1><p>Some text.</p></body></html>"
    )
    path = _write_zip(
        tmp_path / "emptyncx.epub",
        {
            "META-INF/container.xml": _CONTAINER_OEBPS,
            "OEBPS/content.opf": opf,
            "OEBPS/toc.ncx": ncx,
            "OEBPS/ch1.xhtml": ch1,
        },
    )
    package = load_epub(path)
    nav_item = next(
        item for item in package.manifest.values()
        if "nav" in (item.properties or "").split()
    )
    nav_root = etree.fromstring(package.files[package.resolve(nav_item.href)])
    links = [a.text for a in nav_root.findall(f".//{{{XHTML_NS}}}a")]
    assert links == ["Fallback Heading"]


def test_existing_nav_xhtml_avoids_path_and_id_collisions(tmp_path):
    opf = """<?xml version="1.0" encoding="UTF-8"?>
<package xmlns="http://www.idpf.org/2007/opf" version="2.0" unique-identifier="uid">
  <metadata xmlns:dc="http://purl.org/dc/elements/1.1/">
    <dc:identifier id="uid">urn:uuid:collision</dc:identifier>
    <dc:title>Collision Book</dc:title>
    <dc:language>en</dc:language>
  </metadata>
  <manifest>
    <item id="nav" href="nav.xhtml" media-type="application/xhtml+xml"/>
    <item id="c1" href="ch1.xhtml" media-type="application/xhtml+xml"/>
  </manifest>
  <spine>
    <itemref idref="nav"/>
    <itemref idref="c1"/>
  </spine>
</package>
"""
    existing_nav = (
        '<html xmlns="http://www.w3.org/1999/xhtml">'
        "<head><title>Navigation Notes</title></head>"
        "<body><p>Original nav chapter content.</p></body></html>"
    )
    ch1 = (
        '<html xmlns="http://www.w3.org/1999/xhtml">'
        "<head><title>Chapter One</title></head>"
        "<body><p>Main story sentence.</p></body></html>"
    )
    path = _write_zip(
        tmp_path / "collide.epub",
        {
            "META-INF/container.xml": _CONTAINER_OEBPS,
            "OEBPS/content.opf": opf,
            "OEBPS/nav.xhtml": existing_nav,
            "OEBPS/ch1.xhtml": ch1,
        },
    )

    package = load_epub(path)
    nav_items = [
        item for item in package.manifest.values()
        if "nav" in (item.properties or "").split()
    ]
    assert len(nav_items) == 1
    assert nav_items[0].id == "nav-2"
    assert nav_items[0].href == "nav.2.xhtml"
    assert "OEBPS/nav.2.xhtml" in package.files
    # Original nav.xhtml spine item stays intact.
    assert "Original nav chapter content." in package.docs[0].sentences[0].text


def test_existing_nav_property_is_preserved_without_duplicating(tmp_path):
    opf = """<?xml version="1.0" encoding="UTF-8"?>
<package xmlns="http://www.idpf.org/2007/opf" version="2.0" unique-identifier="uid">
  <metadata xmlns:dc="http://purl.org/dc/elements/1.1/">
    <dc:identifier id="uid">urn:uuid:has-nav</dc:identifier>
    <dc:title>Hybrid Book</dc:title>
    <dc:language>en</dc:language>
  </metadata>
  <manifest>
    <item id="toc" href="toc.xhtml" media-type="application/xhtml+xml" properties="nav"/>
    <item id="c1" href="ch1.xhtml" media-type="application/xhtml+xml"/>
  </manifest>
  <spine><itemref idref="c1"/></spine>
</package>
"""
    toc = (
        '<html xmlns="http://www.w3.org/1999/xhtml" xmlns:epub="http://www.idpf.org/2007/ops">'
        '<head><title>TOC</title></head><body>'
        '<nav epub:type="toc"><ol><li><a href="ch1.xhtml">One</a></li></ol></nav>'
        "</body></html>"
    )
    ch1 = (
        '<html xmlns="http://www.w3.org/1999/xhtml">'
        "<head><title>One</title></head><body><p>Body text here.</p></body></html>"
    )
    path = _write_zip(
        tmp_path / "hybrid.epub",
        {
            "META-INF/container.xml": _CONTAINER_OEBPS,
            "OEBPS/content.opf": opf,
            "OEBPS/toc.xhtml": toc,
            "OEBPS/ch1.xhtml": ch1,
        },
    )
    package = load_epub(path)
    nav_items = [
        item for item in package.manifest.values()
        if "nav" in (item.properties or "").split()
    ]
    assert [item.id for item in nav_items] == ["toc"]
    assert "OEBPS/nav.xhtml" not in package.files


def test_no_upgrade_epub2_flag_refuses_epub2(tmp_path, capsys):
    path = build_epub(str(tmp_path / "old.epub"), version="2.0")
    out = tmp_path / "out.epub"
    code = main([
        "build", "--audio", str(tmp_path), "--epub", path, "--out", str(out),
        "--no-upgrade-epub2", "--dry-run",
    ])
    assert code == 1
    assert "EPUB 3" in capsys.readouterr().err
    assert not out.exists()


@pytest.mark.parametrize("version", ["1.0", ""])
def test_unsupported_epub_versions_are_still_refused(tmp_path, version):
    path = build_epub(str(tmp_path / "weird.epub"), version=version)
    with pytest.raises(InputError, match="EPUB 3"):
        load_epub(path, upgrade_epub2=True)


def test_direct_upgrade_synthesizes_missing_required_dc_elements():
    opf_xml = b"""<?xml version="1.0" encoding="UTF-8"?>
<package xmlns="http://www.idpf.org/2007/opf" version="2.0">
  <metadata xmlns:dc="http://purl.org/dc/elements/1.1/"/>
  <manifest>
    <item id="c1" href="c1.xhtml" media-type="application/xhtml+xml"/>
  </manifest>
  <spine><itemref idref="c1"/></spine>
  <guide><reference type="cover" href="missing.xhtml"/></guide>
</package>
"""
    files: dict[str, bytes] = {
        "content.opf": opf_xml,
        "c1.xhtml": b"<html><body><p>Minimal chapter.</p></body></html>",
    }
    opf_tree = etree.ElementTree(etree.fromstring(opf_xml))
    result = upgrade_epub2_in_memory(opf_tree, "content.opf", files)

    assert result.source_version == "2.0"
    assert result.synthesized_nav is True
    assert result.nav_zip_path == "nav.xhtml"
    root = opf_tree.getroot()
    assert root.get("version") == "3.0"
    uid = root.get("unique-identifier")
    assert uid
    metadata = root.find(f"{{{OPF_NS}}}metadata")
    assert metadata.find(f"{{{DC_NS}}}identifier").get("id") == uid
    assert metadata.find(f"{{{DC_NS}}}title").text == "Untitled"
    assert metadata.find(f"{{{DC_NS}}}language").text == "en"
    assert root.find(f"{{{OPF_NS}}}guide") is None
    assert "nav.xhtml" in files


def test_review_edge_cases_unique_id_collision_bad_toc_and_malformed_modified():
    opf_xml = b"""<?xml version="1.0" encoding="UTF-8"?>
<package xmlns="http://www.idpf.org/2007/opf" version="2.0" unique-identifier="c1">
  <metadata xmlns:dc="http://purl.org/dc/elements/1.1/">
    <dc:identifier>urn:uuid:collision-check</dc:identifier>
    <dc:title>Edge Case Book</dc:title>
    <dc:language>en</dc:language>
    <meta property="dcterms:modified">2020-01-01</meta>
  </metadata>
  <manifest>
    <item id="c1" href="c1.xhtml" media-type="application/xhtml+xml"/>
    <item id="ncx" href="toc.ncx" media-type="application/x-dtbncx+xml"/>
  </manifest>
  <spine toc="c1"><itemref idref="c1"/></spine>
</package>
"""
    ncx_xml = b"""<?xml version="1.0" encoding="UTF-8"?>
<ncx xmlns="http://www.daisy.org/z3986/2005/ncx/" version="2005-1">
  <navMap>
    <navPoint id="bad" playOrder="1">
      <navLabel><text>Unmanifested</text></navLabel>
      <content src="unmanifested.xhtml"/>
    </navPoint>
    <navPoint id="good" playOrder="2">
      <navLabel><text>Real Chapter</text></navLabel>
      <content src="c1.xhtml#ghost-fragment"/>
    </navPoint>
  </navMap>
</ncx>
"""
    files: dict[str, bytes] = {
        "content.opf": opf_xml,
        "toc.ncx": ncx_xml,
        "unmanifested.xhtml": b"<html><body><p>Not in manifest.</p></body></html>",
        "c1.xhtml": b"<html><head><title>C1</title></head><body><p>Hello world.</p></body></html>",
    }
    opf_tree = etree.ElementTree(etree.fromstring(opf_xml))
    upgrade_epub2_in_memory(opf_tree, "content.opf", files)

    root = opf_tree.getroot()
    # unique-identifier avoided colliding with manifest item id="c1".
    uid = root.get("unique-identifier")
    assert uid != "c1"
    all_ids = [el.get("id") for el in root.iter() if el.get("id")]
    assert len(all_ids) == len(set(all_ids))
    # Invalid spine/@toc pointing to non-NCX item was removed.
    spine = root.find(f"{{{OPF_NS}}}spine")
    assert spine.get("toc") is None
    # Malformed dcterms:modified was normalized to UTC ISO-8601 seconds format.
    modified = root.find(f".//{{{OPF_NS}}}meta[@property='dcterms:modified']").text
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z", modified)
    # Unmanifested NCX entry dropped; dangling fragment stripped from valid target.
    nav_root = etree.fromstring(files["nav.xhtml"])
    links = [(a.get("href"), a.text) for a in nav_root.findall(f".//{{{XHTML_NS}}}a")]
    assert links == [("c1.xhtml", "Real Chapter")]


def _convert_aesop_to_epub2(target: Path) -> str:
    """Create a realistic EPUB 2.0.1 variant of the bundled Aesop sample."""
    source_epub = AESOP_DIR / "aesop-two-fables.epub"
    with zipfile.ZipFile(source_epub) as src:
        ch1_raw = src.read("EPUB/chapter1.xhtml").decode("utf-8")
        ch2_raw = src.read("EPUB/chapter2.xhtml").decode("utf-8")

    # Convert chapters to XHTML 1.1 with HTML4 DOCTYPE, legacy meta, and named entities.
    def to_epub2_xhtml(doc: str) -> str:
        body_match = re.search(r"<body[^>]*>(.*)</body>", doc, re.DOTALL)
        title_match = re.search(r"<title>(.*?)</title>", doc, re.DOTALL)
        body = body_match.group(1) if body_match else doc
        title = title_match.group(1) if title_match else "Fable"
        body = (
            body.replace("\u2014", "&mdash;")
            .replace("\u201c", "&ldquo;")
            .replace("\u201d", "&rdquo;")
        )
        return (
            '<?xml version="1.0" encoding="utf-8"?>\n'
            '<!DOCTYPE html PUBLIC "-//W3C//DTD XHTML 1.1//EN" '
            '"http://www.w3.org/TR/xhtml11/DTD/xhtml11.dtd">\n'
            '<html xmlns="http://www.w3.org/1999/xhtml">\n'
            "<head>\n"
            '  <meta http-equiv="Content-Type" content="application/xhtml+xml; charset=utf-8"/>\n'
            f"  <title>{title}</title>\n"
            "</head>\n"
            f"<body>{body}</body>\n"
            "</html>\n"
        )

    opf = """<?xml version="1.0" encoding="UTF-8"?>
<package xmlns="http://www.idpf.org/2007/opf" version="2.0" unique-identifier="uid">
  <metadata xmlns:dc="http://purl.org/dc/elements/1.1/" xmlns:opf="http://www.idpf.org/2007/opf">
    <dc:identifier id="uid" opf:scheme="UUID">
      urn:uuid:8f2c1e4a-6b30-4d57-9c11-5a7e0d3b9f26
    </dc:identifier>
    <dc:title>Two Fables from The Aesop for Children</dc:title>
    <dc:language>en</dc:language>
    <dc:creator opf:role="aut" opf:file-as="Aesop">Aesop</dc:creator>
    <dc:date opf:event="publication">1919</dc:date>
  </metadata>
  <manifest>
    <item id="ncx" href="toc.ncx" media-type="application/x-dtbncx+xml"/>
    <item id="c1" href="chapter1.xhtml" media-type="application/xhtml+xml"/>
    <item id="c2" href="chapter2.xhtml" media-type="application/xhtml+xml"/>
  </manifest>
  <spine toc="ncx">
    <itemref idref="c1"/>
    <itemref idref="c2"/>
  </spine>
</package>
"""
    ncx = """<?xml version="1.0" encoding="UTF-8"?>
<ncx xmlns="http://www.daisy.org/z3986/2005/ncx/" version="2005-1">
  <head><meta name="dtb:uid" content="urn:uuid:8f2c1e4a-6b30-4d57-9c11-5a7e0d3b9f26"/></head>
  <docTitle><text>Two Fables from The Aesop for Children</text></docTitle>
  <navMap>
    <navPoint id="np1" playOrder="1">
      <navLabel><text>The Wolf and the Kid</text></navLabel>
      <content src="chapter1.xhtml"/>
    </navPoint>
    <navPoint id="np2" playOrder="2">
      <navLabel><text>The Tortoise and the Ducks</text></navLabel>
      <content src="chapter2.xhtml"/>
    </navPoint>
  </navMap>
</ncx>
"""
    container = """<?xml version="1.0" encoding="UTF-8"?>
<container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">
  <rootfiles>
    <rootfile full-path="EPUB/package.opf" media-type="application/oebps-package+xml"/>
  </rootfiles>
</container>
"""
    return _write_zip(
        target,
        {
            "META-INF/container.xml": container,
            "EPUB/package.opf": opf,
            "EPUB/toc.ncx": ncx,
            "EPUB/chapter1.xhtml": to_epub2_xhtml(ch1_raw),
            "EPUB/chapter2.xhtml": to_epub2_xhtml(ch2_raw),
        },
    )


@pytest.mark.skipif(not has_ffmpeg, reason="ffmpeg is needed")
def test_end_to_end_aesop_epub2_build_passes_check_and_optional_verify(
    tmp_path, monkeypatch, capsys
):
    epub2_path = tmp_path / "aesop-epub2.epub"
    _convert_aesop_to_epub2(epub2_path)
    original_bytes = epub2_path.read_bytes()
    audio_path = AESOP_DIR / "aesop-section-37.mp3"

    # Dry-run logs the in-memory upgrade and writes nothing.
    out_epub = tmp_path / "aesop-readalong.epub"
    dry_code = main([
        "build", "--audio", str(audio_path), "--epub", str(epub2_path),
        "--out", str(out_epub), "--dry-run",
    ])
    dry_out = capsys.readouterr().out
    assert dry_code == 0
    assert "upgraded EPUB 2.0 to EPUB 3.0 in memory" in dry_out
    assert "upgraded from EPUB 2.0" in dry_out
    assert not out_epub.exists()

    # Build end-to-end with deterministic transcript matching the upgraded sentences.
    loaded = load_epub(str(epub2_path))
    words = speak([s for doc in loaded.docs for s in doc.sentences], rate=0.25, start=1.0, gap=0.1)
    monkeypatch.setattr(
        "readalign.asr.transcribe_tracks",
        lambda *a, **k: (words, {"cached_tracks": 0, "seconds": 0.1, "device": "test"}),
    )

    verify_args: list[str] = []
    if shutil.which("java"):
        try:
            find_epubcheck("auto")
            verify_args = ["--verify"]
        except Exception:
            verify_args = []

    code = main([
        "build", "--audio", str(audio_path), "--epub", str(epub2_path),
        "--out", str(out_epub), *verify_args,
    ])
    out_text = capsys.readouterr().out
    assert code == 0
    assert "upgraded EPUB 2.0 to EPUB 3.0 in memory" in out_text
    assert epub2_path.read_bytes() == original_bytes

    findings = check_epub(str(out_epub), probe_audio=True)
    assert findings["ok"] is True
    assert findings["errors"] == []
    assert findings["overlays"] == 2
    assert findings["sentences"] == sum(len(doc.sentences) for doc in loaded.docs)

    report = json.loads((tmp_path / "readalign-report.json").read_text(encoding="utf-8"))
    assert report["input"]["epub_version"] == "3.0"
    assert report["input"]["source_epub_version"] == "2.0"
    assert report["input"]["upgraded_from_epub2"] is True
    if verify_args:
        assert report["verify"]["ok"] is True
        assert report["verify"]["errors"] == 0

    with zipfile.ZipFile(out_epub) as archive:
        names = set(archive.namelist())
        assert "EPUB/nav.xhtml" in names
        assert "EPUB/toc.ncx" in names
        opf_root = etree.fromstring(archive.read("EPUB/package.opf"))
        assert opf_root.get("version") == "3.0"
        assert b"<!DOCTYPE html>" in archive.read("EPUB/chapter1.xhtml")
        assert b"<!DOCTYPE html>" in archive.read("EPUB/chapter2.xhtml")


def test_dcterms_modified_uniqueness_namespace_and_calendar_validation():
    opf_xml = b"""<?xml version="1.0" encoding="UTF-8"?>
<package xmlns="http://www.idpf.org/2007/opf" version="2.0" unique-identifier="uid">
  <metadata xmlns:dc="http://purl.org/dc/elements/1.1/"
            xmlns:dcterms="http://purl.org/dc/terms/">
    <dc:identifier id="uid">urn:uuid:mod-test</dc:identifier>
    <dc:title>Modified Test</dc:title>
    <dc:language>en</dc:language>
    <dcterms:modified>2022-04-15T10:20:30Z</dcterms:modified>
    <meta property="dcterms:modified" refines="#uid">2021-01-01T00:00:00Z</meta>
    <meta property="dcterms:modified" name="old" content="bad">2020-99-99T99:99:99Z</meta>
    <meta property="dcterms:modified">  2023-06-07T08:09:10Z  </meta>
  </metadata>
  <manifest>
    <item id="c1" href="c1.xhtml" media-type="application/xhtml+xml"/>
  </manifest>
  <spine><itemref idref="c1"/></spine>
</package>
"""
    files: dict[str, bytes] = {
        "content.opf": opf_xml,
        "c1.xhtml": b"<html><body><p>Body.</p></body></html>",
    }
    opf_tree = etree.ElementTree(etree.fromstring(opf_xml))
    upgrade_epub2_in_memory(opf_tree, "content.opf", files)

    strict = etree.XMLParser(resolve_entities=False)
    root = etree.fromstring(files["content.opf"], strict)
    metadata = root.find(f"{{{OPF_NS}}}metadata")
    # Legacy <dcterms:modified> element in dcterms namespace is removed.
    assert metadata.findall("{http://purl.org/dc/terms/}modified") == []
    # Exactly one unrefined dcterms:modified remains, trimmed and valid, with no legacy attrs.
    unrefined = [
        m for m in metadata.findall(f"{{{OPF_NS}}}meta")
        if m.get("property") == "dcterms:modified" and not m.get("refines")
    ]
    assert len(unrefined) == 1
    assert unrefined[0].text == "2023-06-07T08:09:10Z"
    assert "name" not in unrefined[0].attrib
    assert "content" not in unrefined[0].attrib


def test_dcterms_modified_migrates_from_dcterms_ns_and_ignores_refined_only():
    opf_xml = b"""<?xml version="1.0" encoding="UTF-8"?>
<package xmlns="http://www.idpf.org/2007/opf" version="2.0" unique-identifier="uid">
  <metadata xmlns:dc="http://purl.org/dc/elements/1.1/"
            xmlns:dcterms="http://purl.org/dc/terms/">
    <dc:identifier id="uid">urn:uuid:mod-migrate</dc:identifier>
    <dc:title>Migrate Modified</dc:title>
    <dc:language>en</dc:language>
    <dcterms:modified>2022-04-15T10:20:30Z</dcterms:modified>
    <meta property="dcterms:modified" refines="#uid">2021-01-01T00:00:00Z</meta>
  </metadata>
  <manifest>
    <item id="c1" href="c1.xhtml" media-type="application/xhtml+xml"/>
  </manifest>
  <spine><itemref idref="c1"/></spine>
</package>
"""
    files: dict[str, bytes] = {
        "content.opf": opf_xml,
        "c1.xhtml": b"<html><body><p>Body.</p></body></html>",
    }
    opf_tree = etree.ElementTree(etree.fromstring(opf_xml))
    upgrade_epub2_in_memory(opf_tree, "content.opf", files)

    root = opf_tree.getroot()
    metadata = root.find(f"{{{OPF_NS}}}metadata")
    unrefined = [
        m for m in metadata.findall(f"{{{OPF_NS}}}meta")
        if m.get("property") == "dcterms:modified" and not m.get("refines")
    ]
    assert [m.text for m in unrefined] == ["2022-04-15T10:20:30Z"]


def test_unique_identifier_cover_properties_refinements_and_guide_hardening():
    opf_xml = b"""<?xml version="1.0" encoding="UTF-8"?>
<package xmlns="http://www.idpf.org/2007/opf" version=" 2.0 " unique-identifier="123-bad">
  <metadata xmlns:dc="http://purl.org/dc/elements/1.1/" xmlns:opf="http://www.idpf.org/2007/opf">
    <dc:identifier id="empty-id">   </dc:identifier>
    <dc:identifier id="keep-id">urn:uuid:real-id</dc:identifier>
    <dc:title>   </dc:title>
    <dc:title>Real Title</dc:title>
    <dc:language>en</dc:language>
    <dc:creator id="c-aut" opf:role="AUT" opf:file-as="Doe, Jane">Jane Doe</dc:creator>
    <meta refines="#c-aut" property="file-as">Doe, Jane</meta>
    <dc:date id="d-mod" opf:event="modification">2020-02-02</dc:date>
    <meta refines="#d-mod" property="dcterms:description">mod date</meta>
    <dc:date opf:event="publication">2019-01-01</dc:date>
    <meta name="cover" content="./images/my%20cover.png"/>
    <meta name="cover" content="missing-cover"/>
  </metadata>
  <manifest>
    <item id="cov" href="images/my cover.png" media-type="image/png" properties="svg"/>
    <item id="c1" href="c1.xhtml" media-type="application/xhtml+xml"/>
  </manifest>
  <spine><itemref idref="c1"/></spine>
  <guide>
    <reference type="cover" href="images/my%20cover.png"/>
    <reference type="text" href="c1.xhtml#missing-frag"/>
    <reference type="toc" href="unmanifested.xhtml"/>
  </guide>
</package>
"""
    files: dict[str, bytes] = {
        "content.opf": opf_xml,
        "images/my cover.png": _TINY_PNG,
        "unmanifested.xhtml": b"<html><body><p>Unmanifested.</p></body></html>",
        "c1.xhtml": b"<html><body><p>Chapter text.</p></body></html>",
    }
    opf_tree = etree.ElementTree(etree.fromstring(opf_xml))
    upgrade_epub2_in_memory(opf_tree, "content.opf", files)

    root = opf_tree.getroot()
    metadata = root.find(f"{{{OPF_NS}}}metadata")
    # unique-identifier reused existing valid NCName id on non-empty identifier; empty dropped.
    assert root.get("unique-identifier") == "keep-id"
    assert [el.text for el in metadata.findall(f"{{{DC_NS}}}identifier")] == ["urn:uuid:real-id"]
    assert [el.text for el in metadata.findall(f"{{{DC_NS}}}title")] == ["Real Title"]

    # Existing properties on cover image preserved without clobbering or duplicating.
    cov_item = root.find(f".//{{{OPF_NS}}}item[@id='cov']")
    assert cov_item.get("properties").split() == ["svg", "cover-image"]

    # Uppercase MARC relator normalized; existing file-as refinement not duplicated;
    # refinement targeting removed dc:date cleaned up.
    refinements = [
        (m.get("refines"), m.get("property"), m.text, m.get("scheme"))
        for m in metadata.findall(f"{{{OPF_NS}}}meta")
        if m.get("refines")
    ]
    assert ("#c-aut", "role", "aut", "marc:relators") in refinements
    assert refinements.count(("#c-aut", "file-as", "Doe, Jane", None)) == 1
    assert not any(ref == "#d-mod" for ref, _, _, _ in refinements)

    # Guide drops image and unmanifested targets, strips dangling fragment on valid target.
    refs = root.findall(f".//{{{OPF_NS}}}guide/{{{OPF_NS}}}reference")
    assert [(r.get("type"), r.get("href")) for r in refs] == [("text", "c1.xhtml")]


def test_ncx_entities_url_encoding_and_existing_nav_cleans_bad_spine_toc():
    opf_xml = b"""<?xml version="1.0" encoding="UTF-8"?>
<package xmlns="http://www.idpf.org/2007/opf" version="2.0" unique-identifier="uid">
  <metadata xmlns:dc="http://purl.org/dc/elements/1.1/">
    <dc:identifier id="uid">urn:uuid:ncx-ent</dc:identifier>
    <dc:title>NCX Entities</dc:title>
    <dc:language>en</dc:language>
  </metadata>
  <manifest>
    <item id="ncx" href="ncx/toc.ncx" media-type="application/x-dtbncx+xml"/>
    <item id="c1" href="Text/Chapter%20One.xhtml" media-type="application/xhtml+xml"/>
  </manifest>
  <spine toc="ncx"><itemref idref="c1"/></spine>
</package>
"""
    ncx_xml = (
        '<?xml version="1.0" encoding="windows-1252"?>\n'
        '<!DOCTYPE ncx PUBLIC "-//NISO//DTD ncx 2005-1//EN" '
        '"http://www.daisy.org/z3986/2005/ncx-2005-1.dtd">\n'
        '<ncx xmlns="http://www.daisy.org/z3986/2005/ncx/" version="2005-1">\n'
        "  <navMap>\n"
        '    <navPoint id="p1" playOrder="1">\n'
        "      <navLabel><text>Part One &mdash; Caf\xe9 &rsquo;99</text></navLabel>\n"
        '      <content src="../Text/Chapter%20One.xhtml#sec1"/>\n'
        "    </navPoint>\n"
        '    <navPoint id="p2" playOrder="2">\n'
        "      <navLabel><text>   </text></navLabel>\n"
        '      <content src="../Text/Chapter%20One.xhtml"/>\n'
        "    </navPoint>\n"
        "  </navMap>\n"
        "</ncx>\n"
    ).encode("cp1252")
    ch1 = (
        b"\xef\xbb\xbf"
        b'<html xmlns="http://www.w3.org/1999/xhtml" xml:lang="fr">'
        b'<head profile="http://example.org/profile">'
        b'<meta http-equiv="Content-Style-Type" content="text/css"/>'
        b'<meta name="DC.Date" scheme="W3CDTF" content="2020-01-01"/>'
        b"<title>Chapitre Un</title>"
        b"</head>"
        b"<body>"
        b'<h1 id="sec1">Chapitre Un</h1>'
        b'<p id="">Empty id paragraph.</p>'
        b'<p id="has space">Spaced id paragraph.</p>'
        b'<form action="#"><input type="text" align="left"/></form>'
        b"</body></html>"
    )
    files: dict[str, bytes] = {
        "OEBPS/content.opf": opf_xml,
        "OEBPS/ncx/toc.ncx": ncx_xml,
        "OEBPS/Text/Chapter One.xhtml": ch1,
    }
    opf_tree = etree.ElementTree(etree.fromstring(opf_xml))
    result = upgrade_epub2_in_memory(opf_tree, "OEBPS/content.opf", files)

    strict = etree.XMLParser(resolve_entities=False)
    nav_root = etree.fromstring(files["OEBPS/nav.xhtml"], strict)
    links = [(a.get("href"), a.text) for a in nav_root.findall(f".//{{{XHTML_NS}}}a")]
    assert links == [
        ("Text/Chapter%20One.xhtml#sec1", "Part One \u2014 Caf\xe9 \u201999"),
        ("Text/Chapter%20One.xhtml", "Chapter One"),
    ]

    ch1_root = etree.fromstring(files["OEBPS/Text/Chapter One.xhtml"], strict)
    # Document's own xml:lang="fr" preserved and mirrored onto lang.
    assert ch1_root.get(f"{{{XML_NS}}}lang") == "fr"
    assert ch1_root.get("lang") == "fr"
    head = ch1_root.find(f"{{{XHTML_NS}}}head")
    assert "profile" not in head.attrib
    assert not any(
        (m.get("http-equiv") or "").lower() == "content-style-type"
        for m in head.findall(f"{{{XHTML_NS}}}meta")
    )
    assert not any("scheme" in m.attrib for m in head.findall(f"{{{XHTML_NS}}}meta"))
    # Empty id removed, whitespace id normalized, <form> triggers properties="scripted".
    all_ids = [el.get("id") for el in ch1_root.iter() if "id" in el.attrib]
    assert "" not in all_ids
    assert "has-space" in all_ids
    c1_item = opf_tree.getroot().find(f".//{{{OPF_NS}}}item[@id='c1']")
    assert "scripted" in (c1_item.get("properties") or "").split()
    assert "OEBPS/Text/Chapter One.xhtml" not in result.reencoded_docs

    # Existing nav document still cleans up invalid spine/@toc.
    opf_existing_nav = b"""<?xml version="1.0" encoding="UTF-8"?>
<package xmlns="http://www.idpf.org/2007/opf" version="2.0" unique-identifier="uid">
  <metadata xmlns:dc="http://purl.org/dc/elements/1.1/">
    <dc:identifier id="uid">urn:uuid:bad-toc</dc:identifier>
    <dc:title>Bad Toc With Nav</dc:title>
    <dc:language>en</dc:language>
  </metadata>
  <manifest>
    <item id="nav" href="nav.xhtml" media-type="application/xhtml+xml" properties="nav"/>
    <item id="c1" href="c1.xhtml" media-type="application/xhtml+xml"/>
  </manifest>
  <spine toc="c1"><itemref idref="c1"/></spine>
</package>
"""
    files2: dict[str, bytes] = {
        "content.opf": opf_existing_nav,
        "nav.xhtml": (
            b'<html xmlns="http://www.w3.org/1999/xhtml" '
            b'xmlns:epub="http://www.idpf.org/2007/ops">'
            b'<head><title>TOC</title></head>'
            b'<body><nav epub:type="toc"><ol><li><a href="c1.xhtml">One</a></li></ol></nav>'
            b"</body></html>"
        ),
        "c1.xhtml": b"<html><body><p>Hello.</p></body></html>",
    }
    tree2 = etree.ElementTree(etree.fromstring(opf_existing_nav))
    upgrade_epub2_in_memory(tree2, "content.opf", files2)
    assert tree2.getroot().find(f"{{{OPF_NS}}}spine").get("toc") is None

    # Empty spine/@toc="" is also removed.
    opf_empty_toc = opf_existing_nav.replace(b'toc="c1"', b'toc=""')
    tree3 = etree.ElementTree(etree.fromstring(opf_empty_toc))
    upgrade_epub2_in_memory(tree3, "content.opf", dict(files2))
    assert "toc" not in tree3.getroot().find(f"{{{OPF_NS}}}spine").attrib
