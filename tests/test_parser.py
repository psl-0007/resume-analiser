"""Tests for utils/parser.py (real generated PDF / DOCX files, no sample data needed)."""
from __future__ import annotations

import io

import pymupdf
import pytest
from docx import Document
from docx.opc.constants import RELATIONSHIP_TYPE as RT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

from utils.parser import (
    ParseError,
    UnsupportedFileError,
    classify_links,
    extract_email,
    extract_text_and_links,
    extract_urls,
)


# -- helpers ------------------------------------------------------------------
def make_pdf(text_lines: list[str], annotation_uris: list[str] | None = None) -> bytes:
    doc = pymupdf.open()
    page = doc.new_page()
    y = 72
    for line in text_lines:
        page.insert_text((72, y), line, fontsize=11)
        y += 20
    for i, uri in enumerate(annotation_uris or []):
        # Link rectangle over the first text line; the URL itself is NOT in the page text.
        rect = pymupdf.Rect(72, 60 + i * 20, 200, 75 + i * 20)
        page.insert_link({"kind": pymupdf.LINK_URI, "from": rect, "uri": uri})
    data = doc.tobytes()
    doc.close()
    return data


def add_hyperlink(paragraph, text: str, url: str) -> None:
    r_id = paragraph.part.relate_to(url, RT.HYPERLINK, is_external=True)
    hl = OxmlElement("w:hyperlink")
    hl.set(qn("r:id"), r_id)
    run = OxmlElement("w:r")
    t = OxmlElement("w:t")
    t.text = text
    run.append(t)
    hl.append(run)
    paragraph._p.append(hl)


def make_docx() -> bytes:
    d = Document()
    d.add_paragraph("Jane Doe")
    p = d.add_paragraph("Profile: ")
    add_hyperlink(p, "my linkedin", "https://www.linkedin.com/in/janedoe")
    table = d.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "Skills"
    table.cell(0, 1).text = "Python, SQL"
    table.cell(1, 0).text = "Education"
    table.cell(1, 1).text = "B.Tech 2020"
    d.sections[0].header.paragraphs[0].text = "Header: jane@example.com"
    fp = d.sections[0].footer.paragraphs[0]
    add_hyperlink(fp, "portfolio", "https://jane.dev")
    buf = io.BytesIO()
    d.save(buf)
    return buf.getvalue()


# -- PDF ----------------------------------------------------------------------
def test_pdf_text_and_annotation_only_links():
    data = make_pdf(["Jane Doe", "Python developer", "GitHub | LinkedIn"], ["https://github.com/janedoe", "mailto:jane@x.com"])
    text, links = extract_text_and_links("cv.PDF", data)
    assert "Python developer" in text
    assert "github.com" not in text  # link exists only as an annotation
    assert "https://github.com/janedoe" in links
    assert "mailto:jane@x.com" in links


def test_pdf_multiple_pages():
    doc = pymupdf.open()
    for t in ("page one text", "page two text"):
        doc.new_page().insert_text((72, 72), t)
    text, _ = extract_text_and_links("cv.pdf", doc.tobytes())
    assert "page one text" in text and "page two text" in text


def test_image_only_pdf_returns_empty_text():
    doc = pymupdf.open()
    page = doc.new_page()
    page.draw_rect(pymupdf.Rect(50, 50, 200, 200), fill=(0, 0, 0))
    text, links = extract_text_and_links("scan.pdf", doc.tobytes())
    assert text == ""
    assert links == []


def test_corrupt_pdf_raises_parse_error():
    with pytest.raises(ParseError):
        extract_text_and_links("bad.pdf", b"this is definitely not a pdf")
    with pytest.raises(ParseError):
        extract_text_and_links("empty.pdf", b"")


def test_encrypted_pdf_raises_parse_error():
    doc = pymupdf.open()
    doc.new_page().insert_text((72, 72), "secret")
    data = doc.tobytes(encryption=pymupdf.PDF_ENCRYPT_AES_256, user_pw="pw", owner_pw="pw")
    with pytest.raises(ParseError):
        extract_text_and_links("locked.pdf", data)


# -- DOCX ---------------------------------------------------------------------
def test_docx_text_tables_headers_and_hyperlinks():
    text, links = extract_text_and_links("cv.docx", make_docx())
    assert "Jane Doe" in text
    assert "my linkedin" in text
    assert "Python, SQL" in text and "B.Tech 2020" in text  # table content
    assert "jane@example.com" in text  # header
    assert "https://www.linkedin.com/in/janedoe" in links
    assert "https://jane.dev" in links  # footer hyperlink


def test_corrupt_docx_raises_parse_error():
    with pytest.raises(ParseError):
        extract_text_and_links("bad.docx", b"not a zip file")
    with pytest.raises(ParseError):
        extract_text_and_links("empty.docx", b"")


@pytest.mark.parametrize("name", ["cv.txt", "cv.doc", "cv", "cv.png", "cv.pdf.exe"])
def test_unsupported_types(name):
    with pytest.raises(UnsupportedFileError):
        extract_text_and_links(name, b"hello")


def test_unsupported_is_a_parse_error():
    assert issubclass(UnsupportedFileError, ParseError)


# -- extract_urls -------------------------------------------------------------
def test_extract_urls_basic_and_bare_forms():
    text = "See https://myapp.dev/demo, github.com/janedoe and www.linkedin.com/in/jane-doe/."
    assert extract_urls(text) == [
        "https://myapp.dev/demo",
        "https://github.com/janedoe",
        "https://www.linkedin.com/in/jane-doe/",
    ]


def test_extract_urls_strips_trailing_punctuation():
    urls = extract_urls("(https://a.dev/x), https://b.dev/y; https://c.dev/z! 'https://d.dev'.")
    assert urls == ["https://a.dev/x", "https://b.dev/y", "https://c.dev/z", "https://d.dev"]


def test_extract_urls_keeps_balanced_parens():
    assert extract_urls("https://en.wikipedia.org/wiki/Foo_(bar)") == ["https://en.wikipedia.org/wiki/Foo_(bar)"]


def test_extract_urls_dedupes_preserving_order():
    urls = extract_urls("github.com/x https://github.com/x/ https://z.dev github.com/X/ https://z.dev")
    assert urls == ["https://github.com/x", "https://z.dev"]


def test_extract_urls_ignores_email_domains():
    assert extract_urls("contact me@github.com or jane@linkedin.com") == []


def test_extract_urls_http_scheme_and_empty():
    assert extract_urls("http://old.site/page") == ["http://old.site/page"]
    assert extract_urls("") == []
    assert extract_urls("no links here, only words.") == []


# -- extract_email ------------------------------------------------------------
def test_extract_email():
    assert extract_email("Contact: Jane.Doe+cv@mail.example.co.uk.") == "Jane.Doe+cv@mail.example.co.uk"
    assert extract_email("Email jane@example.com | phone") == "jane@example.com"
    assert extract_email("no email here") is None
    assert extract_email("") is None


# -- classify_links -----------------------------------------------------------
def test_classify_github_profile_linkedin_and_projects():
    links = classify_links(
        [
            "https://github.com/janedoe",
            "https://www.linkedin.com/in/jane-doe/",
            "https://myapp.vercel.app",
            "https://github.com/janedoe/cool-repo",
        ]
    )
    assert links.github == "https://github.com/janedoe"
    assert links.linkedin == "https://www.linkedin.com/in/jane-doe"
    assert links.project_urls == ["https://myapp.vercel.app", "https://github.com/janedoe/cool-repo"]


def test_classify_derives_github_from_repo_urls():
    # Single owner -> derived; multiple unrelated owners without name/email -> ambiguous (None).
    single = classify_links(["https://github.com/octo/repo-one", "https://github.com/octo/repo-two"])
    assert single.github == "https://github.com/octo"
    assert single.project_urls == ["https://github.com/octo/repo-one", "https://github.com/octo/repo-two"]

    multi = classify_links(["https://github.com/octo/repo-one", "https://github.com/other/repo-two"])
    assert multi.github is None
    assert multi.project_urls == ["https://github.com/octo/repo-one", "https://github.com/other/repo-two"]

    matched = classify_links(
        ["https://github.com/octo/repo-one", "https://github.com/other/repo-two"],
        name="Octo Dev",
    )
    assert matched.github == "https://github.com/octo"


def test_classify_ignores_mailto_tel_and_email_providers():
    links = classify_links(
        ["mailto:jane@example.com", "tel:+911234567890", "https://mail.google.com/x", "https://gmail.com", "javascript:void(0)"]
    )
    assert links.github is None and links.linkedin is None and links.project_urls == []


def test_classify_bare_forms_and_dedupe():
    links = classify_links(["github.com/janedoe", "https://github.com/janedoe/", "linkedin.com/in/jd", "https://x.dev", "https://x.dev"])
    assert links.github == "https://github.com/janedoe"
    assert links.linkedin == "https://linkedin.com/in/jd"
    assert links.project_urls == ["https://x.dev"]


def test_classify_empty_and_non_profile_linkedin():
    empty = classify_links([])
    assert empty.github is None and empty.linkedin is None and empty.project_urls == []
    links = classify_links(["https://www.linkedin.com/company/acme"])
    assert links.linkedin is None
    assert links.project_urls == ["https://www.linkedin.com/company/acme"]


def test_classify_first_profile_wins():
    links = classify_links(["https://github.com/first", "https://github.com/second"])
    assert links.github == "https://github.com/first"
