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


# ===========================================================================
# Round 2 regression tests
# ===========================================================================
from docx.oxml import parse_xml  # noqa: E402

from utils.parser import extract_emails, extract_phone_tokens, is_valid_http_url, url_key  # noqa: E402

_NS = (
    'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" '
    'xmlns:mc="http://schemas.openxmlformats.org/markup-compatibility/2006" '
    'xmlns:wps="http://schemas.microsoft.com/office/word/2010/wordprocessingShape" '
    'xmlns:v="urn:schemas-microsoft-com:vml"'
)


def docx_with_xml(*fragments: str) -> bytes:
    """A DOCX whose body is only the given raw WordprocessingML fragments."""
    d = Document()
    body = d.element.body
    sect = body[-1]
    for frag in fragments:
        el = parse_xml(frag.replace(">", f" {_NS}>", 1))  # declare namespaces on the root tag
        sect.addprevious(el)
    buf = io.BytesIO()
    d.save(buf)
    return buf.getvalue()


def _run(text: str) -> str:
    return f"<w:r><w:t>{text}</w:t></w:r>"


# -- item 4: URLs wrapped across lines ------------------------------------------------
def test_r2_4_wrapped_url_is_rejoined_after_hyphen_underscore_or_slash():
    assert extract_urls("Repo https://github.com/abc/very-long-repo-\nname-here (demo)") == [
        "https://github.com/abc/very-long-repo-name-here"
    ]
    assert extract_urls("github.com/abc/my_\nrepo_name") == ["https://github.com/abc/my_repo_name"]
    assert extract_urls("https://example.com/docs/\nintro/page.") == ["https://example.com/docs/intro/page"]
    # wrapped twice
    assert extract_urls("https://example.com/a-\nb-\nc") == ["https://example.com/a-b-c"]


def test_r2_4_no_join_when_next_line_is_prose_or_url_does_not_end_in_separator():
    assert extract_urls("see https://example.com/docs/\nSkills: Python") == ["https://example.com/docs/"]
    assert extract_urls("https://example.com/x\nnext-line-word") == ["https://example.com/x"]


def test_r2_4_truncated_prefix_dropped_when_longer_url_exists():
    text = "Repo: https://github.com/abc/very-long-repo-\n\nSkills: x"  # blank line: not joinable
    full = "https://github.com/abc/very-long-repo-name-here"
    assert extract_urls(text, extra=[full]) == [full]
    # a prefix that does NOT end at a line break is a distinct URL and is kept
    assert extract_urls("https://a.dev/x then https://a.dev/x/y") == ["https://a.dev/x", "https://a.dev/x/y"]


# -- item 5: bare domains --------------------------------------------------------------
def test_r2_5_bare_non_github_domains_detected_and_normalised():
    text = "Live: example.com/#event-bridge | myapp.vercel.app\njohnsmith.io/projects, www.mysite.com, shop.herokuapp.com"
    assert extract_urls(text) == [
        "https://example.com/#event-bridge",
        "https://myapp.vercel.app",
        "https://johnsmith.io/projects",
        "https://www.mysite.com",
        "https://shop.herokuapp.com",
    ]


@pytest.mark.parametrize(
    "text",
    [
        "resume.pdf", "main.py", "ASP.NET Core", "Node.js and Vue.js", "worked there.In 2019",
        "Amazon.com", "me@site.com", "john.me@corp.com", "v3.10 e.g. i.e.", "config.yml", "https://a",
        "https://localhost/x", "README.md",
    ],
)
def test_r2_5_not_urls(text):
    assert extract_urls(text) == []


# -- item 6: separators ------------------------------------------------------------------
@pytest.mark.parametrize("sep", ["\u2022", "|", "\u00b7", ",", ";", " | ", " \u2022 "])
def test_r2_6_separators_split_urls(sep):
    urls = extract_urls(f"github.com/abc{sep}linkedin.com/in/jane")
    assert urls == ["https://github.com/abc", "https://linkedin.com/in/jane"]
    links = classify_links(urls)
    assert links.github == "https://github.com/abc" and links.linkedin == "https://linkedin.com/in/jane"


def test_r2_6_possessive_and_cjk_full_stop_stripped():
    assert extract_urls("Jane's site is https://jane.dev/blog's.") == ["https://jane.dev/blog"]
    assert extract_urls("https://jane.dev/x\u2019s and https://b.dev/c\u3002") == ["https://jane.dev/x", "https://b.dev/c"]


# -- item 7: reserved GitHub paths / .git / derivation -----------------------------------
@pytest.mark.parametrize(
    "url", ["https://github.com/settings", "https://github.com/login", "https://github.com/features/actions",
            "https://github.com/sponsors/x", "https://github.com/topics/python", "https://github.com/marketplace",
            "https://github.com/about", "https://github.com/orgs/acme"],
)
def test_r2_7_reserved_paths_are_never_a_profile_or_owner(url):
    links = classify_links([url])
    assert links.github is None


def test_r2_7_org_url_kept_as_project_but_account_plumbing_dropped():
    links = classify_links(["https://github.com/orgs/acme", "https://github.com/settings", "https://github.com/login"])
    assert links.github is None
    assert links.project_urls == ["https://github.com/orgs/acme"]
    # a real profile listed next to an org still wins
    assert classify_links(["https://github.com/orgs/acme", "https://github.com/janedoe"]).github == "https://github.com/janedoe"


def test_r2_7_git_suffix_and_deep_paths_normalised_for_repo_urls():
    links = classify_links(["https://github.com/jane/proj.git", "https://github.com/jane/proj/tree/main", "https://github.com/jane/other/"])
    assert links.project_urls == ["https://github.com/jane/proj", "https://github.com/jane/other"]
    assert links.github == "https://github.com/jane"


def test_r2_7_derivation_prefers_candidate_owner_else_none():
    repos = ["https://github.com/zed/lib", "https://github.com/janedoe/app"]
    assert classify_links(repos).github is None
    assert classify_links(repos, name="Jane Doe").github == "https://github.com/janedoe"
    assert classify_links(repos, email="janedoe@example.com").github == "https://github.com/janedoe"
    assert classify_links(repos, name="Someone Else").github is None
    assert classify_links(repos, name="Someone Else").project_urls == repos


# -- item 1 helpers: equality keys ----------------------------------------------------
def test_r2_1_url_key_and_validity():
    assert url_key("https://GitHub.com:443/Abc/Repo.git/") == url_key("github.com/abc/repo") == "github.com/abc/repo"
    assert url_key("http://www.x.com:80/") == url_key("https://x.com")
    assert url_key("https://github.com/jane") != url_key("https://github.com/janedoe")
    assert not is_valid_http_url("https://a") and not is_valid_http_url("Python") and not is_valid_http_url("ftp://a.com")
    assert is_valid_http_url("https://a.dev/x")


def test_r2_1_emails_and_phone_tokens():
    assert extract_emails("a@x.com\nReferences\nr@y.com\n") == ["a@x.com", "r@y.com"]
    assert extract_emails("References:\nr@y.com\nContact a@x.com")[0] == "r@y.com"  # heading first -> all are refs
    assert extract_email("Contact b@x.com\nReferees\nr@y.com") == "b@x.com"
    assert extract_phone_tokens("Call +91 98765 43210 or 98765; ref 12345678901234567") == ["919876543210"]


# -- item 8: DOCX content that python-docx's paragraphs/tables APIs miss ------------------
def test_r2_8_text_box_content_control_tracked_insert_smart_tag_and_fields():
    textbox = (
        "<w:p><w:r><mc:AlternateContent>"
        "<mc:Choice Requires=\"wps\"><wps:txbx><w:txbxContent><w:p>" + _run("BOXTEXT") + "</w:p></w:txbxContent></wps:txbx></mc:Choice>"
        "<mc:Fallback><v:textbox><w:txbxContent><w:p>" + _run("BOXTEXT") + "</w:p></w:txbxContent></v:textbox></mc:Fallback>"
        "</mc:AlternateContent></w:r></w:p>"
    )
    sdt = "<w:sdt><w:sdtContent><w:p>" + _run("SDTTEXT") + "</w:p></w:sdtContent></w:sdt>"
    ins = '<w:p><w:ins w:id="1" w:author="a">' + _run("INSERTED") + '</w:ins><w:del w:id="2" w:author="a"><w:r><w:delText>DELETED</w:delText></w:r></w:del></w:p>'
    smart = '<w:p><w:smartTag w:uri="u" w:element="e">' + _run("SMARTTEXT") + "</w:smartTag></w:p>"
    simple = '<w:p><w:fldSimple w:instr=\' HYPERLINK "https://simple.example.com/a" \'>' + _run("simple") + "</w:fldSimple></w:p>"
    complex_ = (
        '<w:p><w:r><w:fldChar w:fldCharType="begin"/></w:r><w:r><w:instrText xml:space="preserve"> HYPERLINK </w:instrText></w:r>'
        '<w:r><w:instrText>"https://complex.example.com/b"</w:instrText></w:r><w:r><w:fldChar w:fldCharType="separate"/></w:r>'
        + _run("complex") + '<w:r><w:fldChar w:fldCharType="end"/></w:r></w:p>'
    )
    text, links = extract_text_and_links("cv.docx", docx_with_xml(textbox, sdt, ins, smart, simple, complex_))
    assert text.count("BOXTEXT") == 1  # mc:Fallback copy not duplicated
    for expected in ("SDTTEXT", "INSERTED", "SMARTTEXT"):
        assert expected in text
    assert "DELETED" not in text
    assert "https://simple.example.com/a" in links
    assert "https://complex.example.com/b" in links


def test_r2_8_cv_entirely_in_a_text_box_is_readable():
    frag = (
        "<w:p><w:r><w:pict><v:textbox><w:txbxContent>"
        "<w:p>" + _run("Jane Doe") + "</w:p><w:p>" + _run("Python developer") + "</w:p>"
        "</w:txbxContent></v:textbox></w:pict></w:r></w:p>"
    )
    text, _ = extract_text_and_links("cv.docx", docx_with_xml(frag))
    assert text.splitlines() == ["Jane Doe", "Python developer"]


def test_r2_8_nested_table_and_merged_cells():
    inner = "<w:tbl><w:tr><w:tc><w:p>" + _run("INNER") + "</w:p></w:tc></w:tr></w:tbl>"
    tbl = (
        "<w:tbl><w:tr><w:tc><w:p>" + _run("A") + "</w:p></w:tc><w:tc>" + inner + "<w:p/></w:tc></w:tr>"
        "<w:tr><w:tc><w:tcPr><w:gridSpan w:val=\"2\"/></w:tcPr><w:p>" + _run("WIDE") + "</w:p></w:tc></w:tr></w:tbl>"
    )
    text, _ = extract_text_and_links("cv.docx", docx_with_xml(tbl))
    assert text.splitlines() == ["A | INNER", "WIDE"]


# -- round 3 -----------------------------------------------------------------------
@pytest.mark.parametrize("tail", ["", "/", "/my-", "/my_"])
def test_r3_1_stacked_distinct_links_are_never_glued(tail):
    first = f"https://janedoe.dev{tail}"
    urls = extract_urls(f"{first}\ngithub.com/janedoe\nlinkedin.com/in/jane-doe")
    links = classify_links(urls)
    assert links.github == "https://github.com/janedoe"
    assert links.linkedin == "https://linkedin.com/in/jane-doe"
    assert [u.rstrip("/") for u in links.project_urls] == [first.rstrip("/")]


@pytest.mark.parametrize("tail", ["/", "/repo-", "/repo_"])
def test_r3_1_github_then_linkedin_on_consecutive_lines(tail):
    urls = extract_urls(f"github.com/jane{tail}\nlinkedin.com/in/jane")
    assert urls == [f"https://github.com/jane{tail}", "https://linkedin.com/in/jane"]
    links = classify_links(urls)
    assert links.linkedin == "https://linkedin.com/in/jane"
    assert links.github == "https://github.com/jane"
    assert "linkedin" not in " ".join(links.project_urls)


def test_r3_1_scheme_and_www_next_lines_are_separate_but_real_wraps_still_join():
    assert extract_urls("https://x.dev/a_\nwww.y.dev/b\nhttps://z.dev") == ["https://x.dev/a_", "https://www.y.dev/b", "https://z.dev"]
    assert extract_urls("https://x.dev/docs/\nhttps://y.dev") == ["https://x.dev/docs/", "https://y.dev"]
    assert extract_urls("https://github.com/abc/very-long-repo-\nname-here") == ["https://github.com/abc/very-long-repo-name-here"]
    assert extract_urls("github.com/abc/my_\nrepo_name\nlinkedin.com/in/abc") == ["https://github.com/abc/my_repo_name", "https://linkedin.com/in/abc"]


@pytest.mark.parametrize("name", ["Socket.io", "Spring.io", "Sentry.io", "Hire.me", "Dash.app", "Kotlin.dev", "Stripe.ai", "socket.io", "spring.io", "kotlin.dev"])
def test_r3_3_product_names_are_not_urls_without_a_path(name):
    assert extract_urls(f"Skills: Python, {name}, Docker") == []
    assert extract_urls(f"Built with {name} and Redis") == []


def test_r3_3_real_bare_hosts_still_detected():
    text = "Live: example.com/#event-bridge\nmyapp.vercel.app | johnsmith.io/projects | jane.github.io | www.janedoe.com | socket.io/docs"
    assert extract_urls(text) == [
        "https://example.com/#event-bridge",
        "https://myapp.vercel.app",
        "https://johnsmith.io/projects",
        "https://jane.github.io",
        "https://www.janedoe.com",
        "https://socket.io/docs",
    ]
