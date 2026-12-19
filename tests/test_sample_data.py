"""Tests for the generated sample data (data/sample_cvs, data/sample_jds)."""
from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path

import pymupdf as fitz  # same API as the legacy "fitz" import
import pytest
from docx import Document

ROOT = Path(__file__).resolve().parent.parent
CV_DIR = ROOT / "data" / "sample_cvs"
JD_DIR = ROOT / "data" / "sample_jds"
EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")


def _load_script():
    spec = importlib.util.spec_from_file_location("make_sample_cvs", ROOT / "scripts" / "make_sample_cvs.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def pdf_text(path: Path) -> str:
    with fitz.open(path) as d:
        return "\n".join(p.get_text() for p in d)


def docx_text(path: Path) -> str:
    d = Document(str(path))
    parts = [p.text for p in d.paragraphs]
    for t in d.tables:
        for row in t.rows:
            for cell in row.cells:
                parts.append(cell.text)
    return "\n".join(parts)


def file_text(path: Path) -> str:
    return pdf_text(path) if path.suffix == ".pdf" else docx_text(path)


@pytest.fixture(scope="module")
def manifest() -> dict:
    return json.loads((CV_DIR / "manifest.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def entries(manifest) -> dict:
    return {e["file"]: e for e in manifest["cvs"]}


def cv_files() -> list[Path]:
    return sorted(list(CV_DIR.glob("*.pdf")) + list(CV_DIR.glob("*.docx")))


def by_case(entries: dict, case: str) -> list[dict]:
    return [e for e in entries.values() if case in e["cases"]]


def test_count_between_20_and_30(manifest):
    assert 20 <= len(cv_files()) <= 30
    assert manifest["count"] == len(manifest["cvs"]) == len(cv_files())


def test_manifest_and_files_match_both_ways(manifest, entries):
    on_disk = {p.name for p in cv_files()}
    assert set(entries) == on_disk
    assert len(entries) == len(manifest["cvs"])  # no duplicate entries
    md = (CV_DIR / "MANIFEST.md").read_text(encoding="utf-8")
    for name in entries:
        assert f"`{name}`" in md


def test_manifest_entries_have_required_fields(entries):
    required = {"file", "format", "candidate_name", "cases", "purpose", "expected_fit", "links_present",
                "expected_verifier_behaviour"}
    for e in entries.values():
        assert required <= set(e), e["file"]
        assert e["expected_fit"] in {"strong", "medium", "weak", "unscorable (image-only)"}
        assert e["format"] == Path(e["file"]).suffix.lstrip(".")
        assert e["expected_verifier_behaviour"].strip()
    assert {"strong", "medium", "weak"} <= {e["expected_fit"] for e in entries.values()}  # ranking has a spread


def test_format_mix_is_roughly_60_40(entries):
    pdfs = sum(e["format"] == "pdf" for e in entries.values())
    assert 0.5 <= pdfs / len(entries) <= 0.7


def test_files_open(entries):
    for name, e in entries.items():
        path = CV_DIR / name
        if e["format"] == "pdf":
            with fitz.open(path) as d:
                assert d.page_count >= 1
        else:
            assert Document(str(path)) is not None


def test_required_cases_are_covered(entries):
    all_cases = {c for e in entries.values() for c in e["cases"]}
    required = {
        "strong_conventional", "keyword_stuffed", "two_column_pdf", "docx_content_in_tables", "broken_project_link",
        "projects_without_matching_repo", "project_matches_only_fork", "no_linkedin", "no_github", "no_links_at_all",
        "links_only_as_annotations", "missing_email", "image_only_scanned", "fresher_internship_only", "career_gap",
        "career_switcher", "non_ascii_name", "very_long_cv", "very_short_cv", "linkedin_mismatch", "linkedin_match",
        "ordinary_mid", "ordinary_weak",
    }
    assert required <= all_cases, required - all_cases


def test_image_only_pdf_has_no_text(entries):
    (e,) = by_case(entries, "image_only_scanned")
    assert e["scorable"] is False
    with fitz.open(CV_DIR / e["file"]) as d:
        assert d.page_count >= 1
        for page in d:
            assert page.get_text().strip() == ""
            assert len(page.get_images()) >= 1
            assert page.get_links() == []


def test_annotation_only_pdf_has_links_not_in_text(entries):
    (e,) = by_case(entries, "links_only_as_annotations")
    with fitz.open(CV_DIR / e["file"]) as d:
        text = "\n".join(p.get_text() for p in d)
        uris = [lk["uri"] for p in d for lk in p.get_links() if lk.get("uri")]
    assert len(uris) >= 3
    assert any("github.com" in u for u in uris)
    assert any("linkedin.com" in u for u in uris)
    for u in uris:
        assert u not in text
        assert re.sub(r"^https?://", "", u) not in text
    for label in ("GitHub", "LinkedIn", "Portfolio"):
        assert label in text
    assert e["links_present"]["presentation"] == "annotation_only"


def test_docx_tables_cv_content_is_in_tables(entries):
    (e,) = by_case(entries, "docx_content_in_tables")
    d = Document(str(CV_DIR / e["file"]))
    assert len(d.tables) >= 4
    assert len("".join(p.text for p in d.paragraphs).strip()) == 0
    assert "Python" in docx_text(CV_DIR / e["file"])


def test_two_column_pdf_has_sidebar_and_main_text(entries):
    (e,) = by_case(entries, "two_column_pdf")
    with fitz.open(CV_DIR / e["file"]) as d:
        blocks = d[0].get_text("blocks")
        width = d[0].rect.width
    xs = sorted({round(b[0]) for b in blocks})
    assert xs[0] < width * 0.1 and xs[-1] > width * 0.3  # text starts in two distinct columns


def test_broken_link_cv_has_invalid_domain(entries):
    (e,) = by_case(entries, "broken_project_link")
    assert "shopcart-demo.invalid" in pdf_text(CV_DIR / e["file"])
    states = set(e["links_present"]["project_urls"].values())
    assert any(s.startswith("broken") for s in states)
    assert any(s in {"working", "loads_generic_page"} for s in states)


def test_no_link_cases(entries):
    (no_li,) = by_case(entries, "no_linkedin")
    assert no_li["links_present"]["linkedin"] is None
    assert "linkedin" not in file_text(CV_DIR / no_li["file"]).lower()
    (no_gh,) = by_case(entries, "no_github")
    assert no_gh["links_present"]["github"] is None
    assert "github" not in file_text(CV_DIR / no_gh["file"]).lower()
    (none,) = by_case(entries, "no_links_at_all")
    text = file_text(CV_DIR / none["file"]).lower()
    assert "http" not in text and "github" not in text and "linkedin" not in text
    assert none["links_present"]["presentation"] == "none"


def test_missing_email_cv_has_no_email(entries):
    (e,) = by_case(entries, "missing_email")
    assert e["email"] is None
    assert "@" not in file_text(CV_DIR / e["file"])


def test_long_and_short_cvs(entries):
    (long_cv,) = by_case(entries, "very_long_cv")
    with fitz.open(CV_DIR / long_cv["file"]) as d:
        assert d.page_count == 3
    (short_cv,) = by_case(entries, "very_short_cv")
    with fitz.open(CV_DIR / short_cv["file"]) as d:
        assert d.page_count == 1
        page = d[0]
        lowest = max(b[3] for b in page.get_text("blocks"))
        assert lowest < page.rect.height / 2  # content stays in the top half


def test_non_ascii_names_survive_extraction(entries):
    found = by_case(entries, "non_ascii_name")
    assert len(found) >= 2
    for e in found:
        assert not e["candidate_name"].isascii()
        assert e["candidate_name"] in file_text(CV_DIR / e["file"])


def test_fork_and_no_match_scenarios_in_mock_repos(entries):
    (fork,) = by_case(entries, "project_matches_only_fork")
    repos = {r["name"]: r["fork"] for r in fork["mock_github_repos"]}
    assert repos["async-task-queue"] is True
    assert "async-task-queue" in file_text(CV_DIR / fork["file"])
    (nomatch,) = by_case(entries, "projects_without_matching_repo")
    text = file_text(CV_DIR / nomatch["file"])
    for name in ("ledger-sync", "chatbot-engine", "geo-tracker"):
        assert name in text
        assert name not in {r["name"] for r in nomatch["mock_github_repos"]}


def test_linkedin_texts(entries):
    files = sorted((CV_DIR / "linkedin_texts").glob("*.txt"))
    assert 2 <= len(files) <= 3
    for f in files:
        owner = [e for e in entries.values() if Path(e["file"]).stem == f.stem]
        assert len(owner) == 1, f.stem
        assert owner[0]["linkedin_text_file"] == f"linkedin_texts/{f.name}"
        assert f.read_text(encoding="utf-8").strip()
    (mism,) = by_case(entries, "linkedin_mismatch")
    li = (CV_DIR / mism["linkedin_text_file"]).read_text(encoding="utf-8")
    cv = file_text(CV_DIR / mism["file"])
    assert mism["graduation_year"] == 2017 and "2017" in cv
    edu_section = li.split("Education", 1)[1] if "Education" in li else li
    assert "2019" in edu_section and "2017" not in edu_section
    assert "Quantrelle Vornix Systems" in cv and "Quantrelle" not in li
    (match,) = by_case(entries, "linkedin_match")
    li = (CV_DIR / match["linkedin_text_file"]).read_text(encoding="utf-8")
    assert str(match["graduation_year"]) in li and "Zorvane Finlytics Labs" in li and "Quenzo Payrail Technologies" in li


def test_only_example_com_emails_and_fake_handles():
    texts = {p.name: file_text(p) for p in cv_files()}
    texts.update({p.name: p.read_text(encoding="utf-8") for p in (CV_DIR / "linkedin_texts").glob("*.txt")})
    texts.update({p.name: p.read_text(encoding="utf-8") for p in JD_DIR.glob("*.txt")})
    texts["manifest.json"] = (CV_DIR / "manifest.json").read_text(encoding="utf-8")
    texts["MANIFEST.md"] = (CV_DIR / "MANIFEST.md").read_text(encoding="utf-8")
    for name, text in texts.items():
        for email in EMAIL_RE.findall(text):
            assert email.endswith("@example.com"), (name, email)
        for handle in re.findall(r"(?:github\.com|linkedin\.com/in)/([A-Za-z0-9_-]+)", text):
            assert handle.startswith("fake-cv-"), (name, handle)


def test_jd_files():
    be = (JD_DIR / "backend_python_engineer.txt").read_text(encoding="utf-8")
    for needle in ("Job Title", "Company", "Employment Type", "Experience Required", "Salary Range", "Location",
                   "Required Skills", "Nice-to-Have Skills", "Qualification", "How to Apply"):
        assert needle in be, needle
    fe = (JD_DIR / "frontend_intern.txt").read_text(encoding="utf-8")
    low = fe.lower()
    assert "intern" in low and "india" in low
    # deliberately missing, so the job-posting feature's "don't invent" handling can be tested
    for missing in ("salary", "stipend", "lpa", "ctc", "how to apply", "send your", "@"):
        assert missing not in low, missing


def test_script_is_deterministic(tmp_path):
    mod = _load_script()
    a, b = tmp_path / "a", tmp_path / "b"
    mod.main(a)
    mod.main(b)
    names_a = sorted(p.name for p in a.iterdir())
    assert names_a == sorted(p.name for p in b.iterdir())
    for name in names_a:
        pa, pb = a / name, b / name
        if pa.suffix in (".pdf", ".docx"):
            assert file_text(pa) == file_text(pb), name
        elif pa.is_file():
            assert pa.read_bytes() == pb.read_bytes(), name
    for f in (a / "linkedin_texts").glob("*.txt"):
        assert f.read_bytes() == (b / "linkedin_texts" / f.name).read_bytes()
    # the committed files are up to date with the script
    for p in cv_files():
        assert file_text(p) == file_text(a / p.name), f"{p.name} is stale; re-run scripts/make_sample_cvs.py"
    assert (CV_DIR / "manifest.json").read_text(encoding="utf-8") == (a / "manifest.json").read_text(encoding="utf-8")
