from __future__ import annotations

import re
from pathlib import Path

import pytest

from agents import job_poster
from agents.job_poster import _application_from_text, _salary_supported, render_markdown
from agents.job_poster import (
    APPLY_PLACEHOLDER,
    extract_jd_fields,
    generate_posting,
    recommend_platform,
    research_company,
    search_web,
)
from utils.llm import LLMError
from utils.schemas import JobDescription, JobPosting, PlatformRecommendation

JD_TEXT = (
    "Senior Backend Engineer at Initech (Bengaluru, hybrid). Full-time, 4+ years. "
    "Salary INR 25-35 LPA. Python, FastAPI, PostgreSQL."
)

SNIPPETS = [
    {"title": "Initech - About", "url": "https://initech.example/about", "snippet": "Initech builds payroll software."},
    {"title": "Initech news", "url": "https://news.example/initech", "snippet": "Initech has 200 employees."},
]


def search_ok(query, max_results=5):
    return list(SNIPPETS)


def search_empty(query, max_results=5):
    return []


def search_raises(query, max_results=5):
    raise RuntimeError("network down")


# ---------------------------------------------------------------- extract_jd_fields


def test_extract_fields(fake_llm, sample_jd):
    fake_llm.queue(sample_jd)
    jd = extract_jd_fields(JD_TEXT, fake_llm)
    assert jd.title == "Senior Backend Engineer"
    assert jd.salary_range == "INR 25-35 LPA"
    assert jd.raw_text == JD_TEXT
    call = fake_llm.calls[0]
    assert call["schema"] is JobDescription
    assert "never invent" in call["system"].lower()
    assert JD_TEXT in call["user"]


@pytest.mark.parametrize("text", ["", "   \n"])
def test_extract_empty_jd_raises(fake_llm, text):
    with pytest.raises(ValueError):
        extract_jd_fields(text, fake_llm)
    assert fake_llm.calls == []


def test_extract_drops_unsupported_salary_and_blank_values(fake_llm):
    fake_llm.queue({"title": "Dev", "salary_range": "$120,000", "location": "N/A", "required_skills": ["Go", "go", " "]})
    jd = extract_jd_fields("Dev wanted. Competitive pay.", fake_llm)
    assert jd.salary_range is None
    assert jd.location is None
    assert jd.required_skills == ["Go"]


# ---------------------------------------------------------------- search_web


def test_search_web_maps_results(monkeypatch):
    import ddgs

    class FakeDDGS:
        def text(self, query, max_results=5):
            return [
                {"title": "T", "href": "https://a.example", "body": "B"},
                {"title": "no url", "href": "", "body": "x"},
            ]

    monkeypatch.setattr(ddgs, "DDGS", FakeDDGS)
    assert search_web("q") == [{"title": "T", "url": "https://a.example", "snippet": "B"}]


def test_search_web_error_returns_empty(monkeypatch, caplog):
    import ddgs

    class BoomDDGS:
        def text(self, query, max_results=5):
            raise OSError("offline")

    monkeypatch.setattr(ddgs, "DDGS", BoomDDGS)
    with caplog.at_level("WARNING"):
        assert search_web("q") == []
    assert "Web search failed" in caplog.text


# ---------------------------------------------------------------- research_company


def test_research_company_uses_snippets_only(fake_llm):
    fake_llm.queue_text("Initech builds payroll software and has about 200 employees.")
    text, sources = research_company("Initech", fake_llm, search_fn=search_ok)
    assert "payroll" in text
    assert sources == ["https://initech.example/about", "https://news.example/initech"]
    call = fake_llm.calls[0]
    assert "ONLY" in call["system"]
    assert "https://initech.example/about" in call["user"]
    assert "payroll software" in call["user"]


def test_research_company_queries_company(fake_llm):
    seen = []

    def spy(query, max_results=5):
        seen.append(query)
        return []

    assert research_company("Initech", fake_llm, search_fn=spy) == (None, [])
    assert seen == ["Initech company about"]


@pytest.mark.parametrize("company", [None, "", "  "])
def test_research_company_no_company(fake_llm, company):
    assert research_company(company, fake_llm, search_fn=search_ok) == (None, [])
    assert fake_llm.calls == []


def test_research_company_no_results_or_search_error(fake_llm):
    assert research_company("Initech", fake_llm, search_fn=search_empty) == (None, [])
    assert research_company("Initech", fake_llm, search_fn=search_raises) == (None, [])
    assert fake_llm.calls == []


def test_research_company_llm_error_keeps_sources(fake_llm):
    text, sources = research_company("Initech", fake_llm, search_fn=search_ok)  # no queued text -> LLMError
    assert text is None
    assert len(sources) == 2


def test_research_company_llm_says_no_info(fake_llm):
    fake_llm.queue_text("NO_INFO")
    assert research_company("Initech", fake_llm, search_fn=search_ok) == (None, [])


# ---------------------------------------------------------------- generate_posting


def test_generate_posting_full(fake_llm, sample_jd):
    fake_llm.queue(sample_jd)
    fake_llm.queue_text("Initech builds payroll software.")
    posting = generate_posting(JD_TEXT, fake_llm, search_fn=search_ok)
    assert isinstance(posting, JobPosting)
    md = posting.markdown
    assert md.startswith("# Senior Backend Engineer - Initech")
    for expected in [
        "**Employment Type:** Full-time",
        "**Experience:** 4+ years",
        "**Salary:** INR 25-35 LPA",
        "**Location:** Bengaluru (hybrid)",
        "## About the Company\nInitech builds payroll software.",
        "## Responsibilities",
        "- Mentor junior engineers",
        "## Required Skills",
        "- FastAPI",
        "## Qualification",
        "## How to Apply",
        "Nice to have: Kubernetes, AWS",
    ]:
        assert expected in md
    assert posting.about_company_sources == ["https://initech.example/about", "https://news.example/initech"]
    assert posting.qualification == sample_jd.qualifications
    # no URLs or emails invented in the application section
    assert posting.application_process == APPLY_PLACEHOLDER
    assert "@" not in posting.application_process and "http" not in posting.application_process
    assert "RECRUITER" in md


def test_generate_posting_no_research_omits_about_and_unknown_fields(fake_llm):
    fake_llm.queue({"title": "Data Analyst", "required_skills": ["SQL"]})
    posting = generate_posting("Data Analyst wanted. SQL.", fake_llm, search_fn=search_empty)
    md = posting.markdown
    assert posting.about_company is None
    assert "About the Company" not in md
    assert md.startswith("# Data Analyst\n")
    for label in ["Employment Type", "Experience", "Salary", "Location", "N/A", "None"]:
        assert label not in md
    assert "## Required Skills\n- SQL" in md
    assert "Responsibilities" not in md
    assert "## How to Apply" in md
    assert len(fake_llm.calls) == 1  # no company -> no summary call


def test_generate_posting_search_failure_still_posts(fake_llm, sample_jd):
    fake_llm.queue(sample_jd)
    posting = generate_posting(JD_TEXT, fake_llm, search_fn=search_raises)
    assert posting.about_company is None
    assert "About the Company" not in posting.markdown


def test_generate_posting_uses_application_process_from_jd(fake_llm):
    jd_text = "Backend Dev at Initech.\nTo apply, email your CV to jobs@initech.example by 30 June."
    fake_llm.queue({"title": "Backend Dev", "company": "Initech", "other_details": ["Health insurance"]})
    fake_llm.queue_text("Initech builds payroll software.")
    posting = generate_posting(jd_text, fake_llm, search_fn=search_ok)
    assert "jobs@initech.example" in posting.application_process
    assert "RECRUITER" not in posting.markdown
    assert "- Health insurance" in posting.markdown


def test_generate_posting_paraphrased_other_details_never_become_application(fake_llm):
    # other_details come from the LLM (may be paraphrased) -> never used as application text
    fake_llm.queue({"title": "Dev", "other_details": ["Apply via the careers page", "Free lunch"]})
    posting = generate_posting("Dev job. Free lunch.", fake_llm, search_fn=search_empty)
    assert posting.application_process == APPLY_PLACEHOLDER
    assert posting.other_details == ["Apply via the careers page", "Free lunch"]


def test_generate_posting_empty_jd(fake_llm):
    with pytest.raises(ValueError):
        generate_posting("  ", fake_llm, search_fn=search_ok)


# ---------------------------------------------------------------- recommend_platform


def test_platform_india_intern():
    jd = JobDescription(title="Marketing Intern", employment_type="Internship", location="Pune, India")
    rec = recommend_platform(jd)
    assert rec.platform == "Internshala"
    assert "Marketing Intern" in rec.reason and "India" in rec.reason
    assert rec.alternatives and "Internshala" not in rec.alternatives


def test_platform_intern_outside_india():
    rec = recommend_platform(JobDescription(title="Software Intern", location="Austin, TX"))
    assert rec.platform == "LinkedIn"
    assert rec.reason


def test_platform_us_remote_senior_engineer():
    jd = JobDescription(title="Senior Software Engineer", location="Remote (US)", employment_type="Full-time")
    rec = recommend_platform(jd)
    assert rec.platform == "We Work Remotely"
    assert "LinkedIn" in rec.alternatives
    assert "remote" in rec.reason.lower()


def test_platform_designer():
    rec = recommend_platform(JobDescription(title="Senior UI/UX Designer", location="Berlin"))
    assert rec.platform == "Dribbble"
    assert rec.reason


def test_platform_india_role(sample_jd):
    rec = recommend_platform(sample_jd)
    assert rec.platform == "Naukri"
    assert "Bengaluru" in rec.reason
    assert 1 <= len(rec.alternatives) <= 3


def test_platform_executive_and_startup_and_default():
    assert recommend_platform(JobDescription(title="VP of Sales", location="London")).platform == "LinkedIn"
    startup = JobDescription(title="Growth Marketer", location="London", raw_text="Join our early-stage startup")
    assert recommend_platform(startup).platform == "Wellfound"
    generic = recommend_platform(JobDescription(title="Accountant", location="Chicago"))
    assert generic.platform == "LinkedIn"
    assert generic.reason and generic.alternatives


def test_platform_empty_jd_still_works():
    rec = recommend_platform(JobDescription())
    assert rec.platform == "LinkedIn" and rec.reason


def test_platform_llm_refines(fake_llm, sample_jd):
    fake_llm.queue({"platform": "Instahyre", "reason": "Curated tech hiring in Bengaluru.", "alternatives": ["Naukri", "Instahyre"]})
    rec = recommend_platform(sample_jd, fake_llm)
    assert rec.platform == "Instahyre"
    assert rec.alternatives == ["Naukri"]
    assert fake_llm.calls[0]["schema"] is PlatformRecommendation


def test_platform_llm_failure_falls_back_to_rules(fake_llm, sample_jd):
    fake_llm.queue(LLMError("boom"))
    assert recommend_platform(sample_jd, fake_llm) == recommend_platform(sample_jd)


def test_platform_llm_empty_answer_falls_back(fake_llm, sample_jd):
    fake_llm.queue({"platform": "  ", "reason": ""})
    assert recommend_platform(sample_jd, fake_llm) == recommend_platform(sample_jd)


# ---------------------------------------------------------------- review round 1 regressions

SAMPLES = Path(__file__).resolve().parent.parent / "data" / "sample_jds"


def _norm(t):
    return " ".join(t.split())


def test_application_sample_backend_has_real_section():
    text = (SAMPLES / "backend_python_engineer.txt").read_text()
    app = _application_from_text(text)
    assert app.startswith("Send your CV") and "careers@example.com" in app
    assert len(app) > 300  # no length cap
    assert _norm(app) in _norm(text)
    assert app != "How to Apply"


def test_application_sample_intern_uses_placeholder(fake_llm):
    text = (SAMPLES / "frontend_intern.txt").read_text()
    assert _application_from_text(text) is None
    fake_llm.queue({"title": "Frontend Developer Intern"})
    posting = generate_posting(text, fake_llm, search_fn=search_empty)
    assert posting.application_process == APPLY_PLACEHOLDER
    assert "can apply" not in posting.markdown


def test_application_heading_then_next_line():
    app = _application_from_text("Intro text.\n\nHow to apply:\nSend CV to careers@initech.example before 30 June\n")
    assert app == "Send CV to careers@initech.example before 30 June"


def test_application_inline_heading_and_stops_at_next_heading():
    text = "Application process: Email jobs@x.example\nWe reply fast.\n\nBenefits\n- Free lunch\n"
    assert _application_from_text(text) == "Email jobs@x.example\nWe reply fast."


def test_application_heading_only_never_counts():
    assert _application_from_text("Responsibilities\n- Code\n\nHow to Apply\n") is None


@pytest.mark.parametrize(
    "line",
    [
        "Build web applications",
        "Submit pull requests daily",
        "Experience with e-mail marketing tools",
        "We welcome applications from all backgrounds",
        "Review submitted applications from partners",
        "Freshers welcome. Final-year students and recent graduates can apply.",
    ],
)
def test_application_loose_matches_rejected(line):
    assert _application_from_text(line) is None


def test_application_contact_sentence_outside_section_is_verbatim():
    text = "We are hiring.   Please send your CV to hr@initech.example   today. Build web applications."
    app = _application_from_text(text)
    assert app == "Please send your CV to hr@initech.example today."
    assert _norm(app) in _norm(text)


@pytest.mark.parametrize(
    "salary,text",
    [
        ("INR 25-35 LPA", "Posted in 2025. Great team."),
        ("₹10-15 LPA", "10+ years experience required"),
        ("$20k", "Founded 2024. Salary is competitive."),
    ],
)
def test_salary_false_accepts_rejected(salary, text):
    assert not _salary_supported(salary, text)


@pytest.mark.parametrize(
    "salary,text",
    [
        ("$120,000", "Pay: $120k per year"),
        ("£50,000 - £60,000", "Salary 50k-60k"),
        ("$1.5k", "Salary: 1500 per month"),
        ("INR 25-35 LPA", "CTC: 25 to 35 LPA"),
        ("INR 18,00,000 - 28,00,000 per annum", "Salary Range: INR 18,00,000 - 28,00,000 per annum (fixed)"),
        ("Competitive", "We offer a competitive package"),
    ],
)
def test_salary_false_drops_fixed(salary, text):
    assert _salary_supported(salary, text)


def test_salary_non_numeric_needs_wording_in_jd():
    assert not _salary_supported("Competitive", "Great perks.")


def test_extract_drops_unsupported_company_location_type_and_placeholders(fake_llm):
    fake_llm.queue(
        {
            "title": "Dev",
            "company": "Globex",
            "location": "Paris",
            "employment_type": "Contract",
            "salary_range": "TBD",
            "required_skills": ["N/A", "None", "Python", "not mentioned in JD."],
        }
    )
    jd = extract_jd_fields("Dev at Initech in Berlin. Full-time. Python.", fake_llm)
    assert jd.company is None and jd.location is None and jd.employment_type is None
    assert jd.salary_range is None
    assert jd.required_skills == ["Python"]


def test_extract_keeps_supported_company_location_type(fake_llm):
    fake_llm.queue({"company": "initech", "location": "Berlin", "employment_type": "Full time"})
    jd = extract_jd_fields("Dev at Initech in  Berlin. Full-time.", fake_llm)
    assert (jd.company, jd.location, jd.employment_type) == ("initech", "Berlin", "Full time")


@pytest.mark.parametrize("value", ["TBD", "Not disclosed.", "unspecified", "-", "Not provided", "not applicable", "Not stated", "not mentioned in JD"])
def test_extract_placeholder_normalisation(fake_llm, value):
    fake_llm.queue({"title": "Dev", "location": value})
    assert extract_jd_fields("Dev job", fake_llm).location is None


@pytest.mark.parametrize(
    "reply",
    [
        "NO_INFO: the snippets do not mention Initech.",
        "There is no information. NO_INFO",
        "I'm sorry, but the search results do not contain info about Initech.",
        "I could not find info about Initech, but here is a guess: it probably makes software.",
    ],
)
def test_research_company_refusals_not_published(fake_llm, reply):
    fake_llm.queue_text(reply)
    assert research_company("Initech", fake_llm, search_fn=search_ok) == (None, [])


def test_research_company_only_snippets_mentioning_company(fake_llm):
    def search(query, max_results=5):
        return [
            {"title": "Other Corp", "url": "https://other.example", "snippet": "Other Corp sells shoes."},
            {"title": "Initech Inc", "url": "https://initech.example", "snippet": "Initech builds software."},
        ]

    fake_llm.queue_text("Initech builds software.")
    text, sources = research_company("Initech Inc.", fake_llm, search_fn=search)
    assert sources == ["https://initech.example"]
    assert "Other Corp sells shoes" not in fake_llm.calls[0]["user"]


def test_research_company_no_snippet_mentions_company(fake_llm):
    def search(query, max_results=5):
        return [{"title": "Unrelated", "url": "https://x.example", "snippet": "Nothing relevant."}]

    assert research_company("Initech", fake_llm, search_fn=search) == (None, [])
    assert fake_llm.calls == []


def test_research_company_strips_urls_from_text(fake_llm):
    fake_llm.queue_text("Initech builds payroll software (see https://initech.example/about) [1] and more.")
    text, _ = research_company("Initech", fake_llm, search_fn=search_ok)
    assert "http" not in text and "[1]" not in text
    assert text == "Initech builds payroll software and more."


def _platform(**kw):
    return recommend_platform(JobDescription(**kw))


@pytest.mark.parametrize(
    "kw",
    [
        {"title": "Developer", "experience_required": "5+ years (freshers need not apply)", "location": "Pune, India"},
        {"title": "Developer", "employment_type": "Full-time (not an internship)", "location": "Pune, India"},
        {"title": "Developer", "experience_required": "Not entry-level, 7 years", "location": "Pune, India"},
    ],
)
def test_platform_negated_entry_level_signals(kw):
    rec = _platform(**kw)
    assert rec.platform != "Internshala"
    assert "fresher" not in rec.reason and "internship" not in rec.reason


@pytest.mark.parametrize("loc", ["Austin (remote not available)", "No remote work, Berlin", "Austin, TX (no remote)"])
def test_platform_negated_remote(loc):
    assert _platform(title="Software Engineer", location=loc).platform != "We Work Remotely"


@pytest.mark.parametrize(
    "raw",
    ["We are not a startup", "We compete with startups", "A seed company", "Series A license required"],
)
def test_platform_startup_not_triggered(raw):
    assert _platform(title="Marketer", location="London", raw_text=raw).platform != "Wellfound"


def test_platform_startup_positive():
    assert _platform(title="Marketer", location="London", raw_text="We are an early-stage startup.").platform == "Wellfound"


@pytest.mark.parametrize("title", ["Management Trainee", "Apprentice Electrician"])
def test_platform_trainee_reason_wording(title):
    rec = _platform(title=title, location="Pune, India")
    assert "entry-level/trainee role" in rec.reason
    assert "an internship" not in rec.reason


@pytest.mark.parametrize("loc", ["Remote, India", "Work from home - Bengaluru"])
def test_platform_remote_india_is_naukri(loc):
    rec = _platform(title="Software Engineer", location=loc)
    assert rec.platform == "Naukri"
    assert "We Work Remotely" in rec.alternatives and "LinkedIn" in rec.alternatives


def test_platform_delhi_ny_not_india():
    assert _platform(title="Accountant", location="Delhi, NY").platform != "Naukri"
    assert _platform(title="Accountant", location="New Delhi").platform == "Naukri"


def test_platform_ux_researcher_not_dribbble():
    assert _platform(title="Lead UX Researcher", location="London").platform != "Dribbble"


def test_markdown_header_injection_collapsed():
    posting = JobPosting(
        title="Dev\n## Injected",
        company="Co\n# Evil",
        about_company="Line one.\n## Fake heading",
        required_skills=["Python\n## Skill heading"],
        application_process="Send CV to a@b.example\n# Not a heading",
    )
    md = render_markdown(posting)
    headings = [l for l in md.splitlines() if l.startswith("#")]
    assert headings[0] == "# Dev ## Injected - Co # Evil"
    assert all(h.startswith("## ") for h in headings[1:])
    assert not any(h in {"## Injected", "## Fake heading", "## Skill heading"} for h in headings)
    assert "\\# Not a heading" in md


def test_render_markdown_none_application_uses_placeholder():
    md = render_markdown(JobPosting(title="Dev"))
    assert "None" not in md
    assert APPLY_PLACEHOLDER in md
