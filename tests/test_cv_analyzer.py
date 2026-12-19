"""Tests for agents/cv_analyzer.py using the shared FakeLLM."""
from __future__ import annotations

import pymupdf
import pytest

from agents import cv_analyzer as cva
from agents.cv_analyzer import (
    analyze_batch,
    build_results_table,
    extract_profile,
    parse_jd,
    score_candidate,
)
from utils.llm import LLMError
from utils.parser import ParseError, UnsupportedFileError
from utils.schemas import (
    RESULTS_COLUMNS,
    CandidateLinks,
    CandidateProfile,
    CandidateResult,
    CheckStatus,
    CVProject,
    EducationEntry,
    ExperienceEntry,
    GitHubResult,
    JobDescription,
    LinkCheck,
    LinkedInResult,
    ProjectRepoMatch,
    ScoreResult,
    VerificationReport,
)


# -- helpers ------------------------------------------------------------------
def make_pdf(lines: list[str], uris: list[str] | None = None) -> bytes:
    doc = pymupdf.open()
    page = doc.new_page()
    for i, line in enumerate(lines):
        page.insert_text((72, 72 + 20 * i), line, fontsize=11)
    for i, uri in enumerate(uris or []):
        page.insert_link(
            {"kind": pymupdf.LINK_URI, "from": pymupdf.Rect(72, 300 + 20 * i, 200, 315 + 20 * i), "uri": uri}
        )
    return doc.tobytes()


def fit(score: float = 8.0, **kw) -> dict:
    return {"score": score, "reasons": ["Strong Python evidence"], "matched_skills": ["Python"], "missing_skills": [], **kw}


def check(kind, status, url="https://x.dev", summary="ok", **kw) -> LinkCheck:
    return LinkCheck(kind=kind, url=url, status=status, summary=summary, **kw)


def good_verification(profile: CandidateProfile) -> VerificationReport:
    """Everything provided and verified; every project matched to an own (non-fork) repo."""
    return VerificationReport(
        github=GitHubResult(
            profile_url=profile.links.github,
            username="ashaverma",
            status=CheckStatus.VERIFIED,
            project_matches=[
                ProjectRepoMatch(project_name=p.name, matched=True, repo_name=p.name, is_fork=False)
                for p in profile.projects
            ],
            checks=[check("github_profile", CheckStatus.VERIFIED, profile.links.github)],
        ),
        project_urls=[check("project_url", CheckStatus.VERIFIED, u) for u in profile.links.project_urls],
        linkedin=LinkedInResult(
            url=profile.links.linkedin,
            status=CheckStatus.VERIFIED,
            checks=[check("linkedin", CheckStatus.VERIFIED, profile.links.linkedin)],
        ),
    )


# -- parse_jd -----------------------------------------------------------------
def test_parse_jd_sets_raw_text(fake_llm):
    fake_llm.queue({"title": "Data Engineer", "required_skills": ["SQL"], "raw_text": "ignored"})
    jd = parse_jd("We need a Data Engineer with SQL.", fake_llm)
    assert jd.title == "Data Engineer" and jd.required_skills == ["SQL"]
    assert jd.raw_text == "We need a Data Engineer with SQL."
    assert fake_llm.calls[0]["schema"] is JobDescription


@pytest.mark.parametrize("text", ["", "   \n\t"])
def test_parse_jd_empty_raises(fake_llm, text):
    with pytest.raises(ValueError):
        parse_jd(text, fake_llm)
    assert fake_llm.calls == []


# -- extract_profile ----------------------------------------------------------
CV_LINES = [
    "Asha Verma",
    "asha.verma@example.com",
    "Backend Engineer at Acme Corp",
    "Projects: invoice-parser (https://invoice-parser.example.com)",
    "GitHub: github.com/ashaverma",
]


def test_extract_profile_drops_invented_links_and_keeps_real(fake_llm):
    data = make_pdf(CV_LINES, uris=["https://www.linkedin.com/in/ashaverma"])
    fake_llm.queue(
        {
            "name": "Asha Verma",
            "email": "invented@nowhere.com",
            "skills": ["Python"],
            "projects": [
                {"name": "invoice-parser", "url": "https://invoice-parser.example.com"},
                {"name": "ghost", "url": "https://ghost-project.example.org"},
            ],
            "links": {
                "github": "https://github.com/someoneelse",
                "linkedin": "https://linkedin.com/in/fake-profile",
                "project_urls": ["https://invoice-parser.example.com", "https://made-up.example.net"],
            },
        }
    )
    p = extract_profile("asha.pdf", data, fake_llm)
    assert p.links.github == "https://github.com/ashaverma"
    assert p.links.linkedin == "https://www.linkedin.com/in/ashaverma"  # annotation-only link found
    assert p.links.project_urls == ["https://invoice-parser.example.com"]
    projects = {pr.name: pr.url for pr in p.projects}
    assert projects == {"invoice-parser": "https://invoice-parser.example.com", "ghost": None}
    assert p.email == "asha.verma@example.com"  # LLM email not in text -> regex
    assert p.source_file == "asha.pdf"
    assert "Backend Engineer" in p.raw_text


def test_extract_profile_adds_links_llm_missed_and_keeps_llm_email_in_text(fake_llm):
    fake_llm.queue({"name": "Asha Verma", "email": "ASHA.verma@example.com"})
    p = extract_profile("a.pdf", make_pdf(CV_LINES), fake_llm)
    assert p.links.github == "https://github.com/ashaverma"
    assert p.links.project_urls == ["https://invoice-parser.example.com"]
    assert p.email == "ASHA.verma@example.com"


def test_extract_profile_never_invents_when_no_links_in_cv(fake_llm):
    fake_llm.queue({"links": {"github": "https://github.com/x", "linkedin": "https://linkedin.com/in/x"}, "phone": "+91 99999 00000"})
    p = extract_profile("a.pdf", make_pdf(["Just a name", "Some skills"]), fake_llm)
    assert p.links == CandidateLinks()
    assert p.phone is None
    assert p.email is None


def test_extract_profile_image_only_pdf(fake_llm):
    doc = pymupdf.open()
    doc.new_page().draw_rect(pymupdf.Rect(50, 50, 200, 200), fill=(0, 0, 0))
    with pytest.raises(ParseError, match="no extractable text"):
        extract_profile("scan.pdf", doc.tobytes(), fake_llm)
    assert fake_llm.calls == []


def test_extract_profile_unsupported(fake_llm):
    with pytest.raises(UnsupportedFileError):
        extract_profile("cv.txt", b"hello", fake_llm)


# -- score_candidate ----------------------------------------------------------
def test_score_uses_llm_score_when_fully_verified(fake_llm, sample_profile, sample_jd):
    fake_llm.queue(fit(8.0))
    r = score_candidate(sample_profile, sample_jd, good_verification(sample_profile), fake_llm)
    assert r.score == 8.0 and r.confidence == "high"
    assert r.matched_skills == ["Python"]
    assert r.reasons[0] == "Strong Python evidence"


def test_score_prompt_penalises_keyword_stuffing_not_formatting(fake_llm, sample_profile, sample_jd):
    fake_llm.queue(fit(5.0))
    score_candidate(sample_profile, sample_jd, None, fake_llm)
    system = fake_llm.calls[0]["system"].lower()
    assert "keyword stuffing" in system
    assert "evidence" in system
    assert "do not penalise unusual formatting" in system
    assert "asha" not in fake_llm.calls[0]["user"].lower()  # name/email withheld from the LLM


def test_score_unmatched_project_lowers_score(fake_llm, sample_profile, sample_jd):
    v = good_verification(sample_profile)
    v.github.project_matches[1] = ProjectRepoMatch(project_name="task-tracker", matched=False)
    fake_llm.queue(fit(8.0))
    r = score_candidate(sample_profile, sample_jd, v, fake_llm)
    assert r.score == pytest.approx(8.0 - cva.PENALTY_UNMATCHED_PROJECT)
    assert any("task-tracker" in n and "no matching" in n for n in r.verification_notes)
    assert any("reduced" in x.lower() and "verification" in x.lower() for x in r.reasons)
    assert r.confidence == "high"


def test_score_fork_not_counted_as_own_work(fake_llm, sample_profile, sample_jd):
    v = good_verification(sample_profile)
    v.github.project_matches[0] = ProjectRepoMatch(
        project_name="invoice-parser", matched=True, repo_name="invoice-parser", is_fork=True
    )
    fake_llm.queue(fit(8.0))
    r = score_candidate(sample_profile, sample_jd, v, fake_llm)
    assert r.score == pytest.approx(8.0 - cva.PENALTY_FORK_PROJECT)
    assert any("fork" in n for n in r.verification_notes)


def test_score_dead_project_url_lowers_score(fake_llm, sample_profile, sample_jd):
    v = good_verification(sample_profile)
    v.project_urls = [check("project_url", CheckStatus.FAILED, "https://invoice-parser.example.com", "HTTP 404")]
    fake_llm.queue(fit(8.0))
    r = score_candidate(sample_profile, sample_jd, v, fake_llm)
    assert r.score == pytest.approx(8.0 - cva.PENALTY_DEAD_PROJECT_URL)
    assert any("broken" in n and "404" in n for n in r.verification_notes)
    assert r.confidence == "high"


def test_score_linkedin_mismatch_small_penalty_and_notes(fake_llm, sample_profile, sample_jd):
    v = good_verification(sample_profile)
    v.linkedin = LinkedInResult(
        url=sample_profile.links.linkedin,
        status=CheckStatus.MISMATCH,
        mismatches=["Company differs: CV says Acme Corp, LinkedIn says Hooli"],
        missing_on_linkedin=["AWS certification"],
    )
    fake_llm.queue(fit(8.0))
    r = score_candidate(sample_profile, sample_jd, v, fake_llm)
    assert r.score == pytest.approx(8.0 - cva.PENALTY_LINKEDIN_MISMATCH)
    assert cva.PENALTY_LINKEDIN_MISMATCH < cva.PENALTY_UNMATCHED_PROJECT  # "small"
    assert any("Hooli" in n for n in r.verification_notes)
    assert any("AWS certification" in n for n in r.verification_notes)


@pytest.mark.parametrize(
    "status", [CheckStatus.COULD_NOT_VERIFY, CheckStatus.FAILED, CheckStatus.NOT_PROVIDED]
)
def test_linkedin_unverifiable_lowers_confidence_not_score(fake_llm, sample_profile, sample_jd, status):
    verified = good_verification(sample_profile)
    fake_llm.queue(fit(7.0))
    base = score_candidate(sample_profile, sample_jd, verified, fake_llm)

    blocked = good_verification(sample_profile)
    blocked.linkedin = LinkedInResult(
        url=sample_profile.links.linkedin, status=status, failure_reason="login wall"
    )
    fake_llm.queue(fit(7.0))
    r = score_candidate(sample_profile, sample_jd, blocked, fake_llm)

    assert r.score == base.score == 7.0
    assert base.confidence == "high"
    assert r.confidence == "medium"
    assert any("LinkedIn" in n for n in r.verification_notes)


def test_missing_links_lower_confidence_only(fake_llm, sample_jd):
    profile = CandidateProfile(name="No Links", skills=["Python"])
    verification = VerificationReport()  # nothing provided/checked
    fake_llm.queue(fit(6.0))
    r = score_candidate(profile, sample_jd, verification, fake_llm)
    assert r.score == 6.0
    assert r.confidence == "low"  # three missing sources, floored at low


def test_no_verification_gives_low_confidence_unchanged_score(fake_llm, sample_profile, sample_jd):
    fake_llm.queue(fit(6.5))
    r = score_candidate(sample_profile, sample_jd, None, fake_llm)
    assert r.score == 6.5 and r.confidence == "low"


def test_github_could_not_verify_does_not_penalise_unmatched_projects(fake_llm, sample_profile, sample_jd):
    v = good_verification(sample_profile)
    v.github = GitHubResult(
        profile_url=sample_profile.links.github,
        status=CheckStatus.COULD_NOT_VERIFY,
        project_matches=[ProjectRepoMatch(project_name="invoice-parser", matched=False)],
    )
    fake_llm.queue(fit(8.0))
    r = score_candidate(sample_profile, sample_jd, v, fake_llm)
    assert r.score == 8.0 and r.confidence == "medium"


def test_penalties_capped_and_score_clamped(fake_llm, sample_profile, sample_jd):
    v = good_verification(sample_profile)
    v.github.project_matches = [ProjectRepoMatch(project_name=f"p{i}", matched=False) for i in range(20)]
    fake_llm.queue(fit(2.0))
    r = score_candidate(sample_profile, sample_jd, v, fake_llm)
    assert r.score == 0.0

    fake_llm.queue(fit(14.0))  # LLM overshoots
    assert score_candidate(sample_profile, sample_jd, good_verification(sample_profile), fake_llm).score == 10.0
    fake_llm.queue(fit(-3.0))
    assert score_candidate(sample_profile, sample_jd, good_verification(sample_profile), fake_llm).score == 0.0

    v2 = good_verification(sample_profile)
    v2.github.project_matches = [ProjectRepoMatch(project_name=f"p{i}", matched=False) for i in range(20)]
    fake_llm.queue(fit(9.0))
    assert score_candidate(sample_profile, sample_jd, v2, fake_llm).score == pytest.approx(9.0 - cva.MAX_VERIFICATION_PENALTY)


def test_no_rejected_status_anywhere(fake_llm, sample_profile, sample_jd):
    fake_llm.queue(fit(0.0))
    r = score_candidate(sample_profile, sample_jd, None, fake_llm)
    assert "rejected" not in r.model_dump_json().lower()


# -- build_results_table ------------------------------------------------------
def result(name="A", score=None, **profile_kw) -> CandidateResult:
    return CandidateResult(
        profile=CandidateProfile(name=name, **profile_kw),
        score=ScoreResult(score=score, confidence="high") if score is not None else None,
    )


def test_table_columns_exact_order_and_sorting(sample_profile):
    results = [
        result("Low", 3.0),
        result("Unscored"),
        CandidateResult(profile=sample_profile, score=ScoreResult(score=9.0, confidence="high")),
        result("Mid", 6.5),
        result("Unscored2"),
    ]
    table = build_results_table(results)
    assert all(list(row.keys()) == RESULTS_COLUMNS for row in table)
    assert [r["Name"] for r in table] == ["Asha Verma", "Mid", "Low", "Unscored", "Unscored2"]
    assert [r["Score /10"] for r in table] == [9.0, 6.5, 3.0, None, None]


def test_table_cells_full_profile(sample_profile):
    r = CandidateResult(profile=sample_profile, verification=good_verification(sample_profile),
                        score=ScoreResult(score=8.0, confidence="high"))
    row = build_results_table([r])[0]
    assert row["Name"] == "Asha Verma"
    assert row["Email"] == "asha.verma@example.com"
    assert row["LinkedIn"] == "https://www.linkedin.com/in/ashaverma"
    assert row["GitHub"] == "https://github.com/ashaverma"
    assert row["Skills"] == "Python, FastAPI, PostgreSQL, Docker, AWS"
    assert row["Qualification"] == "B.Tech Computer Science"
    assert row["Graduation Year"] == 2019
    assert row["Experience"] == "5 yrs — Backend Engineer @ Acme Corp"
    assert row["Score /10"] == 8.0


def test_table_linkedin_and_github_suffixes(sample_profile):
    v = good_verification(sample_profile)
    v.linkedin = LinkedInResult(url=sample_profile.links.linkedin, status=CheckStatus.COULD_NOT_VERIFY)
    v.github = GitHubResult(
        profile_url=sample_profile.links.github,
        status=CheckStatus.FAILED,
        checks=[check("github_profile", CheckStatus.FAILED, sample_profile.links.github, error="HTTP 404 Not Found")],
    )
    row = build_results_table([CandidateResult(profile=sample_profile, verification=v)])[0]
    assert row["LinkedIn"] == "https://www.linkedin.com/in/ashaverma (could not be verified)"
    assert row["GitHub"] == "https://github.com/ashaverma (not found)"

    # Ambiguous FAILED without 404 -> (not verified), not falsely labeled (not found).
    v.github = GitHubResult(
        profile_url=sample_profile.links.github,
        status=CheckStatus.FAILED,
        checks=[check("github_profile", CheckStatus.FAILED, sample_profile.links.github)],
    )
    row = build_results_table([CandidateResult(profile=sample_profile, verification=v)])[0]
    assert row["GitHub"] == "https://github.com/ashaverma (not verified)"

    v.linkedin.status = CheckStatus.FAILED
    row = build_results_table([CandidateResult(profile=sample_profile, verification=v)])[0]
    assert row["LinkedIn"].endswith("(could not be verified)")

    # No verification at all: explicitly marked unverified (never silently treated as verified)
    row = build_results_table([CandidateResult(profile=sample_profile)])[0]
    assert row["LinkedIn"] == "https://www.linkedin.com/in/ashaverma (could not be verified)"
    assert row["GitHub"] == "https://github.com/ashaverma (not verified)"


def test_table_missing_data_is_graceful():
    row = build_results_table([CandidateResult(profile=CandidateProfile(source_file="x.pdf"), errors=["boom"])])[0]
    assert list(row) == RESULTS_COLUMNS
    assert row["Name"] == "x.pdf (could not be read)"
    assert row["LinkedIn"] == "Not provided" and row["GitHub"] == "Not provided"
    assert row["Skills"] == "" and row["Experience"] == "" and row["Qualification"] == ""
    assert row["Graduation Year"] is None and row["Score /10"] is None


def test_table_experience_partial_forms():
    def exp(**kw):
        return build_results_table([result(**kw)])[0]["Experience"]

    assert exp(total_experience_years=3.5) == "3.5 yrs"
    assert exp(total_experience_years=1.0) == "1 yr"
    assert exp(experience=[ExperienceEntry(title="Dev")]) == "Dev"
    assert exp(experience=[ExperienceEntry(company="Acme")]) == "@ Acme"
    assert exp(total_experience_years=3.5, experience=[ExperienceEntry(title="SWE", company="Acme")]) == "3.5 yrs — SWE @ Acme"


def test_table_picks_highest_qualification():
    row = build_results_table(
        [
            result(
                education=[
                    EducationEntry(qualification="B.Tech Computer Science", graduation_year=2018),
                    EducationEntry(qualification="M.Tech AI", graduation_year=2020),
                    EducationEntry(qualification="Diploma", graduation_year=2014),
                ]
            )
        ]
    )[0]
    assert row["Qualification"] == "M.Tech AI" and row["Graduation Year"] == 2020


# -- analyze_batch ------------------------------------------------------------
JD_DICT = {"title": "Backend Engineer", "required_skills": ["Python"]}


def profile_dict(name):
    return {"name": name, "skills": ["Python"]}


def two_good_cvs():
    return [
        ("a.pdf", make_pdf(["Alice Smith", "alice@example.com", "github.com/alice"])),
        ("b.pdf", make_pdf(["Bob Jones", "bob@example.com"])),
    ]


def test_batch_happy_path_with_progress(fake_llm):
    fake_llm.queue(JD_DICT).queue(profile_dict("Alice")).queue(fit(9.0)).queue(profile_dict("Bob")).queue(fit(4.0))
    seen = []
    results = analyze_batch("JD text", two_good_cvs(), fake_llm, progress_cb=lambda i, n, f: seen.append((i, n, f)))
    assert [r.profile.name for r in results] == ["Alice", "Bob"]
    assert [r.score.score for r in results] == [9.0, 4.0]
    assert all(r.errors == [] for r in results)
    assert seen == [(1, 2, "a.pdf"), (2, 2, "b.pdf")]
    assert results[0].profile.links.github == "https://github.com/alice"
    table = build_results_table(results)
    assert [t["Name"] for t in table] == ["Alice", "Bob"]


def test_batch_error_isolation(fake_llm):
    files = [
        ("notes.txt", b"hello"),  # unsupported
        ("broken.pdf", b"garbage"),  # corrupt
        ("llmfail.pdf", make_pdf(["Carol", "carol@example.com"])),  # LLM fails extracting
        ("scorefail.pdf", make_pdf(["Dan", "dan@example.com"])),  # LLM fails scoring
        ("ok.pdf", make_pdf(["Eve", "eve@example.com"])),
    ]
    fake_llm.queue(JD_DICT)
    fake_llm.queue(LLMError("boom-extract"))
    fake_llm.queue(profile_dict("Dan")).queue(LLMError("boom-score"))
    fake_llm.queue(profile_dict("Eve")).queue(fit(7.0))
    results = analyze_batch("JD", files, fake_llm)

    assert len(results) == 5
    assert [r.profile.source_file for r in results] == [f for f, _ in files]
    assert "UnsupportedFileError" in results[0].errors[0]
    assert "ParseError" in results[1].errors[0]
    assert "boom-extract" in results[2].errors[0]
    assert results[3].profile.name == "Dan" and results[3].score is None and "boom-score" in results[3].errors[0]
    assert results[4].errors == [] and results[4].score.score == 7.0
    # failed rows still render, unscored last
    table = build_results_table(results)
    assert table[0]["Name"] == "Eve"
    assert [t["Score /10"] for t in table[1:]] == [None] * 4


def test_batch_bad_jd_raises(fake_llm):
    with pytest.raises(ValueError):
        analyze_batch("  ", two_good_cvs(), fake_llm)


def test_batch_verify_fn_applied_and_failure_isolated(fake_llm, storage):
    files = two_good_cvs()
    fake_llm.queue(JD_DICT).queue(profile_dict("Alice")).queue(fit(8.0)).queue(profile_dict("Bob")).queue(fit(8.0))
    calls = []

    def verify(profile: CandidateProfile) -> VerificationReport:
        calls.append(profile.name)
        if profile.name == "Bob":
            raise RuntimeError("browser crashed")
        return VerificationReport(
            project_urls=[check("project_url", CheckStatus.FAILED, "https://dead.example", "HTTP 500")]
        )

    results = analyze_batch("JD", files, fake_llm, verify_fn=verify)
    assert calls == ["Alice", "Bob"]
    assert results[0].verification is not None
    assert results[0].score.score == pytest.approx(8.0 - cva.PENALTY_DEAD_PROJECT_URL)
    assert results[1].verification is None
    assert any("browser crashed" in e for e in results[1].errors)
    assert results[1].score is not None and results[1].score.confidence == "low"


def test_batch_storage_logging(fake_llm, storage):
    files = [("a.pdf", make_pdf(["Alice", "alice@example.com"])), ("bad.txt", b"x")]
    fake_llm.queue(JD_DICT).queue(profile_dict("Alice")).queue(fit(8.0))

    def verify(profile):
        return VerificationReport(
            github=GitHubResult(
                status=CheckStatus.VERIFIED,
                checks=[check("github_profile", CheckStatus.VERIFIED, "https://github.com/alice")],
            ),
            project_urls=[check("project_url", CheckStatus.VERIFIED, "https://alice.dev")],
            linkedin=LinkedInResult(
                status=CheckStatus.COULD_NOT_VERIFY,
                failure_reason="login wall",
                checks=[check("linkedin", CheckStatus.COULD_NOT_VERIFY, "https://linkedin.com/in/alice", "login wall")],
            ),
        )

    results = analyze_batch("JD", files, fake_llm, verify_fn=verify, storage=storage, run_id="run-1")
    saved = storage.list_candidates("run-1")
    assert len(saved) == 2  # failed CV is stored too
    assert saved[0].profile.name == "Alice" and saved[0].score.score == 8.0
    assert saved[1].errors
    checks = storage.list_link_checks()
    assert [c.kind for c in checks] == ["github_profile", "project_url", "linkedin"]
    assert checks[2].status == CheckStatus.COULD_NOT_VERIFY
    assert results[0].score.confidence == "medium"  # LinkedIn blocked: confidence only


def test_batch_storage_failure_does_not_crash(fake_llm):
    class BrokenStorage:
        def save_candidate(self, run_id, result):
            raise RuntimeError("db down")

        def log_link_check(self, candidate_id, check):
            raise RuntimeError("db down")

    fake_llm.queue(JD_DICT).queue(profile_dict("Alice")).queue(fit(8.0))
    results = analyze_batch("JD", [two_good_cvs()[0]], fake_llm, storage=BrokenStorage())
    assert results[0].score.score == 8.0
    assert any("db down" in e for e in results[0].errors)
