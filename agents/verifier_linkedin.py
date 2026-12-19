"""LinkedIn verification: open the profile (or take pasted text / PDF export) and
compare it with the CV. Nothing is ever guessed: values are only reported when
they literally appear in the page/text."""
from __future__ import annotations

import difflib
import logging
import re
from typing import Any, Iterable, Literal
from urllib.parse import urlsplit

from pydantic import BaseModel, Field

from agents.verifier_browser import PageResult, open_page
from utils.config import Settings
from utils.schemas import CandidateProfile, CheckStatus, LinkCheck, LinkedInResult

logger = logging.getLogger(__name__)

Source = Literal["browser", "pasted_text", "pdf_export"]
_YEAR_RE = re.compile(r"\b(19[89]\d|20\d{2})\b")
_MAX_LLM_CHARS = 12_000
_LEGAL_SUFFIXES = {
    "inc", "incorporated", "corp", "corporation", "ltd", "limited", "llc", "llp", "pvt",
    "private", "plc", "gmbh", "co", "company", "sa", "ag",
}
_PROFILE_HEADINGS = {"experience", "education", "about", "skills", "projects", "activity"}
_LOGIN_PATH_MARKERS = ("/authwall", "/login", "/signup", "/checkpoint", "/uas/login", "/uas/")
_LOGIN_TEXT = re.compile(
    r"sign in|join linkedin|join now|log in to linkedin|new to linkedin|agree & join", re.I
)
_BLOCKED_TEXT = re.compile(
    r"access denied|request denied|unusual activity|verify you are (a )?human|"
    r"are you a robot|captcha|too many requests|temporarily blocked|forbidden",
    re.I,
)
_NOT_FOUND_TEXT = re.compile(
    r"profile not found|page not found|this page doesn.t exist|page doesn.t exist|"
    r"this profile (is not available|doesn.t exist)|profile (is )?unavailable",
    re.I,
)


# --------------------------------------------------------------------------- text helpers
def _norm(s: str | None) -> str:
    s = (s or "").lower().replace("&", " and ")
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9]+", " ", s)).strip()


def _company_core(s: str | None) -> str:
    toks = [t for t in _norm(s).split() if t not in _LEGAL_SUFFIXES]
    return " ".join(toks)


def _has_phrase(norm_text: str, phrase: str) -> bool:
    return bool(phrase) and f" {phrase} " in f" {norm_text} "


def _years(s: str | None) -> list[int]:
    return [int(y) for y in _YEAR_RE.findall(s or "")]


def _skill_in_text(skill: str, text: str) -> bool:
    skill = skill.strip()
    if not skill:
        return False
    pat = r"(?<![A-Za-z0-9+#])" + re.escape(skill) + r"(?![A-Za-z0-9+#])"
    return re.search(pat, text, re.I) is not None


def _degree_in_text(qualification: str, norm_text: str) -> bool:
    phrase = _norm(qualification)
    if _has_phrase(norm_text, phrase):
        return True
    toks = [t for t in phrase.split() if len(t) >= 3 and t not in {"and", "the", "of", "in"}]
    if not toks:
        return False
    text_toks = norm_text.split()
    return all(any(tt.startswith(t) for tt in text_toks) for t in toks)


def _lines(text: str) -> list[str]:
    return [ln.strip() for ln in text.splitlines() if ln.strip()]


def _similar(a: str, b: str) -> bool:
    a, b = _norm(a), _norm(b)
    if not a or not b:
        return False
    return a == b or a in b or b in a or difflib.SequenceMatcher(None, a, b).ratio() >= 0.75


# --------------------------------------------------------------------------- extraction
class _LIPosition(BaseModel):
    title: str | None = None
    company: str | None = None
    start: str | None = None
    end: str | None = None


class _LIEducation(BaseModel):
    institution: str | None = None
    qualification: str | None = None
    graduation_year: int | None = None


class _LIFacts(BaseModel):
    name: str | None = None
    positions: list[_LIPosition] = Field(default_factory=list)
    skills: list[str] = Field(default_factory=list)
    education: list[_LIEducation] = Field(default_factory=list)


_LLM_SYSTEM = (
    "You extract facts from the text of a LinkedIn profile. Use ONLY what is literally "
    "present in the text. If something is not in the text, return null (or an empty list). "
    "Never infer, guess or copy values from anywhere else. Return the person's name, every "
    "position (title, company, start, end as written), skills, and education entries "
    "(institution, qualification, graduation_year = the end year as an integer)."
)


def _llm_facts(llm, text: str) -> _LIFacts:
    facts = llm.complete_json(_LLM_SYSTEM, "LinkedIn profile text:\n" + text[:_MAX_LLM_CHARS], _LIFacts)
    nt = _norm(text)
    # Drop anything the model returned that does not literally occur in the text.
    def present(v: str | None) -> bool:
        return bool(v) and _has_phrase(nt, _norm(v))

    facts.name = facts.name if present(facts.name) else None
    kept: list[_LIPosition] = []
    for p in facts.positions:
        if not present(p.company):
            continue
        if not present(p.title):
            p.title = None
        kept.append(p)
    facts.positions = kept
    facts.skills = [s for s in facts.skills if _skill_in_text(s, text)]
    edu: list[_LIEducation] = []
    for e in facts.education:
        if not present(e.institution):
            continue
        if not present(e.qualification):
            e.qualification = None
        if e.graduation_year is not None and str(e.graduation_year) not in text:
            e.graduation_year = None
        edu.append(e)
    facts.education = edu
    return facts


def _deterministic_facts(profile: CandidateProfile, text: str) -> tuple[dict, list[dict], list[dict]]:
    """Look up CV values in the text. Returns (name_info, positions, education)."""
    lines = _lines(text)
    nlines = [_norm(ln) for ln in lines]
    name_found = None
    if profile.name:
        toks = [t for t in _norm(profile.name).split() if len(t) > 1]
        nt = _norm(text).split()
        if toks and all(t in nt for t in toks):
            name_found = profile.name

    positions: list[dict] = []
    for exp in profile.experience:
        core = _company_core(exp.company)
        if not core:
            continue
        occ = [i for i, nl in enumerate(nlines) if _has_phrase(nl, core)]
        if not occ:
            continue
        title_n = _norm(exp.title)
        # Prefer the mention whose surrounding lines contain the CV title and a year.
        def _score(i: int) -> int:
            w = nlines[max(0, i - 2): i + 4]
            has_title = bool(title_n) and any(_has_phrase(x, title_n) for x in w)
            has_year = bool(_years(" ".join(lines[max(0, i - 2): i + 4])))
            return 2 * has_title + has_year

        chosen = max(occ, key=lambda i: (_score(i), -i))
        lo, hi = max(0, chosen - 2), chosen + 4
        window = lines[lo:hi]
        wtext = " ".join(window)
        title = None
        if title_n and (any(_has_phrase(x, title_n) for x in nlines[lo:hi]) or _has_phrase(_norm(text), title_n)):
            title = exp.title
        positions.append(
            {
                "company": exp.company,
                "title": title,
                "years": sorted(set(_years(wtext))),
                "present": bool(re.search(r"\b(present|current)\b", wtext, re.I)),
                "nearby": window,
            }
        )

    education: list[dict] = []
    for edu in profile.education:
        core = _company_core(edu.institution)
        if not core:
            continue
        occ = [i for i, nl in enumerate(nlines) if _has_phrase(nl, core)]
        if not occ:
            continue
        i = occ[0]
        ys = _years(" ".join(lines[i: i + 3]))
        education.append(
            {
                "institution": edu.institution,
                "qualification": edu.qualification,
                "graduation_year": max(ys) if ys else None,
            }
        )
    return {"name": name_found}, positions, education


def _positions_from_llm(facts: _LIFacts) -> list[dict]:
    out = []
    for p in facts.positions:
        ys = set(_years(p.start)) | set(_years(p.end))
        out.append(
            {
                "company": p.company,
                "title": p.title,
                "years": sorted(ys),
                "present": bool(re.search(r"\b(present|current)\b", p.end or "", re.I)),
                "nearby": [],
            }
        )
    return out


# --------------------------------------------------------------------------- comparison
def compare_linkedin_text(
    profile: CandidateProfile,
    text: str,
    *,
    source: Source,
    llm=None,
    url: str | None = None,
) -> LinkedInResult:
    """Compare LinkedIn text (browser / pasted / PDF export) with the CV."""
    text = text or ""
    if len(text.strip()) < 20:
        reason = "no profile text to compare"
        summary = f"LinkedIn check failed: {reason}" + (f" — {url}" if url else "")
        return LinkedInResult(
            url=url, status=CheckStatus.COULD_NOT_VERIFY, failure_reason=reason, extracted=None,
            source=source,
            checks=[LinkCheck(kind="linkedin", url=url, status=CheckStatus.COULD_NOT_VERIFY,
                              summary=summary, evidence={"source": source}, error=reason)],
        )

    nt = _norm(text)
    mismatches: list[str] = []
    missing: list[str] = []
    method = "deterministic"
    li_name: str | None = None
    llm_error: str | None = None

    name_info, positions, education = _deterministic_facts(profile, text)
    li_name = name_info["name"]
    name_mismatch_ok = False
    if llm is not None:
        try:
            facts = _llm_facts(llm, text)
            method = "llm"
            positions = _positions_from_llm(facts)
            education = [e.model_dump() for e in facts.education]
            li_name = facts.name
            name_mismatch_ok = True
        except Exception as exc:  # noqa: BLE001 - fall back to deterministic matching
            llm_error = f"{exc.__class__.__name__}: {exc}"[:300]
            logger.warning("LinkedIn LLM extraction failed, using deterministic matching: %s", llm_error)

    # Name
    if profile.name:
        if li_name is None:
            missing.append(f"Name: {profile.name}")
        elif name_mismatch_ok and not _name_matches(profile.name, li_name):
            mismatches.append(f"Name: CV says '{profile.name}', LinkedIn shows '{li_name}'")

    # Experience: companies, titles, dates
    for exp in profile.experience:
        core = _company_core(exp.company)
        if not core:
            # no company on the CV entry: only check the title is present somewhere
            if exp.title and not _has_phrase(nt, _norm(exp.title)):
                missing.append(f"Job title: {exp.title}")
            continue
        pos = next(
            (p for p in positions if p["company"] and (
                _company_core(p["company"]) == core
                or _has_phrase(_company_core(p["company"]), core)
                or _has_phrase(core, _company_core(p["company"])))),
            None,
        )
        if pos is None:
            missing.append(f"Company: {exp.company}")
            if exp.title and not _has_phrase(nt, _norm(exp.title)):
                missing.append(f"Job title: {exp.title}")
            continue
        if exp.title:
            if pos["title"] is not None:
                if not _similar(exp.title, pos["title"]):
                    mismatches.append(
                        f"Job title at {exp.company}: CV says '{exp.title}', LinkedIn shows '{pos['title']}'"
                    )
            elif pos["nearby"]:
                shown = " | ".join(pos["nearby"])[:200]
                mismatches.append(
                    f"Job title at {exp.company}: CV says '{exp.title}' but it does not appear "
                    f"near that company on LinkedIn (text there: {shown})"
                )
            else:
                missing.append(f"Job title: {exp.title} (at {exp.company})")
        s_years, e_years = _years(exp.start), _years(exp.end)
        start_y = s_years[0] if s_years else None
        end_y = e_years[0] if e_years else None
        li_years = set(pos["years"])
        if li_years:
            bad = []
            if start_y and start_y not in li_years:
                bad.append("start")
            if end_y and not pos["present"] and end_y not in li_years:
                bad.append("end")
            if bad:
                cv_range = f"{start_y or '?'}–{end_y or 'present'}"
                mismatches.append(
                    f"Dates at {exp.company}: CV says {cv_range}, LinkedIn shows years "
                    + ", ".join(str(y) for y in sorted(li_years))
                )

    # Education: institution, degree, graduation year
    for edu in profile.education:
        label = edu.institution or edu.qualification or "education entry"
        li_edu = None
        if edu.institution:
            core = _company_core(edu.institution)
            li_edu = next(
                (e for e in education if e.get("institution") and (
                    _has_phrase(_company_core(e["institution"]), core)
                    or _has_phrase(core, _company_core(e["institution"])))),
                None,
            )
            if li_edu is None:
                missing.append(f"Education: {edu.institution}")
        if edu.qualification and not _degree_in_text(edu.qualification, nt):
            missing.append(f"Degree: {edu.qualification}")
        if li_edu is not None and edu.graduation_year and li_edu.get("graduation_year"):
            li_year = int(li_edu["graduation_year"])
            if li_year != int(edu.graduation_year):
                mismatches.append(
                    f"Graduation year ({label}): CV says {edu.graduation_year}, LinkedIn shows {li_year}"
                )

    # Skills
    found_skills = [s for s in profile.skills if _skill_in_text(s, text)]
    for s in profile.skills:
        if s.strip() and s not in found_skills:
            missing.append(f"Skill: {s}")

    extracted: dict[str, Any] = {
        "method": method,
        "name": li_name,
        "positions": [
            {"company": p["company"], "title": p["title"], "years": p["years"]} for p in positions
        ],
        "education": education,
        "skills": found_skills,
        "text_length": len(text),
    }
    status = CheckStatus.MISMATCH if mismatches else CheckStatus.VERIFIED
    where = {"browser": "LinkedIn page", "pasted_text": "pasted LinkedIn text", "pdf_export": "LinkedIn PDF export"}[source]
    summary = (
        f"Compared {where}{' ' + url if url else ''} with the CV: "
        f"{len(mismatches)} mismatch(es), {len(missing)} CV item(s) not found on LinkedIn."
    )
    evidence = {
        "source": source, "method": method, "text_length": len(text),
        "mismatches": mismatches, "missing_on_linkedin": missing,
    }
    if llm_error:
        evidence["llm_error"] = llm_error
    return LinkedInResult(
        url=url, status=status, failure_reason=None, extracted=extracted,
        mismatches=mismatches, missing_on_linkedin=missing, source=source,
        checks=[LinkCheck(kind="linkedin", url=url, status=status, summary=summary, evidence=evidence)],
    )


def _name_matches(cv_name: str, li_name: str) -> bool:
    a, b = set(_norm(cv_name).split()), set(_norm(li_name).split())
    if not a or not b:
        return True
    return a <= b or b <= a or difflib.SequenceMatcher(None, _norm(cv_name), _norm(li_name)).ratio() >= 0.8


def linkedin_pdf_to_text(data: bytes) -> str:
    """Extract text from a LinkedIn 'Save to PDF' export."""
    import pymupdf

    with pymupdf.open(stream=data, filetype="pdf") as doc:
        return "\n".join(page.get_text() for page in doc).strip()


# --------------------------------------------------------------------------- browser path
def _failure_reason(page: PageResult) -> str | None:
    if page.error_kind == "timeout":
        return "timed out"
    if page.error_kind == "unsafe":
        return f"URL refused as unsafe ({page.error})"
    if page.error_kind == "dns":
        return "page could not be reached (DNS lookup failed)"
    if page.error_kind is not None:
        return f"page could not be loaded ({page.error})"
    status = page.http_status
    if status in (999, 401, 403, 429):
        return "page blocked"
    if status in (404, 410):
        return "profile not found"
    if status is not None and status >= 400:
        return f"page returned HTTP {status}"
    path = (urlsplit(page.final_url or "").path or "").lower()
    if any(path.startswith(m) or m in path for m in _LOGIN_PATH_MARKERS):
        return "login wall"
    text = page.text or ""
    heads = {ln.strip().lower() for ln in text.splitlines()}
    has_profile = bool(heads & {"experience", "education", "about", "skills"})
    if _BLOCKED_TEXT.search(f"{page.title}\n{text[:600]}") and not has_profile:
        return "page blocked"
    if _NOT_FOUND_TEXT.search(f"{page.title}\n{text[:600]}") and not has_profile:
        return "profile not found"
    if not has_profile:
        if _LOGIN_TEXT.search(f"{page.title}\n{text}"):
            return "login wall"
        return "no profile content visible"
    return None


def check_linkedin(
    profile: CandidateProfile,
    settings: Settings,
    *,
    browser,
    llm=None,
    allow_hosts: Iterable[str] | None = None,
) -> LinkedInResult:
    url = (profile.links.linkedin or "").strip() or None
    if not url:
        return LinkedInResult(status=CheckStatus.NOT_PROVIDED)

    def failed(reason: str, evidence: dict[str, Any], shot: str | None = None) -> LinkedInResult:
        summary = f"LinkedIn check failed: {reason} — {url}"
        return LinkedInResult(
            url=url, status=CheckStatus.COULD_NOT_VERIFY, failure_reason=reason, extracted=None,
            source="browser",
            checks=[LinkCheck(kind="linkedin", url=url, status=CheckStatus.COULD_NOT_VERIFY,
                              summary=summary, evidence=evidence, screenshot_path=shot, error=reason)],
        )

    try:
        page = open_page(browser, url, settings, allow_hosts=allow_hosts)
        evidence: dict[str, Any] = {
            "opened_url": url, "final_url": page.final_url, "http_status": page.http_status,
            "title": page.title, "text_length": len(page.text), "error_kind": page.error_kind,
            "error": page.error, "blocked_requests": page.blocked_requests,
            "elapsed_s": page.elapsed_s,
        }
        reason = _failure_reason(page)
        if reason:
            return failed(reason, evidence, page.screenshot_path)
        result = compare_linkedin_text(profile, page.text, source="browser", llm=llm, url=url)
        for c in result.checks:
            c.evidence.update(evidence)
            c.screenshot_path = page.screenshot_path
            c.summary = (
                f"Opened LinkedIn {url} in headless browser (HTTP {page.http_status}, "
                f"{len(page.text)} characters of text). " + c.summary
            )
        return result
    except Exception as exc:  # noqa: BLE001
        logger.exception("LinkedIn check crashed for %s", url)
        return failed(f"unexpected error ({exc.__class__.__name__}: {exc})", {"opened_url": url})
