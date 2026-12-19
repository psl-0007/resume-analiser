"""Link verification: GitHub, live project URLs (headless browser) and LinkedIn.

Public API:
    verify_candidate, check_github, check_project_url, check_project_urls,
    check_linkedin, compare_linkedin_text, linkedin_pdf_to_text

Candidate URLs are untrusted: see agents/verifier_safety.py (SSRF guard) and
agents/verifier_browser.py (isolated contexts, no downloads, timeouts).
"""
from __future__ import annotations

import logging
import re
from typing import Iterable

import httpx
from pydantic import BaseModel

from agents.verifier_browser import PageResult, launch_browser, open_page
from agents.verifier_github import check_github, is_github_host
from agents.verifier_linkedin import (
    check_linkedin,
    compare_linkedin_text,
    linkedin_pdf_to_text,
)
from agents.verifier_safety import normalize_url
from utils.config import Settings
from utils.schemas import (
    CandidateProfile,
    CheckStatus,
    CVProject,
    GitHubResult,
    LinkCheck,
    LinkedInResult,
    VerificationReport,
)

logger = logging.getLogger(__name__)

__all__ = [
    "MAX_PROJECT_URLS",
    "check_github",
    "check_linkedin",
    "check_project_url",
    "check_project_urls",
    "compare_linkedin_text",
    "linkedin_pdf_to_text",
    "verify_candidate",
]

MAX_PROJECT_URLS = 10
MIN_VISIBLE_TEXT = 40  # fewer visible characters than this = blank page
_ERROR_PAGE_RE = re.compile(
    r"\b404\b|\b403\b|\b500\b|not found|page (does ?n.t|does not) exist|domain (name )?is for sale|"
    r"this domain (is|may be) for sale|buy this domain|domain (is )?parked|parked (free|domain)|"
    r"site can.t be reached|server error|service unavailable|"
    r"account (has been )?suspended|no such app",
    re.I,
)
_STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "your", "you", "are", "was", "has",
    "have", "into", "using", "used", "use", "built", "build", "based", "app", "application",
    "project", "web", "website", "site", "page", "tool", "system", "service", "simple",
    "new", "get", "can", "all", "our", "its", "any", "such", "also", "more", "very",
    "which", "their", "them", "than", "then", "when", "where", "while", "will", "who",
}
_GENERIC_NAME_TOKENS = {"app", "project", "web", "website", "site", "page", "tool", "demo", "my", "the", "api"}


# --------------------------------------------------------------------------- project match
class _PageMatch(BaseModel):
    matches: bool
    reason: str = ""


def _split_tokens(s: str) -> list[str]:
    s = re.sub(r"([a-z])([A-Z])", r"\1 \2", s or "")
    return re.findall(r"[a-z0-9]+", s.lower())


def _keywords(project: CVProject) -> tuple[list[str], list[str]]:
    name = [t for t in _split_tokens(project.name) if len(t) >= 3 and t not in _GENERIC_NAME_TOKENS]
    other: list[str] = []
    for t in _split_tokens(project.description or ""):
        if len(t) >= 4 and t not in _STOPWORDS and t not in name and t not in other:
            other.append(t)
    for tech in project.technologies:
        for t in _split_tokens(tech):
            if len(t) >= 2 and t not in _STOPWORDS and t not in name and t not in other:
                other.append(t)
    return name, other


def _heuristic_match(project: CVProject, page: PageResult) -> tuple[str, dict]:
    """Return (verdict, evidence); verdict in match | mismatch | unclear."""
    name_kw, other_kw = _keywords(project)
    keywords = name_kw + other_kw
    hay_text = f"{page.title}\n{page.text}\n{page.final_url or ''}".lower()
    hay_tokens = set(re.findall(r"[a-z0-9]+", hay_text))
    hay_joined = re.sub(r"[^a-z0-9]", "", hay_text)

    def present(tok: str) -> bool:
        return tok in hay_tokens or (len(tok) >= 5 and tok in hay_joined)

    found = [k for k in keywords if present(k)]
    name_found = [k for k in name_kw if present(k)]
    ev = {"keywords_checked": keywords, "keywords_found": found}
    if len(keywords) < 2:
        return "match", {**ev, "note": "too little project detail on the CV to compare"}
    if name_kw and len(name_found) / len(name_kw) >= 0.5:
        return "match", ev
    if len(found) / len(keywords) >= 0.25:
        return "match", ev
    if not found:
        return "mismatch", ev
    return "unclear", ev


def _llm_match(llm, project: CVProject, page: PageResult) -> _PageMatch:
    system = (
        "You decide whether a web page is plausibly the live deployment of a project a job "
        "candidate listed on their CV. Judge only from the page title and text provided. "
        "Answer matches=false only if the page is clearly about something unrelated."
    )
    user = (
        f"CV project name: {project.name}\nDescription: {project.description}\n"
        f"Technologies: {', '.join(project.technologies)}\n\n"
        f"Page title: {page.title}\nPage text (excerpt):\n{page.text[:3000]}"
    )
    return llm.complete_json(system, user, _PageMatch)


# --------------------------------------------------------------------------- project URL check
def _page_evidence(page: PageResult) -> dict:
    return {
        "opened_url": page.requested_url,
        "final_url": page.final_url,
        "redirected": bool(page.final_url and page.final_url.rstrip("/") != page.requested_url.rstrip("/")),
        "redirect_chain": page.redirect_chain,
        "http_status": page.http_status,
        "title": page.title,
        "visible_text_length": len(page.text.strip()),
        "page_errors": page.page_errors,
        "console_errors": page.console_errors,
        "blocked_requests": page.blocked_requests,
        "elapsed_s": page.elapsed_s,
    }


def _check_project_url(url, settings, *, browser, project, llm, allow_hosts) -> LinkCheck:
    if is_github_host(url):
        return LinkCheck(
            kind="project_url", url=url, status=CheckStatus.COULD_NOT_VERIFY,
            summary=f"{url} is a github.com URL; it is covered by the GitHub check, not opened here.",
            evidence={"skipped": "github.com URL"},
        )
    page = open_page(browser, url, settings, allow_hosts=allow_hosts)
    evidence = _page_evidence(page)
    secs = settings.page_timeout_ms / 1000

    def make(status: CheckStatus, summary: str, error: str | None = None) -> LinkCheck:
        return LinkCheck(
            kind="project_url", url=url, status=status, summary=summary, evidence=evidence,
            screenshot_path=page.screenshot_path, error=error,
        )

    if not page.opened:
        kind = page.error_kind
        if kind == "timeout":
            msg = f"Tried to open {url}: no response within {secs:g}s (timed out)."
        elif kind == "dns":
            msg = f"Tried to open {url}: the domain could not be resolved (dead link / DNS error)."
        elif kind == "unsafe":
            msg = f"Refused to open {url}: {page.error}."
        elif kind == "blocked":
            msg = (
                f"Tried to open {url}: redirected to a blocked internal address "
                f"({'; '.join(page.blocked_requests)[:200]})."
            )
        elif kind == "connection":
            msg = f"Tried to open {url}: could not connect ({page.error})."
        elif kind == "download":
            msg = f"Tried to open {url}: the URL triggers a file download, not a web page."
        else:
            msg = f"Tried to open {url}: failed to load ({page.error})."
        return make(CheckStatus.FAILED, msg, error=page.error)

    final = page.final_url or url
    opened = f"Opened {url} in a headless browser"
    if evidence["redirected"]:
        opened += f" (redirected to {final})"
    opened += (
        f": HTTP {page.http_status}, title '{page.title[:80]}', "
        f"{evidence['visible_text_length']} characters of visible text"
    )
    status = page.http_status or 0
    text = page.text.strip()
    if status >= 400:
        return make(
            CheckStatus.FAILED, f"{opened}. Error status {status}: dead link / error page.",
            error=f"HTTP {status}",
        )
    if len(text) < MIN_VISIBLE_TEXT:
        extra = f" JavaScript error: {page.page_errors[0][:120]}." if page.page_errors else ""
        return make(
            CheckStatus.FAILED, f"{opened}. The page is blank (almost no visible content).{extra}",
            error="blank page",
        )
    head = f"{page.title}\n{text[:400]}"
    if _ERROR_PAGE_RE.search(page.title) or (len(text) < 800 and _ERROR_PAGE_RE.search(head)):
        m = _ERROR_PAGE_RE.search(head)
        return make(
            CheckStatus.FAILED,
            f"{opened}. The page looks like an error or parked page (matched '{m.group(0) if m else '?'}').",
            error="error page",
        )

    notes = ""
    if page.page_errors:
        notes += f" {len(page.page_errors)} uncaught JavaScript error(s) (first: {page.page_errors[0][:120]})."
    elif page.console_errors:
        notes += f" {len(page.console_errors)} console error(s)."
    if page.blocked_requests:
        notes += f" {len(page.blocked_requests)} sub-request(s) to internal addresses were blocked."

    if project is not None:
        verdict, ev = _heuristic_match(project, page)
        evidence["project"] = {"name": project.name, **ev, "match_method": "keywords"}
        if verdict != "match" and llm is not None:
            try:
                ans = _llm_match(llm, project, page)
                verdict = "match" if ans.matches else "mismatch"
                evidence["project"]["match_method"] = "llm"
                evidence["project"]["llm_reason"] = ans.reason[:300]
            except Exception as exc:  # noqa: BLE001 - keep the keyword verdict
                evidence["project"]["llm_error"] = f"{exc.__class__.__name__}: {exc}"[:200]
        if verdict == "mismatch":
            kws = ", ".join(ev["keywords_checked"][:8])
            return make(
                CheckStatus.MISMATCH,
                f"{opened}. It renders, but does not look like the CV project '{project.name}'"
                f" (none of its keywords appear on the page: {kws}).{notes}",
            )
        if verdict == "unclear":
            notes += (
                f" Only weak overlap with the CV project '{project.name}' "
                f"({len(ev['keywords_found'])} of {len(ev['keywords_checked'])} keywords)."
            )
        else:
            notes += f" Content matches the CV project '{project.name}'."
    else:
        notes += " Not compared with a CV project description."
    return make(CheckStatus.VERIFIED, f"{opened}. Page renders real content.{notes}")


def check_project_url(
    url: str,
    settings: Settings,
    *,
    browser,
    project: CVProject | None = None,
    llm=None,
    allow_hosts: Iterable[str] | None = None,
) -> LinkCheck:
    """Open one project URL in headless Chromium and report what was found."""
    try:
        return _check_project_url(
            url, settings, browser=browser, project=project, llm=llm, allow_hosts=allow_hosts
        )
    except Exception as exc:  # noqa: BLE001
        logger.exception("project URL check crashed for %s", url)
        return LinkCheck(
            kind="project_url", url=url, status=CheckStatus.COULD_NOT_VERIFY,
            summary=f"Could not check {url}: unexpected error ({exc.__class__.__name__}: {exc})",
            error=f"{exc.__class__.__name__}: {exc}",
        )


def _url_key(u: str) -> str:
    return normalize_url(u).rstrip("/").lower()


def check_project_urls(
    urls: Iterable[str],
    settings: Settings,
    *,
    browser,
    projects: list[CVProject] | None = None,
    llm=None,
    allow_hosts: Iterable[str] | None = None,
    max_urls: int = MAX_PROJECT_URLS,
) -> list[LinkCheck]:
    """Check each (deduplicated, non-github.com) URL; at most `max_urls` are opened."""
    unique: list[str] = []
    seen: set[str] = set()
    for u in urls:
        u = (u or "").strip()
        if not u or is_github_host(u):
            continue
        if _url_key(u) not in seen:
            seen.add(_url_key(u))
            unique.append(u)

    by_url: dict[str, CVProject] = {}
    for p in projects or []:
        if p.url:
            by_url.setdefault(_url_key(p.url), p)

    checks: list[LinkCheck] = []
    for i, u in enumerate(unique):
        if i >= max_urls:
            checks.append(
                LinkCheck(
                    kind="project_url", url=u, status=CheckStatus.COULD_NOT_VERIFY,
                    summary=f"Not opened: only the first {max_urls} project URLs per candidate are checked.",
                    evidence={"skipped": "url cap", "max_urls": max_urls},
                )
            )
            continue
        checks.append(
            check_project_url(
                u, settings, browser=browser, project=by_url.get(_url_key(u)), llm=llm,
                allow_hosts=allow_hosts,
            )
        )
    return checks


# --------------------------------------------------------------------------- orchestration
def _collect_project_urls(profile: CandidateProfile) -> list[str]:
    urls = list(profile.links.project_urls) + [p.url for p in profile.projects if p.url]
    return [u for u in urls if u and u.strip() and not is_github_host(u)]


def verify_candidate(
    profile: CandidateProfile,
    settings: Settings,
    *,
    llm=None,
    http_client: httpx.Client | None = None,
    browser=None,
    allow_hosts: Iterable[str] | None = None,
) -> VerificationReport:
    """Run GitHub, project-URL and LinkedIn checks. Never raises for a failing check.

    Does not write to storage. If `browser` is None a headless Chromium is
    launched once for the whole candidate (only if there is something to open)
    and closed afterwards.
    """
    report = VerificationReport()

    try:
        report.github = check_github(profile, settings, http_client=http_client)
    except Exception as exc:  # noqa: BLE001
        logger.exception("GitHub check crashed")
        msg = f"GitHub check crashed: {exc.__class__.__name__}: {exc}"
        report.github = GitHubResult(
            profile_url=profile.links.github, status=CheckStatus.COULD_NOT_VERIFY,
            checks=[LinkCheck(kind="github_profile", url=profile.links.github,
                              status=CheckStatus.COULD_NOT_VERIFY, summary=msg, error=msg)],
        )

    urls = _collect_project_urls(profile)
    linkedin_url = (profile.links.linkedin or "").strip()
    if not urls and not linkedin_url:
        report.linkedin = LinkedInResult(status=CheckStatus.NOT_PROVIDED)
        return report

    pw = None
    own_browser = browser is None
    launch_error: Exception | None = None
    if own_browser:
        try:
            pw, browser = launch_browser(settings)
        except Exception as exc:  # noqa: BLE001
            logger.exception("could not launch browser")
            launch_error = exc
    try:
        if launch_error is not None:
            msg = f"browser could not be started: {launch_error.__class__.__name__}: {launch_error}"
            report.project_urls = [
                LinkCheck(kind="project_url", url=u, status=CheckStatus.COULD_NOT_VERIFY,
                          summary=f"Could not open {u}: {msg}", error=msg)
                for u in urls
            ]
            if linkedin_url:
                reason = "browser unavailable"
                report.linkedin = LinkedInResult(
                    url=linkedin_url, status=CheckStatus.COULD_NOT_VERIFY, failure_reason=reason,
                    source="browser",
                    checks=[LinkCheck(kind="linkedin", url=linkedin_url, status=CheckStatus.COULD_NOT_VERIFY,
                                      summary=f"LinkedIn check failed: {reason} — {linkedin_url}", error=msg)],
                )
            else:
                report.linkedin = LinkedInResult(status=CheckStatus.NOT_PROVIDED)
            return report

        report.project_urls = check_project_urls(
            urls, settings, browser=browser, projects=profile.projects, llm=llm, allow_hosts=allow_hosts
        )
        report.linkedin = check_linkedin(profile, settings, browser=browser, llm=llm, allow_hosts=allow_hosts)
    finally:
        if own_browser:
            try:
                if browser is not None:
                    browser.close()
            except Exception:  # noqa: BLE001
                pass
            if pw is not None:
                try:
                    pw.stop()
                except Exception:  # noqa: BLE001
                    pass
    return report
