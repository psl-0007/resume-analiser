"""Feature 2: turn a job description into a ready-to-publish posting and recommend a platform."""
from __future__ import annotations

import logging
import re
from typing import Callable

from utils.schemas import JobDescription, JobPosting, PlatformRecommendation

logger = logging.getLogger(__name__)

SearchFn = Callable[..., "list[dict]"]

APPLY_PLACEHOLDER = (
    "To apply, please send your resume/CV and a short note about your relevant experience via "
    "[RECRUITER: add the application link or email address and any deadline here before publishing]."
)

_NO_INFO = "NO_INFO"

# --------------------------------------------------------------------------- text helpers


def _ws(text: str) -> str:
    """Collapse all whitespace (including newlines) to single spaces."""
    return " ".join(str(text).split())


def _alnum(text: str) -> str:
    """Lowercase, punctuation-free, whitespace-normalised form used for containment checks."""
    return " ".join(re.sub(r"[^0-9a-z]+", " ", str(text).lower()).split())


def _contained(value: str, text: str) -> bool:
    """Case-insensitive, whitespace/punctuation-normalised whole-word containment."""
    needle = _alnum(value)
    return bool(needle) and f" {needle} " in f" {_alnum(text)} "


_PLACEHOLDER_RE = re.compile(
    r"^(?:n/?a|na|none|null|nil|unknown|tbd|tba|unspecified|-+|[–—]+|"
    r"not\s+(?:specified|mentioned|disclosed|provided|applicable|stated|available|given|listed)"
    r"(?:\s+(?:in|on)\s+(?:the\s+)?(?:jd|job\s+description|posting|description))?)$",
    re.IGNORECASE,
)


def _is_placeholder(value: str) -> bool:
    v = _ws(value).strip(" \t.,;:!?\"'`()[]{}*_")
    return not v or bool(_PLACEHOLDER_RE.match(v)) or bool(_PLACEHOLDER_RE.match(_ws(value)))


def _clean_str(value: str | None) -> str | None:
    if value is None:
        return None
    value = _ws(value)
    if _is_placeholder(value):
        return None
    return value


def _clean_list(items: list[str]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for item in items:
        item = _ws(item).lstrip("-*• ").strip()
        key = item.lower()
        if item and not _is_placeholder(item) and key not in seen:
            seen.add(key)
            out.append(item)
    return out


# --------------------------------------------------------------------------- salary check

_MULTIPLIERS = {
    "k": 1e3,
    "m": 1e6,
    "mn": 1e6,
    "million": 1e6,
    "l": 1e5,
    "lpa": 1e5,
    "lac": 1e5,
    "lacs": 1e5,
    "lakh": 1e5,
    "lakhs": 1e5,
    "cr": 1e7,
    "crore": 1e7,
    "crores": 1e7,
}
_AMOUNT_RE = re.compile(
    r"(?<![\w,])(\d[\d,]*(?:\.\d+)?)"
    r"(?:\s*(lpa|lakhs|lakh|lacs|lac|crores|crore|cr|million|mn|k|m|l)\b)?"
    r"(?!\s*(?:%|months?\b|years?\b|yrs?\b|days?\b|weeks?\b|hours?\b|hrs?\b))",
    re.IGNORECASE,
)
_RANGE_SEP_RE = re.compile(
    r"^\s*(?:-|–|—|to)\s*(?:[₹$£€]|inr|rs\.?|usd|eur|gbp)?\s*$", re.IGNORECASE
)
_PAY_CTX_RE = re.compile(
    r"salary|salaries|\bpay\b|\bpaid\b|\bctc\b|compensation|remuneration|stipend|\bwages?\b|"
    r"\bannum\b|\bp\.?a\.?\b|\blpa\b|\blakhs?\b|\bcrores?\b|per\s+(?:month|year|annum|hour)|"
    r"/\s*(?:mo|month|yr|year|hr|hour)\b|monthly|annual(?:ly)?|[₹$£€]|\binr\b|\busd\b|\beur\b|"
    r"\bgbp\b|\brs\b|rupees?",
    re.IGNORECASE,
)


def _amounts(text: str) -> list[tuple[float, int, int]]:
    """Whole numeric values (k / lakh / LPA / crore / million applied) with their positions."""
    found: list[tuple[str, str | None, int, int]] = []
    for m in _AMOUNT_RE.finditer(text):
        found.append((m.group(1).rstrip(","), m.group(2), m.start(), m.end()))
    out: list[tuple[float, int, int]] = []
    for i, (num, unit, start, end) in enumerate(found):
        if unit is None and i + 1 < len(found):
            # "25-35 LPA": the unit of the upper bound applies to the lower bound
            nxt = found[i + 1]
            if nxt[1] and _RANGE_SEP_RE.match(text[end : nxt[2]]):
                unit = nxt[1]
        mult = _MULTIPLIERS.get(unit.lower(), 1.0) if unit else 1.0
        try:
            out.append((round(float(num.replace(",", "")) * mult, 2), start, end))
        except ValueError:
            continue
    return out


def _salary_supported(salary: str, text: str) -> bool:
    """A salary must be backed by the JD: same whole amounts, appearing in a pay context."""
    wanted = {v for v, _, _ in _amounts(salary)}
    if not wanted:  # e.g. "Competitive": only if that wording is in the JD
        return _contained(salary, text)
    available = {
        v
        for v, s, e in _amounts(text)
        if _PAY_CTX_RE.search(text[max(0, s - 40) : e + 40])
    }
    return wanted <= available


# --------------------------------------------------------------------------- extraction

_EXTRACT_SYSTEM = (
    "You extract structured fields from a job description (JD) for a recruiter. "
    "Fill: title (job title), company (company name), employment_type (e.g. Full-time, Part-time, "
    "Contract, Internship), experience_required, salary_range, location, required_skills, "
    "nice_to_have_skills, qualifications (education/certifications), responsibilities, and "
    "other_details (benefits, perks, work mode, notice period, how to apply, and any other relevant "
    "facts). Use ONLY information that is explicitly present in the JD, copying wording as written. "
    "If a field is not stated, use null (or an empty list). NEVER invent or guess a salary, company "
    "name, location, employment type, experience level or any other fact. Keep items short and copy "
    "numbers exactly as written. Do not put the same fact in several fields."
)


def extract_jd_fields(jd_text: str, llm) -> JobDescription:
    """Extract structured fields from a JD. Raises ValueError for an empty JD."""
    if not jd_text or not jd_text.strip():
        raise ValueError("Job description is empty.")
    jd = llm.complete_json(_EXTRACT_SYSTEM, f"JOB DESCRIPTION:\n{jd_text.strip()}", JobDescription)
    data = jd.model_dump()
    for key in ("title", "company", "employment_type", "experience_required", "salary_range", "location"):
        data[key] = _clean_str(data[key])
    for key in (
        "required_skills",
        "nice_to_have_skills",
        "qualifications",
        "responsibilities",
        "other_details",
    ):
        data[key] = _clean_list(data[key])
    # Guard against invented facts: these fields must be backed by the JD text itself.
    for key in ("company", "location", "employment_type"):
        if data[key] and not _contained(data[key], jd_text):
            logger.warning("Dropping %s %r: not found in the JD", key, data[key])
            data[key] = None
    if data["salary_range"] and not _salary_supported(data["salary_range"], jd_text):
        logger.warning("Dropping salary_range %r: not supported by the JD", data["salary_range"])
        data["salary_range"] = None
    data["raw_text"] = jd_text
    return JobDescription.model_validate(data)


# --------------------------------------------------------------------------- web research


def search_web(query: str, max_results: int = 5) -> list[dict]:
    """Web search via ddgs. Returns [{title, url, snippet}]; [] (and a warning) on any error."""
    try:
        from ddgs import DDGS

        raw = DDGS().text(query, max_results=max_results) or []
    except Exception as exc:  # network, rate limit, missing package ...
        logger.warning("Web search failed for %r: %s", query, exc)
        return []
    results: list[dict] = []
    for item in raw:
        url = (item.get("href") or item.get("url") or "").strip()
        if not url:
            continue
        results.append(
            {
                "title": (item.get("title") or "").strip(),
                "url": url,
                "snippet": (item.get("body") or item.get("snippet") or "").strip(),
            }
        )
    return results


_ABOUT_SYSTEM = (
    "You write the 'About the Company' section of a job posting. You are given a company name and "
    "web search results (title, URL, snippet). Write one short paragraph (2-4 sentences, max about "
    "80 words) in a neutral, professional tone, using ONLY facts stated in the snippets and only "
    "if they clearly refer to this company. Do not add anything from your own knowledge, do not "
    "guess, do not mention URLs or the search. If the snippets do not support any statement about "
    f"this company, reply with exactly {_NO_INFO} and nothing else. Output only the paragraph "
    "(no heading, no apology, no commentary)."
)

_COMPANY_SUFFIXES = {"pvt", "ltd", "inc", "llc", "limited", "corp", "corporation", "co", "private", "plc", "gmbh"}

_REFUSAL_RE = re.compile(
    r"i['’]?m sorry|i am sorry|\bsorry\b|apolog|\bunable to\b|"
    r"\bi (?:could ?n[o’']t|could not|cannot|can['’]?t|did not|didn['’]?t|do not|don['’]?t|was unable)\b|"
    r"\bno (?:relevant |specific |useful )?(?:information|info|details|data)\b|"
    r"\bnot (?:enough|sufficient) (?:information|info|details)\b|"
    r"\b(?:snippets?|search results?|results?|sources?)\b[^.]{0,40}\b(?:do(?:es)? not|don['’]?t|did not|doesn['’]?t|not)\b"
    r"[^.]{0,20}\b(?:mention|contain|provide|include|say|state|support|cover)|"
    r"\bguess|\bspeculat|\bpresumably\b|\bprobably\b|\bas an ai\b|\bhere is a\b|\bhere['’]s a\b",
    re.IGNORECASE,
)


def _core_name(company: str) -> str:
    words = _alnum(re.sub(r"\(.*?\)", " ", company)).split()
    while len(words) > 1 and words[-1] in _COMPANY_SUFFIXES:
        words.pop()
    return " ".join(words) or _alnum(company)


def _strip_urls(text: str) -> str:
    text = re.sub(r"\[([^\]]*)\]\((?:https?://|www\.)[^)]*\)", r"\1", text)
    text = re.sub(r"\(\s*(?:see|via|source:?|from|at)?\s*(?:https?://|www\.)[^)\s]*\s*\)", "", text, flags=re.I)
    text = re.sub(r"(?:https?://|www\.)[^\s)\]]+", "", text)
    text = re.sub(r"\s*\[\d+\]", "", text)
    text = re.sub(r"\(\s*\)", "", text)
    text = _ws(text)
    return re.sub(r"\s+([,.;:!?])", r"\1", text)


def research_company(
    company: str | None, llm, *, search_fn: SearchFn = search_web
) -> tuple[str | None, list[str]]:
    """Return (about_text, source_urls). (None, []) when nothing could be found."""
    company = _clean_str(company)
    if not company:
        return None, []
    try:
        results = search_fn(f"{company} company about") or []
    except Exception as exc:
        logger.warning("Company search failed for %r: %s", company, exc)
        return None, []
    core = _core_name(company)
    results = [
        r
        for r in results
        if r.get("url")
        and f" {core} " in f" {_alnum((r.get('title') or '') + ' ' + (r.get('snippet') or ''))} "
    ]
    if not results:
        return None, []
    sources: list[str] = []
    for r in results:
        if r["url"] not in sources:
            sources.append(r["url"])
    evidence = "\n\n".join(
        f"[{i}] {r.get('title', '')}\nURL: {r['url']}\nSnippet: {(r.get('snippet') or '')[:600]}"
        for i, r in enumerate(results, 1)
    )
    try:
        text = llm.complete_text(_ABOUT_SYSTEM, f"Company: {company}\n\nSearch results:\n{evidence}")
    except Exception as exc:
        logger.warning("Company summary failed for %r: %s", company, exc)
        return None, sources
    text = (text or "").strip()
    if not text:
        return None, sources
    if _NO_INFO.lower() in text.lower() or _REFUSAL_RE.search(text):
        return None, []
    text = _strip_urls(text)
    if not text:
        return None, []
    return text, sources


# --------------------------------------------------------------------------- application process

_HEADING_RE = re.compile(
    r"^(?:how to apply(?: for (?:this|the) (?:job|role|position|opportunity|vacancy))?|"
    r"application (?:process|procedure|instructions|details)|to apply|apply now|apply here|apply)$",
    re.IGNORECASE,
)
_HEADING_INLINE_RE = re.compile(r"^(.{3,50}?)\s*[:\-–—]\s*(\S.*)$")
_EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
_URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_APPLY_VERB_RES = [
    re.compile(
        r"\b(?:send|forward|submit|share|e-?mail|mail)\b[^.!?\n]{0,60}"
        r"\b(?:cv|resume|résumé|applications?|profile|portfolio|details)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bapply\b[^.!?\n]{0,40}\b(?:at|via|through|on|here|using|online|by|to|with)\b", re.IGNORECASE
    ),
    re.compile(
        r"\b(?:e-?mail|write to|contact|reach out to)\b[^.!?\n]{0,60}\b(?:at|to|on)\b", re.IGNORECASE
    ),
]
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z\"“(])")


def _strip_marks(line: str) -> str:
    return _ws(line).lstrip("#").strip().strip("*_").strip()


def _looks_like_heading(raw: str, prev_blank: bool) -> bool:
    s = raw.strip()
    if s.startswith("#"):
        return True
    clean = _strip_marks(s)
    if not clean or re.match(r"[-•*]\s|\d+[.)]\s", clean) or "@" in clean or "://" in clean:
        return False
    if len(clean) > 50 or len(clean.split()) > 6 or clean[-1] in ".!?,;":
        return False
    return clean.endswith(":") or prev_blank


def _section_application(lines: list[str]) -> str | None:
    """Content under a 'How to apply' / 'Application process' / 'To apply' heading."""
    for i, raw in enumerate(lines):
        clean = _strip_marks(raw)
        inline = ""
        heading = clean.rstrip(":").strip()
        if not _HEADING_RE.match(heading):
            m = _HEADING_INLINE_RE.match(clean)
            if not (m and _HEADING_RE.match(m.group(1).strip())):
                continue
            inline = _ws(m.group(2))
        out = [inline] if inline else []
        prev_blank = False
        for nxt in lines[i + 1 :]:
            if not nxt.strip():
                prev_blank = True
                continue
            if out and _looks_like_heading(nxt, prev_blank):
                break
            out.append(_ws(nxt))
            prev_blank = False
        if out:
            return "\n".join(out)
    return None


def _contact_sentences(lines: list[str]) -> str | None:
    """Sentences giving a real contact (email/URL) with an apply/send/submit verb for candidates."""
    picked: list[str] = []
    for raw in lines:
        for sent in _SENTENCE_SPLIT_RE.split(_ws(raw)):
            sent = sent.strip()
            if not (_EMAIL_RE.search(sent) or _URL_RE.search(sent)):
                continue
            if any(p.search(sent) for p in _APPLY_VERB_RES) and sent not in picked:
                picked.append(sent)
    return "\n".join(picked[:3]) if picked else None


def _application_from_text(text: str) -> str | None:
    """Application instructions taken verbatim (whitespace-normalised) from the JD, or None."""
    lines = text.splitlines()
    return _section_application(lines) or _contact_sentences(lines)


# --------------------------------------------------------------------------- posting


def _bullets(items: list[str]) -> str:
    return "\n".join(f"- {_ws(i)}" for i in items if _ws(i))


def _render_block(text: str) -> str:
    """Render multi-line text as markdown paragraphs without letting lines become headings."""
    out = ""
    for line in (_ws(l) for l in text.splitlines()):
        if not line:
            continue
        if line.startswith("#"):
            line = "\\" + line
        if not out:
            out = line
        else:
            out += ("\n" if re.match(r"(?:[-*•]|\d+[.)])\s", line) else "\n\n") + line
    return out


def render_markdown(posting: JobPosting) -> str:
    """Deterministic markdown template over the structured posting fields."""
    title = _ws(posting.title or "")
    company = _ws(posting.company or "")
    parts: list[str] = []
    if title and company:
        header = f"{title} - {company}"
    else:
        header = title or company or "Job Opening"
    parts.append(f"# {header}")

    details = [
        ("Employment Type", posting.employment_type),
        ("Experience", posting.experience_required),
        ("Salary", posting.salary_range),
        ("Location", posting.location),
    ]
    detail_lines = [f"- **{label}:** {_ws(value)}" for label, value in details if value and _ws(value)]
    if detail_lines:
        parts.append("## Key Details\n" + "\n".join(detail_lines))
    if posting.about_company and _ws(posting.about_company):
        parts.append(f"## About the Company\n{_ws(posting.about_company)}")
    for heading, items in (
        ("Responsibilities", posting.responsibilities),
        ("Required Skills", posting.required_skills),
        ("Qualification", posting.qualification),
        ("Additional Details", posting.other_details),
    ):
        body = _bullets(items)
        if body:
            parts.append(f"## {heading}\n{body}")
    parts.append("## How to Apply\n" + _render_block(posting.application_process or APPLY_PLACEHOLDER))
    return "\n\n".join(parts) + "\n"


def generate_posting(jd_text: str, llm, *, search_fn: SearchFn = search_web) -> JobPosting:
    """JD text -> ready-to-publish JobPosting (structured fields + markdown)."""
    jd = extract_jd_fields(jd_text, llm)
    about, sources = research_company(jd.company, llm, search_fn=search_fn)

    application = _application_from_text(jd_text)
    other = list(jd.other_details)
    if application:
        # Shown under "How to Apply"; don't repeat it under additional details.
        shown = _alnum(application)
        other = [d for d in other if _alnum(d) not in shown]
    if jd.nice_to_have_skills:
        other.append("Nice to have: " + ", ".join(jd.nice_to_have_skills))

    posting = JobPosting(
        title=jd.title,
        company=jd.company,
        employment_type=jd.employment_type,
        experience_required=jd.experience_required,
        salary_range=jd.salary_range,
        location=jd.location,
        about_company=about,
        about_company_sources=sources,
        responsibilities=jd.responsibilities,
        required_skills=jd.required_skills,
        qualification=jd.qualifications,
        application_process=application or APPLY_PLACEHOLDER,
        other_details=other,
    )
    posting.markdown = render_markdown(posting)
    return posting


# --------------------------------------------------------------------------- platform

_INDIA_COUNTRY_RE = re.compile(r"\b(india|lpa|inr|lakhs?)\b|₹", re.IGNORECASE)
_INDIA_CITY_RE = re.compile(
    r"\b(bengaluru|bangalore|mumbai|new delhi|delhi|ncr|gurgaon|gurugram|noida|hyderabad|chennai|"
    r"pune|kolkata|ahmedabad|jaipur|kochi|coimbatore|chandigarh|indore)\b",
    re.IGNORECASE,
)
_FOREIGN_RE = re.compile(
    r"\b(usa|u\.s\.a?\.?|united states|uk|united kingdom|canada|pakistan|new york|ontario|texas|"
    r"california|australia|germany|singapore|uae|dubai)\b",
    re.IGNORECASE,
)
_STATE_CODE_AFTER_RE = re.compile(r"^\s*,\s*[A-Z]{2}\b")
_INTERN_RE = re.compile(r"\b(interns?|internship)\b", re.IGNORECASE)
_TRAINEE_RE = re.compile(r"\b(trainee|apprentice(?:ship)?)\b", re.IGNORECASE)
_FRESHER_RE = re.compile(
    r"\b(freshers?|fresh graduates?|entry[- ]level)\b|\b0\s*(?:-|to|–)\s*1\s*years?\b", re.IGNORECASE
)
_DESIGN_RE = re.compile(
    r"\b(designer|illustrator|art director|animator|creative director)\b", re.IGNORECASE
)
_UIUX_RE = re.compile(r"\b(ui/ux|ux/ui)\b", re.IGNORECASE)
_NOT_DESIGN_RE = re.compile(r"\b(research(?:er)?|engineer|developer)\b", re.IGNORECASE)
_EXEC_RE = re.compile(
    r"\b(chief|ceo|cto|cfo|coo|cmo|cio|vp|vice president|director|head of|president|general manager)\b",
    re.IGNORECASE,
)
_SENIOR_RE = re.compile(r"\b(senior|sr\.?|lead|principal|staff|manager)\b", re.IGNORECASE)
_REMOTE_RE = re.compile(r"\b(remote|work from home|wfh|work from anywhere|telecommut\w+)\b", re.IGNORECASE)
_ONSITE_RE = re.compile(r"\b(hybrid|on-?site|in[- ]office)\b", re.IGNORECASE)
_STARTUP_RES = [
    re.compile(r"\b(?:we are|we['’]re|is|are)\s+(?:an?\s+)?(?:[\w-]+\s+){0,3}start-?up\b", re.IGNORECASE),
    re.compile(r"\bearly[- ]stage\s+(?:start-?up|company)\b", re.IGNORECASE),
    re.compile(r"\b(?:seed|series\s+[a-d])[- ]funded\b", re.IGNORECASE),
]
_TECH_RE = re.compile(
    r"\b(engineer|developer|programmer|software|devops|sre|data (?:scientist|engineer|analyst)|"
    r"machine learning|ml|ai|backend|frontend|full[- ]?stack|qa|sde)\b",
    re.IGNORECASE,
)
_NEG_BEFORE_RE = re.compile(
    r"(?:\b(?:not|no|non|never|without|neither|nor|cannot)\b[\s-]*(?:[\w'’/-]+\s+){0,2}|"
    r"n[’']t\s+(?:[\w'’/-]+\s+){0,2})$",
    re.IGNORECASE,
)
_NEG_AFTER_RE = re.compile(
    r"^\s*(?:(?:is|are|was|were|be|need|needs|should|shall|will|can|could|do|does|may|might|would)\s+)*"
    r"(?:not|never|n[’']t)\b",
    re.IGNORECASE,
)
_NEG_INSIDE_RE = re.compile(r"\b(?:not|no|non|never)\b", re.IGNORECASE)


def _has(pattern: re.Pattern[str], text: str) -> bool:
    """True if `pattern` matches somewhere in `text` and that match is not negated."""
    for m in pattern.finditer(text or ""):
        if _NEG_INSIDE_RE.search(m.group(0)):
            continue
        if _NEG_BEFORE_RE.search(text[: m.start()]) or _NEG_AFTER_RE.match(text[m.end() :]):
            continue
        return True
    return False


def _is_india(location: str, salary: str) -> bool:
    if _INDIA_COUNTRY_RE.search(f"{location} {salary}"):
        return True
    if _FOREIGN_RE.search(location):
        return False
    for m in _INDIA_CITY_RE.finditer(location):
        if not _STATE_CODE_AFTER_RE.match(location[m.end() :]):
            return True
    return False


def _rec(platform: str, reason: str, alternatives: list[str]) -> PlatformRecommendation:
    return PlatformRecommendation(
        platform=platform, reason=reason, alternatives=[a for a in alternatives if a != platform][:3]
    )


def _rule_based_platform(jd: JobDescription) -> PlatformRecommendation:
    title = jd.title or ""
    location = jd.location or ""
    emp = jd.employment_type or ""
    exp = jd.experience_required or ""
    signals = [title, emp, exp]  # entry-level signals only from these, never arbitrary raw text
    india = _is_india(location, jd.salary_range or "")
    what = f"'{title}'" if title else "this role"
    where = f" in {location}" if location else ""

    kind = None
    if any(_has(_INTERN_RE, s) for s in signals):
        kind = "an internship"
    elif any(_has(_FRESHER_RE, s) for s in signals):
        kind = "an entry-level/fresher role"
    elif any(_has(_TRAINEE_RE, s) for s in signals):
        kind = "an entry-level/trainee role"
    if kind:
        if india:
            return _rec(
                "Internshala",
                f"{what}{where} is {kind} based in India; Internshala is where students and "
                "freshers there look for internships and first jobs.",
                ["LinkedIn", "Naukri"],
            )
        return _rec(
            "LinkedIn",
            f"{what}{where} is {kind}; LinkedIn reaches students and early-career candidates "
            "through campus and graduate job search.",
            ["Handshake", "Indeed"],
        )
    if _has(_DESIGN_RE, title) or (_has(_UIUX_RE, title) and not _NOT_DESIGN_RE.search(title)):
        return _rec(
            "Dribbble",
            f"{what} is a design role; Dribbble's job board reaches designers who share portfolios.",
            ["LinkedIn", "Naukri", "Behance"] if india else ["LinkedIn", "Behance"],
        )
    if _has(_EXEC_RE, title):
        return _rec(
            "LinkedIn",
            f"{what}{where} is an executive/leadership role; LinkedIn is the main place to reach "
            "senior professionals and passive candidates.",
            ["Naukri"] if india else ["Indeed"],
        )
    remote = any(_has(_REMOTE_RE, s) for s in (location, title, emp)) and not _has(_ONSITE_RE, location)
    if remote and india:
        return _rec(
            "Naukri",
            f"{what}{where} is a remote role based in India; Naukri has the largest pool of active "
            "job seekers there, and the role can also reach remote-first candidates.",
            ["We Work Remotely", "LinkedIn"],
        )
    if remote:
        return _rec(
            "We Work Remotely",
            f"{what} is remote ({location or 'remote-first'}); We Work Remotely targets "
            "candidates looking specifically for remote work.",
            ["LinkedIn", "Remote OK"],
        )
    if india:
        return _rec(
            "Naukri",
            f"{what}{where} is based in India; Naukri has the largest pool of active job seekers there.",
            ["LinkedIn", "Indeed"],
        )
    startup_text = " ".join(jd.other_details + [jd.raw_text[:3000]])
    if any(_has(p, startup_text) for p in _STARTUP_RES):
        return _rec(
            "Wellfound",
            f"The JD for {what} describes the company as a startup; Wellfound (formerly AngelList "
            "Talent) is focused on startup hiring.",
            ["LinkedIn"],
        )
    if _has(_SENIOR_RE, title):
        return _rec(
            "LinkedIn",
            f"{what}{where} is a senior role; LinkedIn is best for reaching experienced professionals.",
            ["Indeed"],
        )
    if _TECH_RE.search(title):
        return _rec(
            "LinkedIn",
            f"{what}{where} is a tech role; LinkedIn offers the widest reach among tech professionals.",
            ["Wellfound", "Indeed"],
        )
    return _rec(
        "LinkedIn",
        f"No stronger signal in the JD for {what}{where}; LinkedIn has the broadest reach across "
        "industries and experience levels.",
        ["Indeed"],
    )


_PLATFORM_SYSTEM = (
    "You advise a recruiter where to post a job. Given structured job details and a baseline "
    "recommendation, return the best single platform (e.g. LinkedIn, Naukri, Internshala, "
    "Wellfound, We Work Remotely, Dribbble, Indeed), a one or two sentence reason that refers to "
    "concrete attributes of the job (role, level, location, work mode), and 1-3 alternatives. "
    "Keep the baseline unless you have a clear reason to change it."
)


def recommend_platform(jd: JobDescription, llm=None) -> PlatformRecommendation:
    """Rule-based platform recommendation; optionally refined by the LLM (falls back on error)."""
    baseline = _rule_based_platform(jd)
    if llm is None:
        return baseline
    prompt = (
        "Job details:\n"
        f"{jd.model_dump_json(exclude={'raw_text'}, indent=2)}\n\n"
        f"Baseline recommendation: {baseline.model_dump_json()}"
    )
    try:
        refined = llm.complete_json(_PLATFORM_SYSTEM, prompt, PlatformRecommendation)
    except Exception as exc:
        logger.warning("LLM platform refinement failed, using rules: %s", exc)
        return baseline
    platform = (refined.platform or "").strip()
    reason = (refined.reason or "").strip()
    if not platform or not reason:
        return baseline
    alternatives = [a.strip() for a in refined.alternatives if a and a.strip() and a.strip() != platform]
    return PlatformRecommendation(
        platform=platform, reason=reason, alternatives=alternatives[:3] or baseline.alternatives
    )
