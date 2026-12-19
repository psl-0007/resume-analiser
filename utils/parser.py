"""CV file parsing: text + hyperlink extraction (PDF / DOCX) and URL/email helpers."""
from __future__ import annotations

import io
import re
from urllib.parse import urlsplit

from utils.schemas import CandidateLinks


class ParseError(Exception):
    """Raised when a CV file cannot be read."""


class UnsupportedFileError(ParseError):
    """Raised for file types other than .pdf / .docx."""


# --------------------------------------------------------------------------
# URL detection
# --------------------------------------------------------------------------

# Characters that end a URL: whitespace, quotes, angle brackets and the separators CVs use
# between links ("•", "|", "·", ",", ";", CJK full stop / comma).
_STOP = "\\s<>\"\u201c\u201d\u2022|\u00b7,;\u3002\uff0c\uff1b"
_BODY = f"[^{_STOP}]"
_TLDS = (
    "com", "io", "app", "dev", "net", "org", "co", "ai", "me", "in", "tech", "xyz",
    "info", "site", "online", "cloud", "edu", "uk", "us",
)
# A schemeless host WITHOUT a path ("myapp.vercel.app") is only trusted as a subdomain of a
# well-known hosting suffix, or with a "www." prefix. Bare second-level names such as
# "Socket.io", "Spring.io", "Hire.me" or "Kotlin.dev" are tech/product names and need a path
# ("johnsmith.io/projects") to count as a URL.
_PATHLESS_OK_SUFFIXES = (
    ".vercel.app", ".netlify.app", ".github.io", ".gitlab.io", ".pages.dev", ".web.app",
    ".firebaseapp.com", ".herokuapp.com", ".onrender.com", ".azurewebsites.net", ".netlify.com",
    ".streamlit.app", ".fly.dev", ".railway.app", ".glitch.me", ".repl.co", ".replit.app",
    ".surge.sh", ".cloudfront.net", ".amplifyapp.com", ".workers.dev",
)
_HOST_PAT = (
    r"(?:[a-z0-9](?:[a-z0-9\-]*[a-z0-9])?\.)+(?:" + "|".join(_TLDS) + r")(?![\w@\-])"
)
_BARE_PAT = rf"{_HOST_PAT}(?::\d{{2,5}})?(?:/{_BODY}*)?"
_URL_PAT = rf"(?<![\w@.\-/])(?:https?://{_BODY}+|{_BARE_PAT})"
_URL_RE = re.compile(_URL_PAT, re.IGNORECASE)
# A URL token that ends a line with - _ / and continues on the next line (wrapped URL).
_WRAP_RE = re.compile(
    rf"(?P<url>{_URL_PAT})(?<=[-_/])\n(?=(?P<next>[A-Za-z0-9][^\s]*))", re.IGNORECASE
)
_HAS_SCHEME_RE = re.compile(r"^(?:[a-z][a-z0-9+.\-]*://|mailto:|tel:|sms:|javascript:)", re.IGNORECASE)
_BARE_START_RE = re.compile(rf"^{_HOST_PAT}", re.IGNORECASE)

_EMAIL_RE = re.compile(
    r"(?<![\w.+\-])[A-Za-z0-9._%+\-]+@[A-Za-z0-9\-]+(?:\.[A-Za-z0-9\-]+)*\.[A-Za-z]{2,}"
)
_REFERENCES_RE = re.compile(r"(?im)^\s*(?:references?|referees?)\b[^\n]{0,40}$")
_PHONE_RE = re.compile(r"(?<![\w])\+?\d[\d\s().\-]{7,}\d(?!\d)")
_TRAILING_PUNCT = ".,;:!?'\"\u2019\u201d>*\u3002"
_EMAIL_PROVIDER_HOSTS = {
    "gmail.com", "mail.google.com", "googlemail.com", "outlook.com", "outlook.live.com",
    "hotmail.com", "live.com", "yahoo.com", "mail.yahoo.com", "protonmail.com", "proton.me",
    "icloud.com",
}
# First path segments on github.com that are site pages, not user profiles.
_GITHUB_RESERVED = {
    "orgs", "organizations", "settings", "login", "logout", "join", "signup", "features",
    "sponsors", "topics", "marketplace", "about", "pricing", "explore", "notifications",
    "issues", "pulls", "search", "new", "codespaces", "collections", "trending", "enterprise",
    "security", "apps", "readme", "site", "contact", "customer-stories", "team", "solutions",
    "resources", "users", "account", "dashboard", "events", "stars", "watching", "sessions",
    "password_reset", "copilot", "premium-support", "education", "mobile", "git-guides",
    "github", "pages", "login.html",
}
# Reserved paths that are pure account plumbing: dropped, not even kept as project URLs.
_GITHUB_JUNK = {
    "settings", "login", "logout", "join", "signup", "notifications", "new", "sessions",
    "password_reset", "dashboard", "account",
}


def _clean_url(url: str) -> str:
    """Strip trailing punctuation, unbalanced closers and possessive 's from a raw match."""
    url = url.strip()
    while url:
        last = url[-1]
        if last in _TRAILING_PUNCT:
            url = url[:-1]
        elif url.lower().endswith(("'s", "\u2019s")):
            url = url[:-2]
        elif last == ")" and url.count("(") < url.count(")"):
            url = url[:-1]
        elif last == "]" and url.count("[") < url.count("]"):
            url = url[:-1]
        elif last == "}":
            url = url[:-1]
        else:
            break
    return url


def _normalise_url(url: str) -> str:
    """Add https:// to schemeless host URLs; leave schemes (http, mailto, ...) alone."""
    url = _clean_url(url)
    if url and not _HAS_SCHEME_RE.match(url) and _BARE_START_RE.match(url):
        return "https://" + url
    return url


def _url_key(url: str) -> str:
    """Comparison key: scheme, www., default port, trailing slash and '.git' ignored; lowercased."""
    key = re.sub(r"^https?://(www\.)?", "", url.strip().lower())
    key = re.sub(r"^([^/?#:]+):(?:80|443)(?=[/?#]|$)", r"\1", key)
    key = key.rstrip("/")
    if key.endswith(".git"):
        key = key[:-4].rstrip("/")
    return key


def _dedupe(urls: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for u in urls:
        key = _url_key(u)
        if key and key not in seen:
            seen.add(key)
            out.append(u)
    return out


_HOST_LABEL_RE = re.compile(r"^[a-z0-9](?:[a-z0-9\-]*[a-z0-9])?$", re.IGNORECASE)


def is_valid_http_url(url: str) -> bool:
    """True for an http(s) URL with a dotted, well-formed host (no bare words like 'Python')."""
    if not url or re.search(r"\s", url):
        return False
    try:
        parts = urlsplit(url)
        host = parts.hostname
        parts.port  # noqa: B018 - validates the port
    except ValueError:
        return False
    if parts.scheme.lower() not in ("http", "https") or not host or "." not in host:
        return False
    return all(_HOST_LABEL_RE.match(label) for label in host.split("."))


def url_key(url: str) -> str:
    """Normalised comparison key (scheme, www. and trailing slash ignored, lowercased)."""
    return _url_key(_normalise_url(url))


def _unwrap_urls(text: str) -> str:
    """Re-join URLs a PDF/text layout wrapped across lines after a '-', '_' or '/'."""

    def join(m: re.Match) -> str:
        url, nxt = m.group("url"), m.group("next")
        # The next line is itself a URL / domain (stacked links): never glue them together.
        if re.match(r"(?:https?://|www\.)", nxt, re.IGNORECASE) or _BARE_START_RE.match(nxt):
            return m.group(0)
        # A trailing '/' followed by a capitalised word is far more likely prose than a path.
        if url.endswith("/") and not re.match(r"[a-z0-9]", nxt):
            return m.group(0)
        if re.search(r"[:]$", nxt):
            return m.group(0)
        return url

    for _ in range(6):  # a URL can wrap more than once
        new = _WRAP_RE.sub(join, text)
        if new == text:
            break
        text = new
    return text


def _accept_bare(raw: str) -> bool:
    """Filter schemeless host matches that are probably not URLs (".NET", "Amazon.com")."""
    if "/" in raw:
        return True
    host = raw.split(":")[0]
    lower = host.lower()
    tld = host.rsplit(".", 1)[-1]
    if tld != tld.lower():  # "ASP.NET", "Work.In"
        return False
    return lower.startswith("www.") or lower.endswith(_PATHLESS_OK_SUFFIXES)


def _find_urls(text: str) -> list[tuple[str, bool]]:
    """(normalised URL, ended-at-a-line-break) for every URL in `text`, in order."""
    text = _unwrap_urls((text or "").replace("\r\n", "\n").replace("\r", "\n"))
    found: list[tuple[str, bool]] = []
    for m in _URL_RE.finditer(text):
        raw = m.group(0)
        if not re.match(r"https?://", raw, re.IGNORECASE) and not _accept_bare(raw):
            continue
        url = _normalise_url(raw)
        if not is_valid_http_url(url):
            continue
        at_break = text[m.end() : m.end() + 1] == "\n" and url == raw.rstrip()
        found.append((url, at_break))
    return found


def extract_urls(text: str, extra: list[str] | None = None) -> list[str]:
    """Find URLs in free text (incl. bare github.com/x, linkedin.com/in/x, myapp.vercel.app),
    normalised to https://, deduped in order.

    `extra` are URLs from another source (e.g. PDF link annotations); they are appended after
    the text URLs and used to discard truncated copies of line-wrapped URLs.
    """
    found = _find_urls(text)
    extra_urls = [_normalise_url(u) for u in (extra or []) if u and u.strip()]
    all_keys = [_url_key(u) for u, _ in found] + [_url_key(u) for u in extra_urls]
    kept: list[str] = []
    for url, at_break in found:
        key = _url_key(url)
        if at_break and any(k != key and k.startswith(key) for k in all_keys):
            continue  # truncated at a line break; a longer URL exists
        kept.append(url)
    return _dedupe(kept + extra_urls) if extra else _dedupe(kept)


# --------------------------------------------------------------------------
# Email / phone
# --------------------------------------------------------------------------


def extract_emails(text: str) -> list[str]:
    """All email addresses in order; those under a References/Referees heading go last."""
    text = text or ""
    ref = _REFERENCES_RE.search(text)
    cut = ref.start() if ref else len(text)
    before = [m.group(0).rstrip(".") for m in _EMAIL_RE.finditer(text[:cut])]
    after = [m.group(0).rstrip(".") for m in _EMAIL_RE.finditer(text[cut:])]
    return before + after


def extract_email(text: str) -> str | None:
    """First email in `text`, preferring one outside a References/Referees section."""
    emails = extract_emails(text)
    return emails[0] if emails else None


def extract_phone_tokens(text: str) -> list[str]:
    """Digit-only forms of phone-number-like tokens (8-15 digits) in `text`."""
    out: list[str] = []
    for m in _PHONE_RE.finditer(text or ""):
        digits = re.sub(r"\D", "", m.group(0))
        if 8 <= len(digits) <= 15:
            out.append(digits)
    return out


# --------------------------------------------------------------------------
# Link classification
# --------------------------------------------------------------------------


def _host(parts) -> str:
    host = (parts.hostname or "").lower()
    return host[4:] if host.startswith("www.") else host


def _alnum(s: str | None) -> str:
    return re.sub(r"[^a-z0-9]", "", (s or "").lower())


def _owner_matches_candidate(owner: str, name: str | None, email: str | None) -> bool:
    o = _alnum(owner)
    if not o:
        return False
    local = _alnum((email or "").split("@")[0])
    joined = _alnum(name)
    if o in (local, joined) or (len(local) >= 4 and (local in o or (len(o) >= 4 and o in local))):
        return True
    tokens = [_alnum(t) for t in re.split(r"\s+", name or "") if len(_alnum(t)) >= 4]
    return any(t in o for t in tokens)


def classify_links(
    urls: list[str], name: str | None = None, email: str | None = None
) -> CandidateLinks:
    """Split URLs into GitHub profile / LinkedIn profile / everything else (project URLs).

    `name` / `email` are only used to choose a GitHub owner when the CV has repo URLs but no
    profile URL and the repo URLs belong to several owners.
    """
    github: str | None = None
    linkedin: str | None = None
    project_urls: list[str] = []
    repo_owners: list[str] = []

    for raw in _dedupe([_normalise_url(u) for u in urls or [] if u and u.strip()]):
        try:
            parts = urlsplit(raw)
            host = _host(parts)
        except ValueError:
            continue
        if parts.scheme.lower() not in ("http", "https") or not host or host in _EMAIL_PROVIDER_HOSTS:
            continue  # mailto:, tel:, javascript:, webmail ...
        segments = [s for s in parts.path.split("/") if s]

        if host == "github.com":
            if not segments:
                continue
            first = segments[0].lower()
            if first in _GITHUB_RESERVED:
                if first not in _GITHUB_JUNK:
                    project_urls.append(raw.rstrip("/"))  # e.g. /orgs/acme: org, not a person
                continue
            if len(segments) == 1:
                if github is None:
                    github = f"https://github.com/{segments[0]}"
                continue
            repo = re.sub(r"\.git$", "", segments[1], flags=re.IGNORECASE)
            repo_owners.append(segments[0])
            project_urls.append(f"https://github.com/{segments[0]}/{repo}")
            continue

        if host == "linkedin.com" or host.endswith(".linkedin.com"):
            if len(segments) >= 2 and segments[0].lower() == "in":
                if linkedin is None:
                    linkedin = f"https://{parts.hostname}/in/{segments[1]}"
                continue
            project_urls.append(raw.rstrip("/"))
            continue

        project_urls.append(raw)

    if github is None and repo_owners:
        distinct = {o.lower(): o for o in repo_owners}
        if len(distinct) == 1:
            github = f"https://github.com/{repo_owners[0]}"
        else:
            for owner in repo_owners:
                if _owner_matches_candidate(owner, name, email):
                    github = f"https://github.com/{owner}"
                    break
    return CandidateLinks(github=github, linkedin=linkedin, project_urls=_dedupe(project_urls))


# --------------------------------------------------------------------------
# File extraction
# --------------------------------------------------------------------------


def extract_text_and_links(file_name: str, data: bytes) -> tuple[str, list[str]]:
    """Return (text, hyperlink targets) for a .pdf or .docx file."""
    name = (file_name or "").lower().strip()
    if name.endswith(".pdf"):
        return _extract_pdf(data)
    if name.endswith(".docx"):
        return _extract_docx(data)
    raise UnsupportedFileError(
        f"Unsupported file type for '{file_name}'. Only .pdf and .docx CVs are supported."
    )


def _extract_pdf(data: bytes) -> tuple[str, list[str]]:
    import pymupdf

    if not data:
        raise ParseError("The PDF file is empty.")
    try:
        doc = pymupdf.open(stream=data, filetype="pdf")
    except Exception as exc:  # noqa: BLE001 - any MuPDF failure means unreadable
        raise ParseError(f"Could not open PDF: {exc}") from exc
    try:
        if doc.needs_pass:
            raise ParseError("The PDF is password protected.")
        pages: list[str] = []
        links: list[str] = []
        for page in doc:
            pages.append(page.get_text())
            for link in page.get_links():
                uri = link.get("uri")
                if uri and uri.strip():
                    links.append(_normalise_url(uri))
    except ParseError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise ParseError(f"Could not read PDF: {exc}") from exc
    finally:
        doc.close()
    return "\n".join(pages).strip(), _dedupe(links)


# -- DOCX: walk the XML so text boxes, content controls, tracked insertions, smart tags and
#    field-code hyperlinks are not lost ---------------------------------------------------
_W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
_MC = "{http://schemas.openxmlformats.org/markup-compatibility/2006}"
_P, _T, _TBL, _TR, _TC = _W + "p", _W + "t", _W + "tbl", _W + "tr", _W + "tc"
_TXBX = _W + "txbxContent"
_FALLBACK = _MC + "Fallback"
_HYPERLINK_FIELD_RE = re.compile(
    r"HYPERLINK\s+(?:\\o\s+\"[^\"]*\"\s+)?(?:\"([^\"]+)\"|([^\s\"\\]+))", re.IGNORECASE
)


def _paragraph_own_text(p) -> str:
    parts: list[str] = []

    def rec(e) -> None:
        for c in e:
            tag = c.tag
            if tag == _P or tag == _FALLBACK or tag == _TXBX:
                continue  # nested paragraphs/text boxes are emitted as their own lines
            if tag == _T:
                parts.append(c.text or "")
            elif tag == _W + "tab":
                parts.append("\t")
            elif tag == _W + "br" or tag == _W + "cr":
                parts.append("\n")
            else:
                rec(c)

    rec(p)
    return "".join(parts)


def _textboxes_in(p):
    stack = list(p)
    while stack:
        e = stack.pop(0)
        if e.tag == _FALLBACK:
            continue
        if e.tag == _TXBX:
            yield e
            continue
        stack = list(e) + stack


def _docx_lines(el, out: list[str]) -> None:
    for c in el:
        tag = c.tag
        if tag == _P:
            text = _paragraph_own_text(c)
            if text.strip():
                out.append(text)
            for box in _textboxes_in(c):
                _docx_lines(box, out)
        elif tag == _TBL:
            for tr in c.findall(_TR):
                cells = []
                for tc in tr.findall(_TC):
                    sub: list[str] = []
                    _docx_lines(tc, sub)
                    cell = " ".join(s.strip() for s in sub if s.strip())
                    if cell:
                        cells.append(cell)
                if cells:
                    out.append(" | ".join(cells))
        elif tag == _FALLBACK:
            continue
        else:
            _docx_lines(c, out)  # body, sdt, sdtContent, ins, smartTag, hyperlink, Choice ...


def _field_hyperlinks(root) -> list[str]:
    """HYPERLINK targets from w:fldSimple and complex fields (fldChar/instrText)."""
    found: list[str] = []

    def add(instr: str) -> None:
        m = _HYPERLINK_FIELD_RE.search(instr)
        if m:
            found.append(_normalise_url(m.group(1) or m.group(2)))

    stack: list[list[str]] = []
    for e in root.iter():
        if e.tag == _W + "fldSimple":
            add(e.get(_W + "instr") or "")
        elif e.tag == _W + "fldChar":
            kind = e.get(_W + "fldCharType")
            if kind == "begin":
                stack.append([])
            elif kind == "end" and stack:
                add("".join(stack.pop()))
        elif e.tag == _W + "instrText" and stack:
            stack[-1].append(e.text or "")
    return found


def _extract_docx(data: bytes) -> tuple[str, list[str]]:
    import docx
    from docx.opc.constants import RELATIONSHIP_TYPE as RT

    if not data:
        raise ParseError("The DOCX file is empty.")
    try:
        document = docx.Document(io.BytesIO(data))
        lines: list[str] = []
        _docx_lines(document.element.body, lines)
        links: list[str] = _field_hyperlinks(document.element.body)

        def collect(part) -> None:
            for rel in part.rels.values():
                if rel.reltype == RT.HYPERLINK and rel.is_external and rel.target_ref:
                    links.append(_normalise_url(rel.target_ref))

        collect(document.part)
        for section in document.sections:
            for hf in (
                section.header,
                section.first_page_header,
                section.even_page_header,
                section.footer,
                section.first_page_footer,
                section.even_page_footer,
            ):
                if hf.is_linked_to_previous:
                    continue
                extra: list[str] = []
                _docx_lines(hf._element, extra)
                for line in extra:
                    if line not in lines:
                        lines.append(line)
                links.extend(_field_hyperlinks(hf._element))
                collect(hf.part)
    except Exception as exc:  # noqa: BLE001 - bad zip, missing parts, malformed XML ...
        raise ParseError(f"Could not read DOCX: {exc}") from exc
    return "\n".join(lines).strip(), _dedupe([u for u in links if u])
