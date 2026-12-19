"""GitHub verification: CV projects vs the candidate's real repositories."""
from __future__ import annotations

import difflib
import logging
import re
from datetime import datetime, timezone
from urllib.parse import urlsplit

import httpx

from agents.verifier_safety import normalize_url
from utils.config import Settings
from utils.schemas import (
    CandidateProfile,
    CheckStatus,
    GitHubResult,
    LinkCheck,
    ProjectRepoMatch,
)

logger = logging.getLogger(__name__)

API_BASE = "https://api.github.com"
FUZZY_THRESHOLD = 0.8
PER_PAGE = 100
MAX_PAGES = 10
UNMATCHED_NOTE = "listed on CV but no matching repository"
FORK_NOTE = "repository is a fork, so it is not counted as the candidate's own work"

_USERNAME_RE = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9-]{0,38})$")
_RESERVED = {
    "orgs", "features", "about", "pricing", "topics", "marketplace", "settings", "login",
    "sponsors", "apps", "enterprise", "collections", "explore", "notifications", "pulls",
    "issues", "search", "site", "contact", "customer-stories", "readme", "join", "security",
}


def parse_github_url(url: str | None) -> tuple[str | None, str | None]:
    """Return (username, repo) from a github.com URL; (None, None) if not parseable."""
    if not url:
        return None, None
    try:
        parts = urlsplit(normalize_url(url))
    except ValueError:
        return None, None
    host = (parts.hostname or "").lower()
    if host not in ("github.com", "www.github.com"):
        return None, None
    segs = [s for s in parts.path.split("/") if s]
    if not segs or segs[0].lower() in _RESERVED or not _USERNAME_RE.match(segs[0]):
        return None, None
    repo = None
    if len(segs) > 1:
        repo = segs[1][:-4] if segs[1].endswith(".git") else segs[1]
    return segs[0], repo


def is_github_host(url: str | None) -> bool:
    try:
        host = (urlsplit(normalize_url(url or "")).hostname or "").lower()
    except ValueError:
        return False
    return host in ("github.com", "www.github.com")


def _norm_name(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


def _headers(settings: Settings) -> dict[str, str]:
    h = {
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": "hr-recruiter-agent",
    }
    if settings.github_token:
        h["Authorization"] = f"Bearer {settings.github_token}"
    return h


def _rate_limit_reason(resp: httpx.Response) -> str | None:
    """Return a human reason if the response is a rate-limit / forbidden response."""
    code = resp.status_code
    if code not in (403, 429):
        return None
    remaining = resp.headers.get("x-ratelimit-remaining")
    limited = code == 429 or remaining == "0" or "rate limit" in resp.text.lower() \
        or "retry-after" in resp.headers
    if not limited:
        return f"GitHub API returned HTTP {code} (forbidden)"
    reset = resp.headers.get("x-ratelimit-reset")
    when = ""
    if reset and reset.isdigit():
        when = " (resets at " + datetime.fromtimestamp(int(reset), timezone.utc).strftime(
            "%Y-%m-%d %H:%M UTC"
        ) + ")"
    hint = "" if "authorization" in resp.request.headers else "; set GITHUB_TOKEN for a higher limit"
    return f"GitHub API rate limit reached{when}{hint}"


def _next_link(resp: httpx.Response) -> str | None:
    for part in resp.headers.get("link", "").split(","):
        m = re.match(r'\s*<([^>]+)>\s*;\s*rel="next"', part)
        if m:
            return m.group(1)
    return None


class _GitHubUnavailable(Exception):
    """Rate limited / network / unexpected status: cannot verify."""


def _get(client: httpx.Client, url: str, headers: dict[str, str], api_urls: list[str]) -> httpx.Response:
    api_urls.append(url)
    try:
        resp = client.get(url, headers=headers)
    except httpx.HTTPError as exc:
        raise _GitHubUnavailable(f"GitHub API request failed: {exc.__class__.__name__}: {exc}") from exc
    reason = _rate_limit_reason(resp)
    if reason:
        raise _GitHubUnavailable(reason)
    return resp


def _fetch_repos(client: httpx.Client, username: str, headers: dict[str, str], api_urls: list[str]):
    repos: list[dict] = []
    url: str | None = f"{API_BASE}/users/{username}/repos?per_page={PER_PAGE}&type=owner"
    page = 1
    while url and page <= MAX_PAGES:
        resp = _get(client, url, headers, api_urls)
        if resp.status_code != 200:
            raise _GitHubUnavailable(f"GitHub API returned HTTP {resp.status_code} listing repositories")
        try:
            batch = resp.json()
        except ValueError as exc:
            raise _GitHubUnavailable("GitHub API returned invalid JSON for repositories") from exc
        if not isinstance(batch, list):
            raise _GitHubUnavailable("GitHub API returned an unexpected repositories response")
        repos.extend(r for r in batch if isinstance(r, dict))
        nxt = _next_link(resp)
        if nxt is None and len(batch) >= PER_PAGE:
            nxt = f"{API_BASE}/users/{username}/repos?per_page={PER_PAGE}&type=owner&page={page + 1}"
        url = nxt
        page += 1
    return repos


def match_project(project, repos: list[dict], username: str) -> tuple[dict | None, str, float]:
    """Best repo for a CV project: (repo, method, score)."""
    best: tuple[float, int, dict, str] | None = None
    p_norm = _norm_name(project.name)
    u_owner, u_repo = parse_github_url(project.url)
    for repo in repos:
        name = str(repo.get("name") or "")
        r_norm = _norm_name(name)
        if not r_norm:
            continue
        method, score = None, 0.0
        if u_repo and u_owner and u_owner.lower() == username.lower() and u_repo.lower() == name.lower():
            method, score = "project url points to repo", 2.0
        elif p_norm and p_norm == r_norm:
            method, score = "exact name", 1.0
        elif p_norm:
            ratio = difflib.SequenceMatcher(None, p_norm, r_norm).ratio()
            if ratio >= FUZZY_THRESHOLD:
                method, score = f"similar name ({ratio:.2f})", ratio
        if method is None:
            continue
        key = (score, 0 if repo.get("fork") else 1)
        if best is None or key > (best[0], best[1]):
            best = (score, key[1], repo, method)
    if best is None:
        return None, "", 0.0
    return best[2], best[3], best[0]


def _result_failed(profile_url, username, summary, status, api_urls, error=None) -> GitHubResult:
    return GitHubResult(
        profile_url=profile_url,
        username=username,
        status=status,
        checks=[
            LinkCheck(
                kind="github_profile",
                url=profile_url,
                status=status,
                summary=summary,
                evidence={"api_urls": list(api_urls)},
                error=error or (summary if status != CheckStatus.VERIFIED else None),
            )
        ],
    )


def check_github(
    profile: CandidateProfile,
    settings: Settings,
    *,
    http_client: httpx.Client | None = None,
) -> GitHubResult:
    # Username from the CV's GitHub link (profile or repo URL), else from a project URL.
    candidates = [profile.links.github] + [p.url for p in profile.projects] + list(
        profile.links.project_urls
    )
    candidates = [c for c in candidates if c and c.strip()]
    given = (profile.links.github or "").strip() or None
    username = None
    for c in candidates:
        username, _ = parse_github_url(c)
        if username:
            break
    if username is None:
        if given:
            return _result_failed(
                given, None, f"GitHub URL has no usable username — {given}", CheckStatus.FAILED, []
            )
        return GitHubResult(status=CheckStatus.NOT_PROVIDED)

    profile_url = f"https://github.com/{username}"
    api_urls: list[str] = []
    own_client = http_client is None
    client = http_client or httpx.Client(timeout=15.0, follow_redirects=True)
    headers = _headers(settings)
    try:
        try:
            resp = _get(client, f"{API_BASE}/users/{username}", headers, api_urls)
            if resp.status_code == 404:
                return _result_failed(
                    profile_url, username, "GitHub profile not found", CheckStatus.FAILED, api_urls,
                    error=f"GET {api_urls[-1]} returned 404",
                )
            if resp.status_code != 200:
                raise _GitHubUnavailable(f"GitHub API returned HTTP {resp.status_code} for the profile")
            try:
                user = resp.json()
            except ValueError as exc:
                raise _GitHubUnavailable("GitHub API returned invalid JSON for the profile") from exc
            repos = _fetch_repos(client, username, headers, api_urls)
        except _GitHubUnavailable as exc:
            return _result_failed(
                profile_url, username,
                f"GitHub check could not be completed: {exc}", CheckStatus.COULD_NOT_VERIFY,
                api_urls, error=str(exc),
            )
    finally:
        if own_client:
            client.close()

    matches: list[ProjectRepoMatch] = []
    repo_checks: list[LinkCheck] = []
    seen_repos: dict[str, LinkCheck] = {}
    for project in profile.projects:
        repo, method, score = match_project(project, repos, username)
        if repo is None:
            matches.append(ProjectRepoMatch(project_name=project.name, matched=False, note=UNMATCHED_NOTE))
            continue
        is_fork = bool(repo.get("fork"))
        note = f"matched by {method}"
        if is_fork:
            note += f"; {FORK_NOTE}"
        html_url = repo.get("html_url") or f"{profile_url}/{repo.get('name')}"
        matches.append(
            ProjectRepoMatch(
                project_name=project.name, matched=True, repo_name=repo.get("name"),
                repo_url=html_url, is_fork=is_fork, note=note,
            )
        )
        key = str(repo.get("name"))
        if key in seen_repos:
            seen_repos[key].evidence["matched_projects"].append(project.name)
            continue
        check = LinkCheck(
            kind="github_repo",
            url=html_url,
            status=CheckStatus.MISMATCH if is_fork else CheckStatus.VERIFIED,
            summary=(
                f"Repository {repo.get('name')} exists for CV project '{project.name}' "
                + ("but is a fork, not the candidate's own work" if is_fork
                   else "and is the candidate's own (non-fork) work")
            ),
            evidence={
                "api_urls": list(api_urls),
                "repo_name": repo.get("name"),
                "is_fork": is_fork,
                "matched_projects": [project.name],
                "match_method": method,
                "language": repo.get("language"),
                "pushed_at": repo.get("pushed_at"),
            },
        )
        seen_repos[key] = check
        repo_checks.append(check)

    unmatched = [m.project_name for m in matches if not m.matched]
    forks = [m.project_name for m in matches if m.matched and m.is_fork]
    summary = f"Opened GitHub profile {profile_url} via API: found, {len(repos)} owned repositories."
    if profile.projects:
        ok = len(matches) - len(unmatched) - len(forks)
        summary += f" {ok} of {len(matches)} CV projects matched an original repository."
        if unmatched:
            summary += " No matching repository for: " + ", ".join(unmatched) + "."
        if forks:
            summary += " Matched only as a fork: " + ", ".join(forks) + "."
    profile_check = LinkCheck(
        kind="github_profile",
        url=profile_url,
        status=CheckStatus.VERIFIED,
        summary=summary,
        evidence={
            "api_urls": api_urls,
            "login": user.get("login") if isinstance(user, dict) else None,
            "name": user.get("name") if isinstance(user, dict) else None,
            "public_repos": user.get("public_repos") if isinstance(user, dict) else None,
            "repo_count_fetched": len(repos),
            "repo_names": [r.get("name") for r in repos][:200],
            "unmatched_projects": unmatched,
            "fork_only_projects": forks,
        },
    )
    status = CheckStatus.MISMATCH if (unmatched or forks) else CheckStatus.VERIFIED
    return GitHubResult(
        profile_url=profile_url,
        username=username,
        status=status,
        project_matches=matches,
        repo_count=len(repos),
        checks=[profile_check, *repo_checks],
    )
