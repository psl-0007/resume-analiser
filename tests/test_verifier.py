"""Tests for agents/verifier.py: GitHub (respx), real headless Chromium against local
fixture pages (SSRF guard bypassed only for 127.0.0.1), LinkedIn, SSRF guard."""
from __future__ import annotations

import dataclasses
from concurrent.futures import ThreadPoolExecutor
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import httpx
import pytest
import respx

import agents.verifier as verifier
from agents.verifier import (
    check_github,
    check_linkedin,
    check_project_url,
    check_project_urls,
    compare_linkedin_text,
    linkedin_pdf_to_text,
    verify_candidate,
)
from agents.verifier_browser import launch_browser
from agents.verifier_safety import (
    HostResolutionError,
    UnsafeURLError,
    normalize_url,
    validate_url,
)
from utils.schemas import (
    CandidateLinks,
    CandidateProfile,
    CheckStatus,
    CVProject,
    EducationEntry,
    ExperienceEntry,
)

FIXTURES = Path(__file__).parent / "fixtures" / "verifier"
LOCAL = ["127.0.0.1"]  # SSRF bypass, tests only
API = "https://api.github.com"


# =========================================================================== GitHub
def _repo(name: str, fork: bool = False) -> dict:
    return {
        "name": name, "fork": fork, "html_url": f"https://github.com/ashaverma/{name}",
        "language": "Python", "pushed_at": "2024-01-01T00:00:00Z",
    }


def _user_ok() -> httpx.Response:
    return httpx.Response(200, json={"login": "ashaverma", "name": "Asha Verma", "public_repos": 3})


@respx.mock
def test_github_profile_found_with_unmatched_project(settings, sample_profile):
    respx.get(f"{API}/users/ashaverma").mock(return_value=_user_ok())
    repos_route = respx.get(f"{API}/users/ashaverma/repos").mock(
        return_value=httpx.Response(200, json=[_repo("invoice-parser"), _repo("dotfiles")])
    )
    res = check_github(sample_profile, settings)

    assert res.username == "ashaverma"
    assert res.profile_url == "https://github.com/ashaverma"
    assert res.repo_count == 2
    assert res.status == CheckStatus.MISMATCH  # one CV project has no repo
    by_name = {m.project_name: m for m in res.project_matches}
    assert by_name["invoice-parser"].matched and by_name["invoice-parser"].is_fork is False
    assert by_name["invoice-parser"].repo_url == "https://github.com/ashaverma/invoice-parser"
    assert by_name["task-tracker"].matched is False
    assert by_name["task-tracker"].note == "listed on CV but no matching repository"
    kinds = [c.kind for c in res.checks]
    assert kinds == ["github_profile", "github_repo"]
    repo_check = res.checks[1]
    assert repo_check.status == CheckStatus.VERIFIED
    assert repo_check.evidence["repo_name"] == "invoice-parser"
    assert repo_check.evidence["is_fork"] is False
    assert any("/users/ashaverma/repos?per_page=100&type=owner" in u for u in res.checks[0].evidence["api_urls"])
    assert res.checks[0].evidence["unmatched_projects"] == ["task-tracker"]
    # no token configured -> no Authorization header
    assert "authorization" not in repos_route.calls[0].request.headers


@respx.mock
def test_github_token_sent_only_when_configured(settings, sample_profile):
    s = dataclasses.replace(settings, github_token="ghp_test")
    user = respx.get(f"{API}/users/ashaverma").mock(return_value=_user_ok())
    respx.get(f"{API}/users/ashaverma/repos").mock(return_value=httpx.Response(200, json=[]))
    check_github(sample_profile, s)
    assert user.calls[0].request.headers["authorization"] == "Bearer ghp_test"


@respx.mock
def test_github_all_projects_matched_is_verified(settings, sample_profile):
    respx.get(f"{API}/users/ashaverma").mock(return_value=_user_ok())
    respx.get(f"{API}/users/ashaverma/repos").mock(
        return_value=httpx.Response(200, json=[_repo("invoice-parser"), _repo("task_tracker")])
    )
    res = check_github(sample_profile, settings)
    assert res.status == CheckStatus.VERIFIED
    assert all(m.matched for m in res.project_matches)
    assert len(res.checks) == 3


@respx.mock
def test_github_profile_404(settings, sample_profile):
    respx.get(f"{API}/users/ashaverma").mock(return_value=httpx.Response(404, json={"message": "Not Found"}))
    res = check_github(sample_profile, settings)
    assert res.status == CheckStatus.FAILED
    assert res.checks[0].summary == "GitHub profile not found"
    assert res.project_matches == []


@pytest.mark.parametrize("code", [403, 429])
@respx.mock
def test_github_rate_limit_is_could_not_verify(settings, sample_profile, code):
    respx.get(f"{API}/users/ashaverma").mock(
        return_value=httpx.Response(
            code, json={"message": "API rate limit exceeded"},
            headers={"x-ratelimit-remaining": "0", "x-ratelimit-reset": "1893456000"},
        )
    )
    res = check_github(sample_profile, settings)
    assert res.status == CheckStatus.COULD_NOT_VERIFY
    assert "rate limit" in res.checks[0].summary.lower()
    assert "GITHUB_TOKEN" in res.checks[0].summary
    assert res.checks[0].error


@respx.mock
def test_github_network_error_is_could_not_verify(settings, sample_profile):
    respx.get(f"{API}/users/ashaverma").mock(side_effect=httpx.ConnectError("boom"))
    res = check_github(sample_profile, settings)
    assert res.status == CheckStatus.COULD_NOT_VERIFY
    assert "boom" in (res.checks[0].error or "")


@respx.mock
def test_github_pagination_follows_link_header(settings, sample_profile):
    respx.get(f"{API}/users/ashaverma").mock(return_value=_user_ok())
    page1 = [_repo(f"filler-{i}") for i in range(100)]
    next_url = f"{API}/users/ashaverma/repos?per_page=100&type=owner&page=2"
    route = respx.get(f"{API}/users/ashaverma/repos").mock(
        side_effect=[
            httpx.Response(200, json=page1, headers={"link": f'<{next_url}>; rel="next"'}),
            httpx.Response(200, json=[_repo("task-tracker"), _repo("invoice-parser")]),
        ]
    )
    res = check_github(sample_profile, settings)
    assert route.call_count == 2
    assert res.repo_count == 102
    assert res.status == CheckStatus.VERIFIED
    assert any("page=2" in u for u in res.checks[0].evidence["api_urls"])


@respx.mock
def test_github_pagination_without_link_header_uses_page_param(settings, sample_profile):
    respx.get(f"{API}/users/ashaverma").mock(return_value=_user_ok())
    route = respx.get(f"{API}/users/ashaverma/repos").mock(
        side_effect=[
            httpx.Response(200, json=[_repo(f"filler-{i}") for i in range(100)]),
            httpx.Response(200, json=[_repo("task-tracker")]),
        ]
    )
    res = check_github(sample_profile, settings)
    assert route.call_count == 2
    assert route.calls[1].request.url.params["page"] == "2"
    assert res.repo_count == 101


@respx.mock
def test_github_fork_does_not_count_as_own_work(settings, sample_profile):
    respx.get(f"{API}/users/ashaverma").mock(return_value=_user_ok())
    respx.get(f"{API}/users/ashaverma/repos").mock(
        return_value=httpx.Response(200, json=[_repo("invoice-parser", fork=True), _repo("task-tracker")])
    )
    res = check_github(sample_profile, settings)
    m = {x.project_name: x for x in res.project_matches}["invoice-parser"]
    assert m.matched and m.is_fork is True
    assert "fork" in (m.note or "")
    assert res.status == CheckStatus.MISMATCH
    fork_check = [c for c in res.checks if c.kind == "github_repo" and c.evidence["repo_name"] == "invoice-parser"][0]
    assert fork_check.status == CheckStatus.MISMATCH
    assert fork_check.evidence["is_fork"] is True


@respx.mock
def test_github_prefers_original_over_fork_with_same_name(settings, sample_profile):
    respx.get(f"{API}/users/ashaverma").mock(return_value=_user_ok())
    respx.get(f"{API}/users/ashaverma/repos").mock(
        return_value=httpx.Response(
            200, json=[_repo("invoice-parser", fork=True), _repo("Invoice_Parser"), _repo("task-tracker")]
        )
    )
    res = check_github(sample_profile, settings)
    m = {x.project_name: x for x in res.project_matches}["invoice-parser"]
    assert m.repo_name == "Invoice_Parser" and m.is_fork is False


@respx.mock
def test_github_fuzzy_match_and_non_match(settings):
    profile = CandidateProfile(
        links=CandidateLinks(github="github.com/ashaverma"),  # scheme-less on purpose
        projects=[CVProject(name="Invoice Parsr"), CVProject(name="Weather Dashboard")],
    )
    respx.get(f"{API}/users/ashaverma").mock(return_value=_user_ok())
    respx.get(f"{API}/users/ashaverma/repos").mock(
        return_value=httpx.Response(200, json=[_repo("invoice-parser"), _repo("blog-engine")])
    )
    res = check_github(profile, settings)
    by = {m.project_name: m for m in res.project_matches}
    assert by["Invoice Parsr"].matched and by["Invoice Parsr"].repo_name == "invoice-parser"
    assert "similar name" in by["Invoice Parsr"].note
    assert by["Weather Dashboard"].matched is False


@respx.mock
def test_github_username_from_repo_url_and_project_url_match(settings):
    profile = CandidateProfile(
        links=CandidateLinks(github="https://github.com/ashaverma/ocr-svc"),
        projects=[CVProject(name="OCR Service", url="https://github.com/ashaverma/ocr-svc")],
    )
    respx.get(f"{API}/users/ashaverma").mock(return_value=_user_ok())
    respx.get(f"{API}/users/ashaverma/repos").mock(return_value=httpx.Response(200, json=[_repo("ocr-svc")]))
    res = check_github(profile, settings)
    assert res.username == "ashaverma"
    assert res.project_matches[0].matched and res.project_matches[0].repo_name == "ocr-svc"
    assert "project url" in res.project_matches[0].note


@respx.mock
def test_github_not_provided_makes_no_requests(settings):
    res = check_github(CandidateProfile(projects=[CVProject(name="x")]), settings)
    assert res.status == CheckStatus.NOT_PROVIDED
    assert res.checks == []
    assert respx.calls.call_count == 0


# =========================================================================== SSRF guard
@pytest.mark.parametrize(
    "url",
    [
        "http://127.0.0.1:8000/",
        "http://localhost/",
        "http://169.254.169.254/latest/meta-data/",
        "http://10.0.0.5/",
        "http://192.168.1.1/",
        "http://[::1]/",
        "http://[::ffff:127.0.0.1]/",
        "http://0.0.0.0/",
        "http://2130706433/",  # decimal form of 127.0.0.1
        "http://224.0.0.1/",
        "file:///etc/passwd",
        "ftp://example.com/x",
        "javascript:alert(1)",
        "http://user:pass@example.com/",
    ],
)
def test_validate_url_refuses_unsafe(url):
    with pytest.raises(UnsafeURLError):
        validate_url(url)


def test_validate_url_unresolvable_host_is_dns_error():
    with pytest.raises(HostResolutionError):
        validate_url("http://no-such-host.invalid/")


def test_validate_url_accepts_public_ip_and_normalizes():
    assert validate_url("http://93.184.216.34/") == "http://93.184.216.34/"
    assert normalize_url("example.com/app") == "https://example.com/app"
    assert normalize_url("localhost:8080/x") == "https://localhost:8080/x"
    assert normalize_url("file:///etc/passwd") == "file:///etc/passwd"


def test_allow_hosts_bypass_is_explicit(monkeypatch):
    assert validate_url("http://127.0.0.1:1/", allow_hosts=["127.0.0.1"])
    with pytest.raises(UnsafeURLError):
        validate_url("http://localhost:1/", allow_hosts=["127.0.0.1"])  # only listed hosts
    monkeypatch.setenv("VERIFIER_ALLOW_HOSTS", "localhost")
    assert validate_url("http://localhost:1/")


# =========================================================================== local web server
class _Handler(BaseHTTPRequestHandler):
    hits: list[str] = []

    def log_message(self, *a):  # silence
        pass

    def _send(self, code, body: bytes, ctype="text/html; charset=utf-8", headers=None):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        for k, v in (headers or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):  # noqa: N802
        type(self).hits.append(self.path)
        try:
            path = self.path.split("?")[0]
            page = lambda name: (FIXTURES / name).read_bytes()  # noqa: E731
            if path == "/slow":
                time.sleep(4)
                self._send(200, page("working.html"))
            elif path == "/status404":
                self._send(404, b"<html><body><h1>Not Found</h1><p>nothing here at all</p></body></html>")
            elif path == "/status500":
                self._send(500, b"<html><body><h1>Internal Server Error</h1></body></html>")
            elif path == "/redirect-working":
                self._send(302, b"", headers={"Location": "/working.html"})
            elif path == "/redirect-authwall":
                self._send(302, b"", headers={"Location": "/authwall?trk=x"})
            elif path == "/authwall":
                self._send(200, page("linkedin_authwall.html"))
            elif path == "/redirect-metadata":
                self._send(302, b"", headers={"Location": "http://169.254.169.254/latest/meta-data/"})
            elif path == "/li-999":
                self._send(999, b"<html><body>Request denied</body></html>")
            elif path == "/li-404":
                self._send(404, b"<html><body><h1>Page not found</h1><p>This page doesn't exist</p></body></html>")
            elif path == "/li-blocked-text":
                self._send(200, b"<html><body><h1>Access denied</h1><p>Unusual activity detected from your network. Please verify you are human.</p></body></html>")
            elif path == "/in/asha":
                self._send(200, page("linkedin_profile.html"))
            elif path == "/in/asha-different":
                self._send(200, page("linkedin_profile_different.html"))
            elif path == "/download":
                self._send(200, b"PK\x03\x04binary", ctype="application/octet-stream",
                           headers={"Content-Disposition": 'attachment; filename="x.zip"'})
            elif path == "/dialog":
                self._send(200, b"<html><head><title>Invoice Parser</title></head><body>"
                           b"<script>alert('hi'); confirm('sure?');</script>"
                           b"<h1>Invoice Parser</h1><p>Python FastAPI OCR invoice extraction service with a long enough body.</p></body></html>")
            elif path.endswith(".html") and (FIXTURES / path.lstrip("/")).is_file():
                self._send(200, page(path.lstrip("/")))
            else:
                self._send(404, b"<html><body>unknown test path</body></html>")
        except (BrokenPipeError, ConnectionResetError):
            pass


@pytest.fixture(scope="module")
def server():
    _Handler.hits = []
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    httpd.daemon_threads = True
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}"
    httpd.shutdown()
    httpd.server_close()


@pytest.fixture(scope="module")
def browser():
    from utils.config import Settings

    s = Settings(
        openrouter_api_key=None, llm_model="m", llm_base_url="http://x", llm_max_retries=1,
        llm_timeout_s=1, llm_temperature=0, github_token=None, supabase_url=None,
        supabase_key=None, sqlite_path=":memory:", page_timeout_ms=5000, screenshot_dir="x",
        headless=True,
    )
    pw, b = launch_browser(s)
    yield b
    b.close()
    pw.stop()


@pytest.fixture
def project() -> CVProject:
    return CVProject(
        name="invoice-parser", description="OCR-based invoice extraction service.",
        url=None, technologies=["Python", "FastAPI"],
    )


# =========================================================================== project URLs (real Chromium)
def test_working_page_is_verified_with_screenshot(server, browser, settings, project):
    url = f"{server}/working.html"
    chk = check_project_url(url, settings, browser=browser, project=project, allow_hosts=LOCAL)
    assert chk.kind == "project_url"
    assert chk.status == CheckStatus.VERIFIED, chk.summary
    assert chk.evidence["http_status"] == 200
    assert chk.evidence["title"].startswith("Invoice Parser")
    assert chk.evidence["visible_text_length"] > 100
    assert chk.evidence["final_url"] == url
    assert chk.evidence["page_errors"] == []
    assert chk.screenshot_path and Path(chk.screenshot_path).is_file()
    assert Path(chk.screenshot_path).parent == Path(settings.screenshot_dir)
    assert Path(chk.screenshot_path).stat().st_size > 500
    assert "Opened" in chk.summary and "HTTP 200" in chk.summary


def test_redirect_final_url_recorded(server, browser, settings, project):
    chk = check_project_url(f"{server}/redirect-working", settings, browser=browser,
                            project=project, allow_hosts=LOCAL)
    assert chk.status == CheckStatus.VERIFIED
    assert chk.evidence["final_url"].endswith("/working.html")
    assert chk.evidence["redirected"] is True
    assert "redirected to" in chk.summary


def test_blank_page_fails(server, browser, settings, project):
    chk = check_project_url(f"{server}/blank.html", settings, browser=browser, project=project, allow_hosts=LOCAL)
    assert chk.status == CheckStatus.FAILED
    assert "blank" in chk.summary.lower()
    assert chk.screenshot_path


def test_http_404_fails(server, browser, settings):
    chk = check_project_url(f"{server}/status404", settings, browser=browser, allow_hosts=LOCAL)
    assert chk.status == CheckStatus.FAILED
    assert chk.evidence["http_status"] == 404
    assert "404" in chk.summary


def test_http_500_fails(server, browser, settings):
    chk = check_project_url(f"{server}/status500", settings, browser=browser, allow_hosts=LOCAL)
    assert chk.status == CheckStatus.FAILED and chk.evidence["http_status"] == 500


def test_soft_404_page_fails(server, browser, settings, project):
    chk = check_project_url(f"{server}/notfound.html", settings, browser=browser, project=project, allow_hosts=LOCAL)
    assert chk.status == CheckStatus.FAILED
    assert "error or parked" in chk.summary


def test_parked_domain_page_fails(server, browser, settings, project):
    chk = check_project_url(f"{server}/parked.html", settings, browser=browser, project=project, allow_hosts=LOCAL)
    assert chk.status == CheckStatus.FAILED
    assert "for sale" in chk.summary.lower()


def test_js_error_is_recorded(server, browser, settings, project):
    chk = check_project_url(f"{server}/jserror.html", settings, browser=browser, project=project, allow_hosts=LOCAL)
    assert chk.status == CheckStatus.VERIFIED  # renders real content, error is reported
    assert any("boom" in e for e in chk.evidence["page_errors"])
    assert "JavaScript error" in chk.summary


def test_mismatching_page_is_mismatch(server, browser, settings, project):
    chk = check_project_url(f"{server}/mismatch.html", settings, browser=browser, project=project, allow_hosts=LOCAL)
    assert chk.status == CheckStatus.MISMATCH
    assert "Sunrise Bakery" in chk.summary
    assert "invoice-parser" in chk.summary
    assert chk.evidence["project"]["keywords_found"] == []


def test_mismatch_llm_can_overrule_keywords_and_failure_falls_back(server, browser, settings, project, fake_llm):
    url = f"{server}/mismatch.html"
    fake_llm.queue({"matches": True, "reason": "it is the project's marketing page"})
    chk = check_project_url(url, settings, browser=browser, project=project, llm=fake_llm, allow_hosts=LOCAL)
    assert chk.status == CheckStatus.VERIFIED
    assert chk.evidence["project"]["match_method"] == "llm"
    # LLM failure (empty queue raises LLMError): keyword verdict is kept
    chk = check_project_url(url, settings, browser=browser, project=project, llm=fake_llm, allow_hosts=LOCAL)
    assert chk.status == CheckStatus.MISMATCH
    assert "llm_error" in chk.evidence["project"]


def test_no_project_means_no_comparison(server, browser, settings):
    chk = check_project_url(f"{server}/mismatch.html", settings, browser=browser, allow_hosts=LOCAL)
    assert chk.status == CheckStatus.VERIFIED
    assert "Not compared" in chk.summary


def test_slow_page_times_out(server, browser, settings, project):
    s = dataclasses.replace(settings, page_timeout_ms=700)
    started = time.monotonic()
    chk = check_project_url(f"{server}/slow", s, browser=browser, project=project, allow_hosts=LOCAL)
    assert time.monotonic() - started < 3.5
    assert chk.status == CheckStatus.FAILED
    assert "timed out" in chk.summary


def test_dns_failure_fails(browser, settings):
    chk = check_project_url("http://no-such-host.invalid/", settings, browser=browser)
    assert chk.status == CheckStatus.FAILED
    assert "could not be resolved" in chk.summary


def test_dialogs_are_dismissed_and_downloads_not_saved(server, browser, settings, project):
    chk = check_project_url(f"{server}/dialog", settings, browser=browser, project=project, allow_hosts=LOCAL)
    assert chk.status == CheckStatus.VERIFIED, chk.summary  # alert()/confirm() did not hang the page
    chk = check_project_url(f"{server}/download", settings, browser=browser, allow_hosts=LOCAL)
    assert chk.status == CheckStatus.FAILED
    assert "download" in chk.summary.lower()


def test_ssrf_guard_blocks_without_connecting(server, browser, settings):
    before = len(_Handler.hits)
    for url in (f"{server}/working.html", "http://169.254.169.254/latest/meta-data/",
                "file:///etc/passwd", "http://localhost:1/"):
        chk = check_project_url(url, settings, browser=browser)  # guard NOT bypassed
        assert chk.status == CheckStatus.FAILED, url
        assert "Refused to open" in chk.summary, chk.summary
        assert chk.screenshot_path is None
    assert len(_Handler.hits) == before  # the local server was never contacted


def test_redirect_to_internal_address_is_blocked(server, browser, settings):
    # 127.0.0.1 is allowed (fixture server) but the redirect target 169.254.169.254 is not.
    chk = check_project_url(f"{server}/redirect-metadata", settings, browser=browser, allow_hosts=LOCAL)
    assert chk.status == CheckStatus.FAILED
    assert "169.254.169.254" in chk.summary
    assert chk.evidence["blocked_requests"]


def test_github_urls_skipped_and_cap_and_dedupe(server, browser, settings):
    urls = ["https://github.com/ashaverma/x", f"{server}/working.html", f"{server}/working.html/"]
    checks = check_project_urls(urls, settings, browser=browser, allow_hosts=LOCAL)
    assert len(checks) == 1 and checks[0].url == f"{server}/working.html"
    many = [f"{server}/working.html?i={i}" for i in range(4)]
    checks = check_project_urls(many, settings, browser=browser, allow_hosts=LOCAL, max_urls=2)
    assert [c.status for c in checks] == [CheckStatus.VERIFIED, CheckStatus.VERIFIED,
                                          CheckStatus.COULD_NOT_VERIFY, CheckStatus.COULD_NOT_VERIFY]
    assert "only the first 2" in checks[2].summary


def test_check_project_urls_pairs_url_with_cv_project(server, browser, settings):
    url = f"{server}/mismatch.html"
    projects = [CVProject(name="invoice-parser", description="OCR invoice extraction", url=url,
                          technologies=["Python"])]
    checks = check_project_urls([url], settings, browser=browser, projects=projects, allow_hosts=LOCAL)
    assert checks[0].status == CheckStatus.MISMATCH


# =========================================================================== LinkedIn (browser)
def _li_profile(url: str | None, sample: CandidateProfile) -> CandidateProfile:
    return sample.model_copy(update={"links": CandidateLinks(linkedin=url)})


def test_linkedin_authwall_redirect_is_login_wall(server, browser, settings, sample_profile):
    url = f"{server}/redirect-authwall"
    res = check_linkedin(_li_profile(url, sample_profile), settings, browser=browser, allow_hosts=LOCAL)
    assert res.status == CheckStatus.COULD_NOT_VERIFY
    assert res.failure_reason == "login wall"
    assert res.extracted is None
    assert res.checks[0].summary == f"LinkedIn check failed: login wall — {url}"
    assert res.checks[0].kind == "linkedin"
    assert res.checks[0].evidence["final_url"].endswith("/authwall?trk=x")


def test_linkedin_login_text_without_profile_content_is_login_wall(server, browser, settings, sample_profile):
    url = f"{server}/linkedin_authwall.html"
    res = check_linkedin(_li_profile(url, sample_profile), settings, browser=browser, allow_hosts=LOCAL)
    assert res.failure_reason == "login wall"
    assert res.extracted is None and res.mismatches == []


def test_linkedin_999_is_blocked(server, browser, settings, sample_profile):
    url = f"{server}/li-999"
    res = check_linkedin(_li_profile(url, sample_profile), settings, browser=browser, allow_hosts=LOCAL)
    assert res.failure_reason == "page blocked"
    assert res.checks[0].summary == f"LinkedIn check failed: page blocked — {url}"


def test_linkedin_blocked_text(server, browser, settings, sample_profile):
    res = check_linkedin(_li_profile(f"{server}/li-blocked-text", sample_profile), settings,
                         browser=browser, allow_hosts=LOCAL)
    assert res.failure_reason == "page blocked"


def test_linkedin_404_is_not_found(server, browser, settings, sample_profile):
    res = check_linkedin(_li_profile(f"{server}/li-404", sample_profile), settings,
                         browser=browser, allow_hosts=LOCAL)
    assert res.failure_reason == "profile not found"
    assert res.status == CheckStatus.COULD_NOT_VERIFY


def test_linkedin_timeout(server, browser, settings, sample_profile):
    s = dataclasses.replace(settings, page_timeout_ms=700)
    res = check_linkedin(_li_profile(f"{server}/slow", sample_profile), s, browser=browser, allow_hosts=LOCAL)
    assert res.failure_reason == "timed out"
    assert res.extracted is None


def test_linkedin_unsafe_url_is_refused(server, browser, settings, sample_profile):
    res = check_linkedin(_li_profile(f"{server}/in/asha", sample_profile), settings, browser=browser)
    assert res.status == CheckStatus.COULD_NOT_VERIFY
    assert res.failure_reason.startswith("URL refused as unsafe")


def test_linkedin_not_provided(browser, settings, sample_profile):
    res = check_linkedin(_li_profile(None, sample_profile), settings, browser=browser)
    assert res.status == CheckStatus.NOT_PROVIDED and res.checks == []


def test_linkedin_matching_profile_is_verified(server, browser, settings, sample_profile):
    url = f"{server}/in/asha"
    res = check_linkedin(_li_profile(url, sample_profile), settings, browser=browser, allow_hosts=LOCAL)
    assert res.status == CheckStatus.VERIFIED, (res.mismatches, res.missing_on_linkedin)
    assert res.source == "browser"
    assert res.mismatches == [] and res.missing_on_linkedin == []
    assert res.extracted["education"][0]["graduation_year"] == 2019
    assert "Docker" in res.extracted["skills"]
    assert res.checks[0].screenshot_path and Path(res.checks[0].screenshot_path).is_file()
    assert res.checks[0].evidence["http_status"] == 200


def test_linkedin_different_profile_reports_mismatch_and_missing(server, browser, settings, sample_profile):
    url = f"{server}/in/asha-different"
    res = check_linkedin(_li_profile(url, sample_profile), settings, browser=browser, allow_hosts=LOCAL)
    assert res.status == CheckStatus.MISMATCH
    assert any("Graduation year" in m and "2019" in m and "2020" in m for m in res.mismatches)
    assert "Company: Globex" in res.missing_on_linkedin
    assert "Skill: Docker" in res.missing_on_linkedin


# =========================================================================== compare_linkedin_text
_LI_TEXT = """Asha Verma
Backend Engineer at Acme Corp
Experience
Backend Engineer
Acme Corp
Jun 2021 - Aug 2024
Education
NIT Trichy
B.Tech Computer Science
2015 - 2020
Skills
Python
FastAPI
PostgreSQL
Docker
AWS
"""


def test_compare_text_graduation_year_mismatch_and_missing_company(sample_profile):
    res = compare_linkedin_text(sample_profile, _LI_TEXT, source="pasted_text")
    assert res.status == CheckStatus.MISMATCH
    assert res.source == "pasted_text"
    assert res.mismatches == ["Graduation year (NIT Trichy): CV says 2019, LinkedIn shows 2020"]
    assert "Company: Globex" in res.missing_on_linkedin
    assert "Job title: Junior Developer" in res.missing_on_linkedin
    assert not any(s.startswith("Skill:") for s in res.missing_on_linkedin)
    assert res.extracted["education"][0]["graduation_year"] == 2020
    assert res.checks[0].kind == "linkedin" and res.checks[0].status == CheckStatus.MISMATCH


def test_compare_text_verified_when_everything_matches(sample_profile):
    text = _LI_TEXT.replace("2015 - 2020", "2015 - 2019") + "Globex\nJunior Developer\nJul 2019 - May 2021\n"
    res = compare_linkedin_text(sample_profile, text, source="pdf_export", url="https://linkedin.com/in/x")
    assert res.status == CheckStatus.VERIFIED, res.mismatches
    assert res.mismatches == [] and res.missing_on_linkedin == []
    assert res.url == "https://linkedin.com/in/x"


def test_compare_text_title_and_date_mismatch(sample_profile):
    text = (
        "Asha Verma\nExperience\nStaff Architect\nAcme Corp\nJan 2018 - Dec 2019\n"
        "Education\nNIT Trichy\n2015 - 2019\n"
    )
    res = compare_linkedin_text(sample_profile, text, source="pasted_text")
    assert res.status == CheckStatus.MISMATCH
    assert any(m.startswith("Job title at Acme Corp") and "Backend Engineer" in m for m in res.mismatches)
    assert any(m.startswith("Dates at Acme Corp") and "2021" in m for m in res.mismatches)


def test_compare_text_never_invents_values():
    profile = CandidateProfile(
        name="Zed Zimmer", skills=["Rust"],
        experience=[ExperienceEntry(title="CTO", company="Hooli", start="2020", end="2022")],
        education=[EducationEntry(institution="MIT", qualification="PhD Physics", graduation_year=2010)],
    )
    res = compare_linkedin_text(profile, "Some unrelated text about gardening and tomatoes, nothing else.",
                                source="pasted_text")
    assert res.status == CheckStatus.VERIFIED  # nothing contradicts the CV...
    assert res.extracted["positions"] == [] and res.extracted["education"] == []
    assert res.extracted["skills"] == [] and res.extracted["name"] is None
    for item in ("Name: Zed Zimmer", "Company: Hooli", "Job title: CTO", "Education: MIT",
                 "Degree: PhD Physics", "Skill: Rust"):
        assert item in res.missing_on_linkedin  # ...but everything is reported as missing


def test_compare_empty_text_is_could_not_verify(sample_profile):
    res = compare_linkedin_text(sample_profile, "  ", source="pasted_text")
    assert res.status == CheckStatus.COULD_NOT_VERIFY
    assert res.extracted is None and res.failure_reason


def test_compare_with_llm_extraction(sample_profile, fake_llm):
    fake_llm.queue(
        {
            "name": "Asha Verma",
            "positions": [
                {"title": "Principal Engineer", "company": "Acme Corp", "start": "Jun 2021", "end": "Aug 2024"},
                {"title": "Wizard", "company": "Hogwarts", "start": "1990", "end": "1991"},  # hallucinated
            ],
            "skills": ["Python", "Kubernetes"],  # Kubernetes is not in the text
            "education": [{"institution": "NIT Trichy", "qualification": None, "graduation_year": 2019}],
        }
    )
    text = ("Asha Verma\nPrincipal Engineer\nAcme Corp\nJun 2021 - Aug 2024\nNIT Trichy\n2015 - 2019\n"
            "B.Tech Computer Science\nPython\n")
    res = compare_linkedin_text(sample_profile, text, source="pasted_text", llm=fake_llm)
    assert res.extracted["method"] == "llm"
    assert [p["company"] for p in res.extracted["positions"]] == ["Acme Corp"]  # hallucination dropped
    assert "Kubernetes" not in res.extracted["skills"]
    assert any("Job title at Acme Corp" in m and "Principal Engineer" in m for m in res.mismatches)
    assert not any("Graduation" in m for m in res.mismatches)
    assert "Asha Verma" in fake_llm.calls[0]["user"]
    assert "null" in fake_llm.calls[0]["system"]


def test_compare_llm_failure_falls_back_to_deterministic(sample_profile, fake_llm):
    res = compare_linkedin_text(sample_profile, _LI_TEXT, source="pasted_text", llm=fake_llm)  # empty queue
    assert res.extracted["method"] == "deterministic"
    assert "llm_error" in res.checks[0].evidence
    assert any("Graduation year" in m for m in res.mismatches)


def test_linkedin_pdf_to_text_roundtrip():
    import pymupdf

    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), "Asha Verma\nExperience\nAcme Corp")
    data = doc.tobytes()
    doc.close()
    text = linkedin_pdf_to_text(data)
    assert "Asha Verma" in text and "Acme Corp" in text


# =========================================================================== verify_candidate
def test_verify_candidate_no_links_everything_not_provided(settings, monkeypatch):
    def boom(*a, **k):
        raise AssertionError("browser must not be launched when there is nothing to open")

    monkeypatch.setattr(verifier, "launch_browser", boom)
    report = verify_candidate(CandidateProfile(name="No Links", projects=[CVProject(name="thing")]), settings)
    assert report.github.status == CheckStatus.NOT_PROVIDED
    assert report.linkedin.status == CheckStatus.NOT_PROVIDED
    assert report.project_urls == []
    assert report.all_checks() == []


@respx.mock
def test_verify_candidate_runs_all_checks_with_own_browser(server, settings, sample_profile):
    respx.get(f"{API}/users/ashaverma").mock(return_value=_user_ok())
    respx.get(f"{API}/users/ashaverma/repos").mock(
        return_value=httpx.Response(200, json=[_repo("invoice-parser"), _repo("task-tracker")])
    )
    profile = sample_profile.model_copy(
        update={
            "links": CandidateLinks(
                github="https://github.com/ashaverma",
                linkedin=f"{server}/redirect-authwall",
                project_urls=[f"{server}/working.html", f"{server}/status404"],
            ),
            "projects": [
                CVProject(name="invoice-parser", description="OCR-based invoice extraction service.",
                          url=f"{server}/working.html", technologies=["Python", "FastAPI"]),
                CVProject(name="task-tracker", description="Kanban app.", technologies=["React"]),
            ],
        }
    )
    # The module-scoped `browser` fixture already owns a sync Playwright in this thread, and
    # Playwright allows only one per thread, so run the own-browser path in a worker thread.
    with ThreadPoolExecutor(max_workers=1) as pool:
        report = pool.submit(
            verify_candidate, profile, settings, http_client=httpx.Client(), allow_hosts=LOCAL
        ).result(timeout=60)
    assert report.github.status == CheckStatus.VERIFIED
    assert [c.status for c in report.project_urls] == [CheckStatus.VERIFIED, CheckStatus.FAILED]
    assert report.linkedin.failure_reason == "login wall"
    kinds = [c.kind for c in report.all_checks()]
    assert kinds == ["github_profile", "github_repo", "github_repo", "project_url", "project_url", "linkedin"]


def test_verify_candidate_survives_check_crashes(settings, sample_profile, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("kaboom")

    monkeypatch.setattr(verifier, "check_github", boom)
    monkeypatch.setattr(verifier, "launch_browser", boom)
    report = verify_candidate(sample_profile, settings)
    assert report.github.status == CheckStatus.COULD_NOT_VERIFY
    assert "kaboom" in report.github.checks[0].error
    assert report.project_urls[0].status == CheckStatus.COULD_NOT_VERIFY
    assert report.linkedin.status == CheckStatus.COULD_NOT_VERIFY
    assert report.linkedin.checks[0].summary.startswith("LinkedIn check failed:")


# =========================================================================== extra safety
def test_subresource_redirect_to_internal_address_is_blocked(server, browser, settings, project):
    chk = check_project_url(f"{server}/subresource_redirect.html", settings, browser=browser,
                            project=project, allow_hosts=LOCAL)
    assert chk.status == CheckStatus.VERIFIED  # the page itself is fine
    assert any("169.254.169.254" in b for b in chk.evidence["blocked_requests"])
    assert "blocked" in chk.summary


def test_launch_browser_requests_sandbox_and_falls_back(settings, monkeypatch):
    import agents.verifier_browser as vb

    calls = []

    class FakeChromium:
        def launch(self, **kw):
            calls.append(kw)
            if kw["chromium_sandbox"]:
                raise RuntimeError("no sandbox here")
            return "browser"

    class FakePW:
        chromium = FakeChromium()
        stopped = False

        def stop(self):
            self.stopped = True

    class FakeCM:
        def start(self):
            return FakePW()

    monkeypatch.setattr(vb, "sync_playwright", lambda: FakeCM())
    pw, b = vb.launch_browser(settings)
    assert b == "browser"
    assert [c["chromium_sandbox"] for c in calls] == [True, False]
    assert all(c["headless"] is True for c in calls)
