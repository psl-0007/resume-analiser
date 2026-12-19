"""Headless-browser helpers shared by the project-URL and LinkedIn checks."""
from __future__ import annotations

import logging
import re
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable
from urllib.parse import urljoin, urlsplit

from playwright.sync_api import Error as PlaywrightError
from playwright.sync_api import TimeoutError as PlaywrightTimeout
from playwright.sync_api import sync_playwright

from agents.verifier_safety import (
    HostResolutionError,
    UnsafeURLError,
    validate_url,
)
from utils.config import Settings

logger = logging.getLogger(__name__)

_MAX_TEXT_CHARS = 200_000
_MAX_LOGGED_ERRORS = 10
_MAX_REDIRECTS = 10
_REDIRECT_CODES = (301, 302, 303, 307, 308)


@dataclass
class PageResult:
    requested_url: str
    final_url: str | None = None
    http_status: int | None = None
    title: str = ""
    text: str = ""
    page_errors: list[str] = field(default_factory=list)
    console_errors: list[str] = field(default_factory=list)
    blocked_requests: list[str] = field(default_factory=list)
    redirect_chain: list[str] = field(default_factory=list)
    screenshot_path: str | None = None
    # None when the page was opened; else timeout | dns | unsafe | blocked |
    # connection | tls | download | other
    error_kind: str | None = None
    error: str | None = None
    elapsed_s: float = 0.0

    @property
    def opened(self) -> bool:
        return self.error_kind is None


def launch_browser(settings: Settings):
    """Start Playwright + headless Chromium. Returns (playwright, browser).

    Tries the Chromium sandbox first and falls back (with a warning) when the
    environment does not support it. Caller must close both.
    """
    pw = sync_playwright().start()
    try:
        try:
            browser = pw.chromium.launch(headless=settings.headless, chromium_sandbox=True)
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Chromium sandbox unavailable (%s); launching without the sandbox", str(exc)[:200]
            )
            browser = pw.chromium.launch(headless=settings.headless, chromium_sandbox=False)
    except Exception:
        pw.stop()
        raise
    return pw, browser


def _classify_error(exc: Exception) -> tuple[str, str]:
    msg = str(exc).strip().splitlines()[0] if str(exc).strip() else exc.__class__.__name__
    if isinstance(exc, PlaywrightTimeout):
        return "timeout", msg
    if "ERR_TIMED_OUT" in msg or "ERR_CONNECTION_TIMED_OUT" in msg:
        return "timeout", msg
    if "ERR_NAME_NOT_RESOLVED" in msg or "ERR_NAME_RESOLUTION_FAILED" in msg:
        return "dns", msg
    if "ERR_BLOCKED_BY_CLIENT" in msg:
        return "blocked", msg
    if re.search(r"ERR_(CONNECTION|ADDRESS|NETWORK|INTERNET|EMPTY_RESPONSE|TUNNEL|PROXY)", msg):
        return "connection", msg
    if re.search(r"ERR_(CERT|SSL)", msg):
        return "tls", msg
    if "Download is starting" in msg:
        return "download", msg
    return "other", msg


def _safe_filename(url: str) -> str:
    host = urlsplit(url).hostname or "page"
    host = re.sub(r"[^A-Za-z0-9.-]", "_", host)[:60]
    return f"{host}-{uuid.uuid4().hex[:8]}.png"


def open_page(
    browser,
    url: str,
    settings: Settings,
    *,
    allow_hosts: Iterable[str] | None = None,
    screenshot: bool = True,
) -> PageResult:
    """Open `url` in a fresh isolated context and collect evidence. Never raises."""
    result = PageResult(requested_url=url)
    started = time.monotonic()
    timeout = settings.page_timeout_ms
    allow = list(allow_hosts or [])

    try:
        safe_url = validate_url(url, allow)
    except UnsafeURLError as exc:
        result.error_kind, result.error = "unsafe", str(exc)
        return result
    except HostResolutionError as exc:
        result.error_kind, result.error = "dns", str(exc)
        return result

    context = None
    try:
        context = browser.new_context(
            accept_downloads=False,
            service_workers="block",
            viewport={"width": 1280, "height": 800},
        )
        context.set_default_timeout(timeout)
        context.set_default_navigation_timeout(timeout)

        # host -> None (safe) | (abort_code, reason)
        host_cache: dict[str, tuple[str, str] | None] = {}
        pending: dict[str, str | None] = {"redirect": None}
        holder: dict[str, object] = {}

        def verdict_for(req_url: str) -> tuple[str, str] | None:
            host = (urlsplit(req_url).hostname or "").lower()
            if host not in host_cache:
                try:
                    validate_url(req_url, allow)
                    host_cache[host] = None
                except HostResolutionError as exc:
                    host_cache[host] = ("namenotresolved", str(exc))
                except UnsafeURLError as exc:
                    host_cache[host] = ("blockedbyclient", str(exc))
            return host_cache[host]

        def abort_for_fetch_error(route, exc: Exception) -> None:
            msg = str(exc)
            if isinstance(exc, PlaywrightTimeout):
                route.abort("timedout")
            elif "ENOTFOUND" in msg or "EAI_AGAIN" in msg:
                route.abort("namenotresolved")
            elif "ECONNREFUSED" in msg:
                route.abort("connectionrefused")
            else:
                route.abort("failed")

        def guard(route) -> None:
            """Validate every request and fetch it ourselves, one hop at a time.

            Chromium follows redirects internally WITHOUT calling this handler for the
            hops (also for route.continue_() and fulfilled 3xx responses), so an open
            redirect to http://169.254.169.254/ would bypass the SSRF guard. Therefore
            redirects are never left to the browser: sub-resource redirects are
            followed here (each hop validated); a main-frame document redirect is
            validated, the request aborted, and open_page() navigates to the target.
            """
            req_url = route.request.url
            try:
                scheme = urlsplit(req_url).scheme.lower()
                if scheme in ("data", "blob", "about"):
                    route.continue_()
                    return
                if scheme not in ("http", "https"):
                    raise UnsafeURLError(f"scheme '{scheme}' is not allowed")
                main_nav = (
                    route.request.is_navigation_request()
                    and route.request.frame.page is holder.get("page")
                    and route.request.frame.parent_frame is None
                )
                current = req_url
                for _hop in range(_MAX_REDIRECTS + 1):
                    verdict = verdict_for(current)
                    if verdict is not None:
                        code, reason = verdict
                        if code == "blockedbyclient":
                            result.blocked_requests.append(f"{current} ({reason})")
                        route.abort(code)
                        return
                    try:
                        response = (
                            route.fetch(max_redirects=0, timeout=timeout)
                            if current == req_url
                            else route.fetch(url=current, max_redirects=0, timeout=timeout)
                        )
                    except PlaywrightError as exc:
                        abort_for_fetch_error(route, exc)
                        return
                    location = response.headers.get("location")
                    if response.status not in _REDIRECT_CODES or not location:
                        route.fulfill(response=response)
                        return
                    nxt = urljoin(current, location)
                    if main_nav:
                        verdict = verdict_for(nxt) if urlsplit(nxt).scheme.lower() in ("http", "https") else (
                            "blockedbyclient", f"scheme '{urlsplit(nxt).scheme}' is not allowed")
                        if verdict is not None and verdict[0] == "blockedbyclient":
                            result.blocked_requests.append(f"{nxt} ({verdict[1]})")
                            route.abort("blockedbyclient")
                            return
                        pending["redirect"] = nxt
                        route.abort("aborted")
                        return
                    current = nxt
                    if urlsplit(current).scheme.lower() not in ("http", "https"):
                        result.blocked_requests.append(f"{current} (scheme not allowed)")
                        route.abort("blockedbyclient")
                        return
                result.blocked_requests.append(f"{req_url} (too many redirects)")
                route.abort("failed")
            except Exception as exc:  # noqa: BLE001
                result.blocked_requests.append(f"{req_url} ({exc})")
                try:
                    route.abort("blockedbyclient")
                except Exception:  # noqa: BLE001
                    pass

        context.route("**/*", guard)

        page = context.new_page()
        holder["page"] = page
        page.on("dialog", lambda d: d.dismiss())
        page.on(
            "pageerror",
            lambda e: result.page_errors.append(str(e)[:300])
            if len(result.page_errors) < _MAX_LOGGED_ERRORS
            else None,
        )
        page.on(
            "console",
            lambda m: result.console_errors.append(m.text[:300])
            if m.type == "error" and len(result.console_errors) < _MAX_LOGGED_ERRORS
            else None,
        )

        try:
            current = safe_url
            deadline = time.monotonic() + timeout / 1000
            for _ in range(_MAX_REDIRECTS + 1):
                pending["redirect"] = None
                remaining_ms = max(1, int((deadline - time.monotonic()) * 1000))
                try:
                    response = page.goto(current, wait_until="load", timeout=remaining_ms)
                    break
                except PlaywrightError:
                    if pending["redirect"]:
                        current = str(pending["redirect"])
                        result.redirect_chain.append(current)
                        result.page_errors.clear()
                        result.console_errors.clear()
                        continue
                    raise
            else:
                raise PlaywrightError("net::ERR_TOO_MANY_REDIRECTS")
            result.http_status = response.status if response is not None else None
            try:
                page.wait_for_load_state("networkidle", timeout=min(3000, timeout))
            except PlaywrightError:
                pass  # long-polling pages never go idle; that is fine
            result.final_url = page.url
            try:
                result.title = page.title() or ""
            except PlaywrightError:
                pass
            try:
                result.text = (page.inner_text("body", timeout=2000) or "")[:_MAX_TEXT_CHARS]
            except PlaywrightError:
                result.text = ""
            if screenshot:
                try:
                    out_dir = Path(settings.screenshot_dir)
                    out_dir.mkdir(parents=True, exist_ok=True)
                    path = out_dir / _safe_filename(result.final_url or safe_url)
                    page.screenshot(path=str(path), full_page=True, timeout=timeout)
                    result.screenshot_path = str(path)
                except Exception as exc:  # noqa: BLE001
                    logger.warning("screenshot failed for %s: %s", url, exc)
        except PlaywrightError as exc:
            result.error_kind, result.error = _classify_error(exc)
            if result.error_kind == "blocked" and not result.blocked_requests:
                result.error_kind = "other"
    except Exception as exc:  # noqa: BLE001 - browser crash etc.
        result.error_kind, result.error = _classify_error(exc)
    finally:
        if context is not None:
            try:
                context.close()
            except Exception:  # noqa: BLE001
                pass
        result.elapsed_s = round(time.monotonic() - started, 2)
    return result
