"""SSRF guard for candidate-supplied URLs (candidate URLs are untrusted).

Only http/https URLs without embedded credentials are accepted, and every
hostname is resolved; if any resolved address is private, loopback,
link-local, multicast, reserved or otherwise non-public the URL is refused.

The guard can be bypassed ONLY for explicitly allow-listed hostnames, either
through the ``allow_hosts`` parameter (used by tests for local fixtures) or the
``VERIFIER_ALLOW_HOSTS`` environment variable (comma separated hostnames).
"""
from __future__ import annotations

import ipaddress
import os
import re
import socket
from typing import Iterable
from urllib.parse import urlsplit

ALLOW_HOSTS_ENV = "VERIFIER_ALLOW_HOSTS"
_SCHEME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9+.\-]*:(?!\d)")


class UnsafeURLError(ValueError):
    """The URL must not be opened (bad scheme, credentials, non-public address)."""


class HostResolutionError(ValueError):
    """The hostname could not be resolved (DNS failure)."""


def normalize_url(url: str) -> str:
    """Trim, and add https:// to scheme-less values such as 'example.com/app'."""
    url = (url or "").strip()
    if url and "://" not in url and not _SCHEME_RE.match(url):
        url = "https://" + url.lstrip("/")
    return url


def allowed_hosts(allow_hosts: Iterable[str] | None = None) -> frozenset[str]:
    hosts = {h.strip().lower().rstrip(".") for h in (allow_hosts or []) if h and h.strip()}
    env = os.environ.get(ALLOW_HOSTS_ENV, "")
    hosts.update(h.strip().lower().rstrip(".") for h in env.split(",") if h.strip())
    return frozenset(hosts)


def _blocked_reason(ip: ipaddress._BaseAddress) -> str | None:
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    if ip.is_loopback:
        return "loopback"
    if ip.is_link_local:
        return "link-local"
    if ip.is_multicast:
        return "multicast"
    if ip.is_unspecified:
        return "unspecified"
    if ip.is_private:
        return "private"
    if ip.is_reserved:
        return "reserved"
    if not ip.is_global:
        return "non-public"
    return None


def validate_url(url: str, allow_hosts: Iterable[str] | None = None) -> str:
    """Return the normalised URL if it is safe to open.

    Raises UnsafeURLError (refused) or HostResolutionError (DNS failure).
    """
    url = normalize_url(url)
    if not url:
        raise UnsafeURLError("empty URL")
    try:
        parts = urlsplit(url)
        host = parts.hostname
        parts.port  # noqa: B018 - raises ValueError for an invalid port
    except ValueError as exc:
        raise UnsafeURLError(f"malformed URL ({exc})") from exc
    if parts.scheme.lower() not in ("http", "https"):
        raise UnsafeURLError(f"scheme '{parts.scheme or '?'}' is not allowed (only http/https)")
    if parts.username or parts.password:
        raise UnsafeURLError("URLs with embedded credentials are not allowed")
    if not host:
        raise UnsafeURLError("URL has no hostname")
    host_l = host.lower().rstrip(".")
    if host_l in allowed_hosts(allow_hosts):
        return url
    try:
        infos = socket.getaddrinfo(host, None, type=socket.SOCK_STREAM)
    except socket.gaierror as exc:
        raise HostResolutionError(f"hostname '{host}' could not be resolved ({exc})") from exc
    except UnicodeError as exc:
        raise UnsafeURLError(f"invalid hostname '{host}'") from exc
    if not infos:
        raise HostResolutionError(f"hostname '{host}' could not be resolved")
    for info in infos:
        addr = info[4][0].split("%")[0]
        try:
            ip = ipaddress.ip_address(addr)
        except ValueError:
            raise UnsafeURLError(f"'{host}' resolved to an unparseable address '{addr}'")
        reason = _blocked_reason(ip)
        if reason:
            raise UnsafeURLError(
                f"'{host}' resolves to a {reason} address ({addr}); refusing to open internal addresses"
            )
    return url
