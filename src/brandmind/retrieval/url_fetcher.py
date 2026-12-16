"""SSRF-safe URL fetcher: blocks private/internal IPs, validates every redirect, limits size & time."""

from __future__ import annotations

import ipaddress
import socket
import time
from collections.abc import Callable
from urllib.parse import urljoin, urlparse

import httpx
from bs4 import BeautifulSoup


class UnsafeURLError(Exception):
    """Raised when a URL targets a disallowed scheme, private IP, or exceeds limits."""


ResolverFn = Callable[[str, int], list[tuple]]


def _is_disallowed_ip(ip_str: str) -> bool:
    ip = ipaddress.ip_address(ip_str)
    if (
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
    ):
        return True
    return isinstance(ip, ipaddress.IPv4Address) and ip in ipaddress.ip_network("100.64.0.0/10")


def validate_public_url(url: str, resolver: ResolverFn | None = None) -> str:
    """Validate URL scheme and ensure all resolved DNS IPs are public."""
    parsed = urlparse(url.strip())
    if parsed.scheme not in {"http", "https"}:
        raise UnsafeURLError(f"Unsupported URL scheme: {parsed.scheme!r}")
    if not parsed.hostname:
        raise UnsafeURLError("URL must contain a valid hostname")

    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    host = parsed.hostname

    # Direct IP literal check
    try:
        ipaddress.ip_address(host)
        is_literal = True
    except ValueError:
        is_literal = False

    if is_literal:
        if _is_disallowed_ip(host):
            raise UnsafeURLError(f"Blocked internal/private IP literal: {host}")
        return url

    resolve = resolver or socket.getaddrinfo
    try:
        infos = resolve(host, port)
    except socket.gaierror as exc:
        raise UnsafeURLError(f"DNS resolution failed for {host}: {exc}") from exc

    if not infos:
        raise UnsafeURLError(f"No DNS records found for {host}")

    for info in infos:
        ip_str = info[4][0]
        if _is_disallowed_ip(ip_str):
            raise UnsafeURLError(f"Blocked private/internal IP {ip_str} for host {host}")

    return url


def _extract_readable_text(raw_bytes: bytes, content_type: str) -> str:
    text = raw_bytes.decode("utf-8", errors="replace")
    if "html" in content_type.lower():
        soup = BeautifulSoup(text, "html.parser")
        for tag in soup(["script", "style", "noscript"]):
            tag.decompose()
        return "\n".join(line.strip() for line in soup.get_text("\n").splitlines() if line.strip())
    return text.strip()


async def fetch_url_safely(
    url: str,
    *,
    timeout_seconds: float = 10.0,
    max_bytes: int = 2 * 1024 * 1024,
    max_redirects: int = 5,
    transport: httpx.AsyncBaseTransport | None = None,
    resolver: ResolverFn | None = None,
) -> tuple[str, str]:
    """Fetch a URL safely, validating every redirect hop and enforcing size & timeout caps.

    Returns (final_url, extracted_text).
    """
    current_url = validate_public_url(url, resolver=resolver)
    deadline = time.monotonic() + timeout_seconds

    async with httpx.AsyncClient(follow_redirects=False, transport=transport) as client:
        for _ in range(max_redirects + 1):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise UnsafeURLError("URL fetch timed out")

            async with client.stream("GET", current_url, timeout=remaining) as resp:
                if resp.status_code in {301, 302, 303, 307, 308}:
                    location = resp.headers.get("location")
                    if not location:
                        raise UnsafeURLError("Redirect response missing Location header")
                    next_url = urljoin(current_url, location)
                    current_url = validate_public_url(next_url, resolver=resolver)
                    continue

                resp.raise_for_status()
                content_length = resp.headers.get("content-length")
                if content_length and int(content_length) > max_bytes:
                    raise UnsafeURLError(f"Response exceeds max size limit ({max_bytes} bytes)")

                chunks: list[bytes] = []
                total = 0
                async for part in resp.aiter_bytes():
                    if time.monotonic() > deadline:
                        raise UnsafeURLError("URL fetch timed out while streaming body")
                    total += len(part)
                    if total > max_bytes:
                        raise UnsafeURLError(f"Response exceeded max size limit ({max_bytes} bytes)")
                    chunks.append(part)

                raw = b"".join(chunks)
                ctype = resp.headers.get("content-type", "text/plain")
                return current_url, _extract_readable_text(raw, ctype)

    raise UnsafeURLError(f"Exceeded maximum redirects ({max_redirects})")
