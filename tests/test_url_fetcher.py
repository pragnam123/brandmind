"""Tests for SSRF-safe URL fetcher: private IP blocking, redirect validation, size & time limits."""

import socket

import httpx
import pytest

from brandmind.retrieval.url_fetcher import UnsafeURLError, fetch_url_safely, validate_public_url


def _public_resolver(host: str, port: int):
    if host == "internal.corp":
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("10.0.0.5", port))]
    return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", port))]


def test_blocks_private_and_internal_ips_and_schemes() -> None:
    for bad in [
        "http://127.0.0.1/admin",
        "http://10.0.0.1/secret",
        "http://172.16.0.10/meta",
        "http://192.168.1.1/router",
        "http://169.254.169.254/latest/meta-data",
        "http://[::1]/local",
        "file:///etc/passwd",
        "http://internal.corp/secret",
    ]:
        with pytest.raises(UnsafeURLError):
            validate_public_url(bad, resolver=_public_resolver)


@pytest.mark.asyncio
async def test_rechecks_every_redirect_and_blocks_internal_hop() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if str(request.url) == "https://public.example/start":
            return httpx.Response(302, headers={"Location": "http://127.0.0.1:8080/internal"})
        return httpx.Response(200, text="should never reach")

    transport = httpx.MockTransport(handler)
    with pytest.raises(UnsafeURLError, match="Blocked"):
        await fetch_url_safely("https://public.example/start", transport=transport, resolver=_public_resolver)


@pytest.mark.asyncio
async def test_enforces_max_size_limit_and_extracts_html() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if str(request.url) == "https://public.example/big":
            return httpx.Response(200, content=b"x" * 5000, headers={"content-type": "text/plain"})
        return httpx.Response(
            200,
            text="<html><body><h1>Brand Guide</h1><script>evil()</script><p>Warm tone.</p></body></html>",
            headers={"content-type": "text/html"},
        )

    transport = httpx.MockTransport(handler)
    with pytest.raises(UnsafeURLError, match="max size"):
        await fetch_url_safely(
            "https://public.example/big",
            max_bytes=1024,
            transport=transport,
            resolver=_public_resolver,
        )

    final_url, text = await fetch_url_safely(
        "https://public.example/guide",
        max_bytes=10000,
        transport=transport,
        resolver=_public_resolver,
    )
    assert final_url == "https://public.example/guide"
    assert "Brand Guide" in text
    assert "evil()" not in text
