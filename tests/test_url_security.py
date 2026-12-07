from __future__ import annotations

import io
import sys
from types import SimpleNamespace

import pytest
import requests
from urllib3.response import HTTPResponse

from src.backend.rag.document_loader import PdfAwareLoader, default_loader_factory
from src.backend.web_search import playwright_loader as playwright_module
from src.backend.web_search.content_fetcher import _policy_http_loader_factory
from src.backend.web_search.fetch_policy import FetchPolicy
from src.backend.web_search.pdf_loader import PdfPageLoader
from src.backend.web_search.playwright_loader import PlaywrightPageLoader
from src.utils.url_security import (
    PublicHttpSession,
    UnsafeUrlError,
    validate_proxy_url,
    validate_public_http_url,
)


def public_resolver(host: str, port: int) -> tuple[str]:
    return ("93.184.216.34",)


@pytest.mark.parametrize(
    "url",
    [
        "http://127.0.0.1/admin",
        "http://10.0.0.4/internal",
        "http://169.254.169.254/latest/meta-data",
        "http://[::1]/admin",
        "https://metadata.google.internal/computeMetadata/v1/",
        "https://internal.example.local/",
    ],
)
def test_non_public_destinations_are_rejected(url: str) -> None:
    with pytest.raises(UnsafeUrlError):
        validate_public_http_url(url, resolver=public_resolver)


def test_public_destination_and_redirects_are_validated() -> None:
    validate_public_http_url("https://example.com/article", resolver=public_resolver)
    with pytest.raises(UnsafeUrlError):
        validate_public_http_url(
            "https://public.example/private",
            resolver=lambda _host, _port: ("192.168.1.8",),
        )


def test_credentials_are_rejected_without_echoing_the_secret() -> None:
    with pytest.raises(UnsafeUrlError) as error:
        validate_public_http_url("https://user:secret@example.com/", resolver=public_resolver)
    assert "secret" not in str(error.value)


def _response(
    url: str,
    status: int,
    location: str | None = None,
    peer: str = "93.184.216.34",
) -> requests.Response:
    response = requests.Response()
    response.status_code = status
    response.url = url
    response._content = b""
    response._content_consumed = True
    connection = SimpleNamespace(sock=SimpleNamespace(getpeername=lambda: (peer, 443)))
    response.raw = HTTPResponse(
        body=io.BytesIO(b""),
        status=status,
        headers=response.headers,
        connection=connection,
    )
    response.request = requests.Request("GET", url).prepare()
    if location is not None:
        response.headers["location"] = location
    return response


def test_session_blocks_a_public_to_private_redirect(monkeypatch) -> None:
    parent_calls: list[str] = []

    def fake_send(self, request, **kwargs):
        parent_calls.append(request.url)
        if len(parent_calls) == 1:
            return _response(request.url, 302, "http://127.0.0.1/private")
        return _response(request.url, 200)

    # Patch the transport adapter, not Session.send itself, so Requests still
    # executes its real redirect machinery around the fake network responses.
    monkeypatch.setattr(requests.adapters.HTTPAdapter, "send", fake_send)
    session = PublicHttpSession(resolver=public_resolver)

    with pytest.raises(UnsafeUrlError):
        session.get("https://example.com/start")

    assert parent_calls == ["https://example.com/start"]


def test_connected_peer_must_match_the_approved_dns_answer(monkeypatch) -> None:
    def fake_send(self, request, **kwargs):
        return _response(request.url, 200, peer="192.168.1.8")

    monkeypatch.setattr(requests.adapters.HTTPAdapter, "send", fake_send)
    session = PublicHttpSession(resolver=public_resolver)

    with pytest.raises(UnsafeUrlError, match="peer"):
        session.get("https://example.com/start")


def test_connected_peer_accepts_a_refreshed_public_cdn_answer(monkeypatch) -> None:
    lookups = 0

    def rotating_resolver(_host: str, _port: int) -> tuple[str, ...]:
        nonlocal lookups
        lookups += 1
        if lookups == 1:
            return ("93.184.216.34",)
        return ("93.184.216.34", "8.8.8.8")

    def fake_send(self, request, **kwargs):
        return _response(request.url, 200, peer="8.8.8.8")

    monkeypatch.setattr(requests.adapters.HTTPAdapter, "send", fake_send)
    session = PublicHttpSession(resolver=rotating_resolver)

    response = session.get("https://example.com/start")

    assert response.status_code == 200
    assert lookups >= 2


def test_same_session_keeps_an_approved_peer_across_dns_rotation(monkeypatch) -> None:
    answers = iter(
        [
            ("93.184.216.34",),
            ("8.8.8.8",),
        ]
    )

    def fake_send(self, request, **kwargs):
        return _response(request.url, 200, peer="93.184.216.34")

    monkeypatch.setattr(requests.adapters.HTTPAdapter, "send", fake_send)
    session = PublicHttpSession(resolver=lambda _host, _port: next(answers))

    assert session.get("https://example.com/first").status_code == 200
    assert session.get("https://example.com/second").status_code == 200


def test_https_peer_mismatch_requires_a_certificate_for_the_request_host(monkeypatch) -> None:
    def fake_send(self, request, **kwargs):
        response = _response(request.url, 200, peer="8.8.8.8")
        response.raw._connection.sock = SimpleNamespace(
            getpeername=lambda: ("8.8.8.8", 443),
            getpeercert=lambda: {"subjectAltName": (("DNS", "example.com"),)},
        )
        return response

    monkeypatch.setattr(requests.adapters.HTTPAdapter, "send", fake_send)

    response = PublicHttpSession(resolver=public_resolver).get("https://example.com/start")

    assert response.status_code == 200
    with pytest.raises(UnsafeUrlError, match="peer"):
        PublicHttpSession(resolver=public_resolver).get(
            "https://example.com/start",
            verify=False,
        )


def test_https_peer_mismatch_rejects_a_certificate_for_another_host(monkeypatch) -> None:
    def fake_send(self, request, **kwargs):
        response = _response(request.url, 200, peer="8.8.8.8")
        response.raw._connection.sock = SimpleNamespace(
            getpeername=lambda: ("8.8.8.8", 443),
            getpeercert=lambda: {"subjectAltName": (("DNS", "other.example"),)},
        )
        return response

    monkeypatch.setattr(requests.adapters.HTTPAdapter, "send", fake_send)

    with pytest.raises(UnsafeUrlError, match="peer"):
        PublicHttpSession(resolver=public_resolver).get("https://example.com/start")


def test_refreshed_dns_answer_cannot_authorize_a_private_peer(monkeypatch) -> None:
    def fake_send(self, request, **kwargs):
        return _response(request.url, 200, peer="192.168.1.8")

    monkeypatch.setattr(requests.adapters.HTTPAdapter, "send", fake_send)
    session = PublicHttpSession(resolver=public_resolver)

    with pytest.raises(UnsafeUrlError, match="peer"):
        session.get("https://example.com/start")


def test_connected_peer_uses_the_active_urllib3_response_socket(monkeypatch) -> None:
    def fake_send(self, request, **kwargs):
        response = _response(request.url, 200)
        # With preload_content=False, the connection's public sock attribute can
        # be empty while the active HTTPResponse retains the real SSLSocket.
        response.raw._connection.sock = None
        response.raw._fp = SimpleNamespace(
            fp=SimpleNamespace(
                raw=SimpleNamespace(
                    _sock=SimpleNamespace(
                        getpeername=lambda: ("93.184.216.34", 443),
                    )
                )
            )
        )
        return response

    monkeypatch.setattr(requests.adapters.HTTPAdapter, "send", fake_send)
    session = PublicHttpSession(resolver=public_resolver)

    response = session.get("https://example.com/start")

    assert response.status_code == 200


def test_explicit_proxy_is_scoped_to_page_requests(monkeypatch) -> None:
    captured = {}
    proxy_url = "http://user:proxy-secret@127.0.0.1:7890"

    def fake_send(self, request, **kwargs):
        captured.update(kwargs)
        return _response(request.url, 200, peer="127.0.0.1")

    monkeypatch.setattr(requests.adapters.HTTPAdapter, "send", fake_send)
    session = PublicHttpSession(
        resolver=public_resolver,
        proxy_url=proxy_url,
        proxy_resolver=lambda _host, _port: ("127.0.0.1",),
    )

    response = session.get("https://example.com/start")

    assert response.status_code == 200
    assert captured["proxies"] == {"http": proxy_url, "https": proxy_url}


def test_proxy_peer_mismatch_does_not_echo_credentials(monkeypatch) -> None:
    proxy_url = "http://user:proxy-secret@127.0.0.1:7890"

    def fake_send(self, request, **kwargs):
        return _response(request.url, 200, peer="93.184.216.34")

    monkeypatch.setattr(requests.adapters.HTTPAdapter, "send", fake_send)
    session = PublicHttpSession(
        resolver=public_resolver,
        proxy_url=proxy_url,
        proxy_resolver=lambda _host, _port: ("127.0.0.1",),
    )

    with pytest.raises(UnsafeUrlError, match="proxy") as error:
        session.get("https://example.com/start")
    assert "proxy-secret" not in str(error.value)


def test_proxy_transport_error_is_sanitized(monkeypatch) -> None:
    def fake_send(self, request, **kwargs):
        raise requests.exceptions.ConnectionError(
            "failed proxy connection to http://user:proxy-secret@127.0.0.1:7890"
        )

    monkeypatch.setattr(requests.adapters.HTTPAdapter, "send", fake_send)
    session = PublicHttpSession(
        resolver=public_resolver,
        proxy_url="http://user:proxy-secret@127.0.0.1:7890",
    )

    with pytest.raises(requests.exceptions.ProxyError) as error:
        session.get("https://example.com/start")
    assert "proxy-secret" not in str(error.value)


def test_proxy_browser_launch_error_is_sanitized(monkeypatch) -> None:
    class FakePlaywrightContext:
        def __enter__(self):
            def launch(**_kwargs):
                raise RuntimeError("proxy auth failed for user:proxy-secret@127.0.0.1")

            return SimpleNamespace(chromium=SimpleNamespace(launch=launch))

        def __exit__(self, *_args):
            return None

    monkeypatch.setitem(
        sys.modules,
        "playwright.sync_api",
        SimpleNamespace(sync_playwright=lambda: FakePlaywrightContext()),
    )
    monkeypatch.setattr(playwright_module, "validate_public_http_url", lambda _url: None)

    with pytest.raises(Exception) as error:
        PlaywrightPageLoader(
            "https://example.com/article",
            2,
            proxy_url="http://user:proxy-secret@127.0.0.1:7890",
        ).load()

    assert "proxy-secret" not in str(error.value)


@pytest.mark.parametrize(
    "url",
    ["file:///tmp/proxy", "http://proxy.example/path", "http://proxy.example/?x=1"],
)
def test_invalid_proxy_urls_are_rejected(url) -> None:
    with pytest.raises(UnsafeUrlError):
        validate_proxy_url(url)


def test_http_pdf_and_browser_loaders_reject_loopback_before_io() -> None:
    with pytest.raises(UnsafeUrlError):
        PdfAwareLoader("http://127.0.0.1/private", 1).load()
    with pytest.raises(UnsafeUrlError):
        PdfPageLoader("http://127.0.0.1/private.pdf", 1).load()
    with pytest.raises(UnsafeUrlError):
        PlaywrightPageLoader("http://127.0.0.1/private", 1).load()


def test_browser_waits_for_dom_instead_of_every_page_resource(monkeypatch) -> None:
    calls: dict[str, object] = {}

    class FakePlaywrightTimeout(Exception):
        pass

    class FakePage:
        def route(self, *_args):
            return None

        def goto(self, url, **kwargs):
            calls["goto"] = (url, kwargs)
            return SimpleNamespace(status=200)

        def wait_for_load_state(self, state, **kwargs):
            calls["idle"] = (state, kwargs)

        def title(self):
            return "Example"

        def content(self):
            return "<html><body>Readable page body</body></html>"

    class FakeBrowser:
        def new_page(self):
            return FakePage()

        def close(self):
            calls["closed"] = True

    class FakePlaywrightContext:
        def __enter__(self):
            def launch(**kwargs):
                calls["launch"] = kwargs
                return FakeBrowser()

            return SimpleNamespace(chromium=SimpleNamespace(launch=launch))

        def __exit__(self, *_args):
            return None

    monkeypatch.setitem(
        sys.modules,
        "playwright.sync_api",
        SimpleNamespace(
            TimeoutError=FakePlaywrightTimeout,
            sync_playwright=lambda: FakePlaywrightContext(),
        ),
    )
    monkeypatch.setattr(playwright_module, "validate_public_http_url", lambda _url: None)

    documents = PlaywrightPageLoader(
        "https://example.com/article",
        9,
        proxy_url="http://user:p%40ss@127.0.0.1:7890",
    ).load()

    assert calls["launch"] == {
        "headless": True,
        "proxy": {
            "server": "http://127.0.0.1:7890",
            "username": "user",
            "password": "p@ss",
        },
    }
    assert "p%40ss" not in calls["launch"]["proxy"]["server"]
    assert "p@ss" not in calls["launch"]["proxy"]["server"]
    assert calls["goto"] == (
        "https://example.com/article",
        {"wait_until": "domcontentloaded", "timeout": 9000},
    )
    assert calls["idle"] == ("networkidle", {"timeout": 1500})
    assert calls["closed"] is True
    assert documents[0].metadata["title"] == "Example"


def test_custom_header_loader_also_uses_the_public_session() -> None:
    url = "http://127.0.0.1/private"
    factory = _policy_http_loader_factory(
        {url: FetchPolicy(request_headers={"X-Test": "1"})},
        default_loader_factory,
    )
    with pytest.raises(UnsafeUrlError):
        factory(url, 1).load()
