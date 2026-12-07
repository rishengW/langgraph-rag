"""Public-destination validation shared by every web-content loader.

Only globally routable HTTP(S) destinations are accepted. Validation runs before
each requests-based send, including every redirect, so a public URL cannot
redirect a loader to loopback, private networks, or cloud metadata endpoints.
"""

from __future__ import annotations

import ipaddress
import socket
from collections.abc import Callable, Sequence
from typing import Any
from urllib.parse import unquote, urlsplit, urlunsplit

import requests
from urllib3.response import HTTPResponse
from urllib3.util.ssl_match_hostname import CertificateError, match_hostname

MAX_URL_CHARS = 2048
MAX_REDIRECTS = 5
Resolver = Callable[[str, int], Sequence[str]]
_BLOCKED_HOSTS = frozenset(
    {
        "localhost",
        "localhost.localdomain",
        "metadata",
        "metadata.google.internal",
        "metadata.azure.internal",
        "instance-data.ec2.internal",
    }
)
_BLOCKED_HOST_SUFFIXES = (".localhost", ".local", ".internal")


class UnsafeUrlError(ValueError):
    """Raised when a URL is outside the public HTTP(S) destination policy."""


class ProxyRequestError(requests.exceptions.ProxyError):
    """Sanitized proxy failure; the cause may contain proxy credentials."""


def _default_resolver(host: str, port: int) -> Sequence[str]:
    records = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    return tuple(dict.fromkeys(record[4][0] for record in records))


def validate_public_http_url(url: str, *, resolver: Resolver | None = None) -> None:
    """Reject non-HTTP(S), credential-bearing, or non-public destination URLs.

    The error intentionally excludes the input URL because it may contain
    credentials. DNS answers are checked on every call; redirecting requests are
    validated again by :class:`PublicHttpSession`.
    """

    _validated_destination_addresses(url, resolver=resolver)


def _validated_destination_addresses(
    url: str, *, resolver: Resolver | None = None
) -> tuple[str, ...]:
    if (
        not isinstance(url, str)
        or not 1 <= len(url) <= MAX_URL_CHARS
        or "\\" in url
        or any(ord(character) < 33 or ord(character) == 127 for character in url)
    ):
        raise UnsafeUrlError("URL is not allowed by the public fetch policy")
    try:
        parsed = urlsplit(url)
        port = parsed.port or (443 if parsed.scheme.lower() == "https" else 80)
    except ValueError:
        raise UnsafeUrlError("URL is not allowed by the public fetch policy") from None
    if parsed.scheme.lower() not in {"http", "https"} or not parsed.hostname:
        raise UnsafeUrlError("URL must use HTTP(S) and include a host")
    if parsed.username is not None or parsed.password is not None:
        raise UnsafeUrlError("URL credentials are not allowed")
    if not 1 <= port <= 65_535:
        raise UnsafeUrlError("URL port is invalid")

    raw_host = parsed.hostname.rstrip(".").casefold()
    if not raw_host or "%" in raw_host:
        raise UnsafeUrlError("URL host is invalid")
    try:
        literal = ipaddress.ip_address(raw_host)
    except ValueError:
        literal = None
    if literal is not None:
        return (_require_global_address(literal),)

    if raw_host in _BLOCKED_HOSTS or raw_host.endswith(_BLOCKED_HOST_SUFFIXES):
        raise UnsafeUrlError("URL host is not allowed by the public fetch policy")
    try:
        host = raw_host.encode("idna").decode("ascii")
    except UnicodeError:
        raise UnsafeUrlError("URL host is invalid") from None
    try:
        addresses = (resolver or _default_resolver)(host, port)
    except (OSError, UnicodeError):
        raise UnsafeUrlError("URL host could not be resolved safely") from None
    if not addresses:
        raise UnsafeUrlError("URL host did not resolve")
    normalized: list[str] = []
    for raw_address in addresses:
        try:
            address = ipaddress.ip_address(raw_address)
        except ValueError:
            raise UnsafeUrlError("URL host resolved to an invalid address") from None
        value = _require_global_address(address)
        if value not in normalized:
            normalized.append(value)
    return tuple(normalized)


def _require_global_address(address: ipaddress.IPv4Address | ipaddress.IPv6Address) -> str:
    mapped = address.ipv4_mapped if isinstance(address, ipaddress.IPv6Address) else None
    if mapped is not None:
        address = mapped
    if not address.is_global:
        raise UnsafeUrlError("URL resolves to a non-public address")
    return str(address)


def _destination_key(url: str) -> tuple[str, str, int]:
    """Identify the exact network authority after URL validation succeeds."""

    parsed = urlsplit(url)
    port = parsed.port or (443 if parsed.scheme.lower() == "https" else 80)
    return parsed.scheme.lower(), (parsed.hostname or "").rstrip(".").casefold(), port


def validate_proxy_url(url: str) -> str:
    """Validate one administrator-supplied HTTP(S) proxy without echoing secrets."""

    if not url:
        return ""
    try:
        parsed = urlsplit(url)
        port = parsed.port or (443 if parsed.scheme.lower() == "https" else 80)
    except (TypeError, ValueError):
        raise UnsafeUrlError("Configured proxy URL is invalid") from None
    if (
        len(url) > MAX_URL_CHARS
        or parsed.scheme.lower() not in {"http", "https"}
        or not parsed.hostname
        or parsed.path not in {"", "/"}
        or parsed.query
        or parsed.fragment
        or not 1 <= port <= 65_535
        or any(ord(character) < 33 or ord(character) == 127 for character in url)
    ):
        raise UnsafeUrlError("Configured proxy URL is invalid")
    return url


def _proxy_addresses(proxy_url: str, *, resolver: Resolver | None = None) -> tuple[str, ...]:
    """Resolve the trusted proxy itself; private loopback proxies are allowed."""

    parsed = urlsplit(proxy_url)
    host = (parsed.hostname or "").rstrip(".").casefold()
    port = parsed.port or (443 if parsed.scheme.lower() == "https" else 80)
    try:
        literal = ipaddress.ip_address(host)
    except ValueError:
        literal = None
    if literal is not None:
        mapped = literal.ipv4_mapped if isinstance(literal, ipaddress.IPv6Address) else None
        return (str(mapped or literal),)
    try:
        addresses = (resolver or _default_resolver)(host, port)
        normalized = tuple(
            dict.fromkeys(str(ipaddress.ip_address(address)) for address in addresses)
        )
    except (OSError, UnicodeError, ValueError):
        raise UnsafeUrlError("Configured proxy could not be resolved safely") from None
    if not normalized:
        raise UnsafeUrlError("Configured proxy could not be resolved safely")
    return normalized


def playwright_proxy_settings(proxy_url: str) -> dict[str, str]:
    """Convert a validated proxy URL into Playwright's credential-separated form."""

    parsed = urlsplit(validate_proxy_url(proxy_url))
    host = parsed.hostname or ""
    if ":" in host and not host.startswith("["):
        host = f"[{host}]"
    port = parsed.port or (443 if parsed.scheme.lower() == "https" else 80)
    settings = {"server": urlunsplit((parsed.scheme, f"{host}:{port}", parsed.path, "", ""))}
    if parsed.username is not None:
        settings["username"] = unquote(parsed.username)
    if parsed.password is not None:
        settings["password"] = unquote(parsed.password)
    return settings


class PublicHttpSession(requests.Session):
    """Requests session that validates every initial and redirected request."""

    def __init__(
        self,
        *,
        resolver: Resolver | None = None,
        proxy_url: str = "",
        proxy_resolver: Resolver | None = None,
    ) -> None:
        super().__init__()
        self.max_redirects = MAX_REDIRECTS
        self.trust_env = False
        self._public_url_resolver = resolver
        self._proxy_url = validate_proxy_url(proxy_url)
        self._proxy_resolver = proxy_resolver
        if self._proxy_url:
            self.proxies.update({"http": self._proxy_url, "https": self._proxy_url})
        self._approved_destination_addresses: dict[tuple[str, str, int], tuple[str, ...]] = {}

    def send(self, request: requests.PreparedRequest, **kwargs: Any) -> requests.Response:
        fresh_addresses = _validated_destination_addresses(
            request.url or "", resolver=self._public_url_resolver
        )
        destination = _destination_key(request.url or "")
        previous = self._approved_destination_addresses.get(destination, ())
        # A keep-alive connection may legitimately use a peer that disappeared
        # from the latest DNS round-robin answer. Retain only addresses already
        # approved for this exact scheme/host/port in this short-lived session;
        # every fresh answer still goes through the public-address policy.
        addresses = tuple(dict.fromkeys((*previous, *fresh_addresses)))
        # Keep the connection alive long enough to inspect its actual peer. A
        # normal requests call preloads the body before returning, which would
        # otherwise release the socket before this check can run.
        stream = bool(kwargs.get("stream", False))
        kwargs["stream"] = True
        try:
            response = super().send(request, **kwargs)
        except Exception as exc:
            if self._proxy_url:
                raise ProxyRequestError(
                    f"Configured proxy request failed ({type(exc).__name__})"
                ) from None
            raise
        try:
            if self._proxy_url:
                _validate_proxy_connection_peer(
                    response,
                    self._proxy_url,
                    resolver=self._proxy_resolver,
                )
            else:
                _validate_connection_peer(
                    response,
                    addresses,
                    refresh_allowed=lambda: tuple(
                        dict.fromkeys(
                            (
                                *addresses,
                                *_validated_destination_addresses(
                                    request.url or "", resolver=self._public_url_resolver
                                ),
                            )
                        )
                    ),
                    allow_tls_hostname_fallback=bool(kwargs.get("verify", self.verify)),
                )
            if not stream:
                _ = response.content
            if len(self._approved_destination_addresses) >= 32:
                self._approved_destination_addresses.pop(
                    next(iter(self._approved_destination_addresses))
                )
            self._approved_destination_addresses[destination] = addresses
            return response
        except Exception as exc:
            response.close()
            if isinstance(exc, UnsafeUrlError):
                raise
            if self._proxy_url:
                raise ProxyRequestError(
                    f"Configured proxy request failed ({type(exc).__name__})"
                ) from None
            raise


def _validate_proxy_connection_peer(
    response: requests.Response,
    proxy_url: str,
    *,
    resolver: Resolver | None = None,
) -> None:
    """Require the socket peer to be the explicitly configured proxy."""

    raw = getattr(response, "raw", None)
    if not isinstance(raw, HTTPResponse):
        return
    sock = _response_socket(raw)
    if sock is None:
        raise UnsafeUrlError("Could not verify the configured proxy peer")
    try:
        peer = str(ipaddress.ip_address(sock.getpeername()[0]))
        allowed = _proxy_addresses(proxy_url, resolver=resolver)
        if peer not in allowed and peer not in _proxy_addresses(proxy_url, resolver=resolver):
            raise UnsafeUrlError("Connected peer is not the configured proxy")
    except (OSError, ValueError, IndexError, TypeError):
        raise UnsafeUrlError("Could not verify the configured proxy peer") from None


def _validate_connection_peer(
    response: requests.Response,
    allowed: tuple[str, ...],
    *,
    refresh_allowed: Callable[[], tuple[str, ...]] | None = None,
    allow_tls_hostname_fallback: bool = False,
) -> None:
    """Bind the socket to approved public DNS answers or a verified TLS peer.

    DNS answers can rotate between policy and transport lookups. Refresh once;
    if the peer is still absent, an HTTPS connection is acceptable only when
    certificate verification was enabled and its certificate matches the new
    request host. Plain HTTP, disabled verification, private addresses, and
    unavailable or invalid certificate chains continue to fail closed.
    """

    raw = getattr(response, "raw", None)
    if not isinstance(raw, HTTPResponse):
        # Test adapters and non-urllib3 transports do not expose a socket. Real
        # production HTTP responses use urllib3 and take the strict path below.
        return
    sock = _response_socket(raw)
    if sock is None:
        raise UnsafeUrlError("Could not verify the connected HTTP peer")
    try:
        peer = sock.getpeername()[0]
        address = str(ipaddress.ip_address(peer))
    except (OSError, ValueError, IndexError, TypeError):
        raise UnsafeUrlError("Could not verify the connected HTTP peer") from None
    if address not in allowed:
        refreshed = refresh_allowed() if refresh_allowed is not None else ()
        if address not in refreshed and not (
            allow_tls_hostname_fallback and _verified_tls_peer_matches(response, address)
        ):
            raise UnsafeUrlError("Connected HTTP peer was not approved by DNS policy")


def _verified_tls_peer_matches(response: requests.Response, peer: str) -> bool:
    """Verify that a public HTTPS peer's certificate covers the request host."""

    request = getattr(response, "request", None)
    parsed = urlsplit(getattr(request, "url", "") or "")
    host = (parsed.hostname or "").rstrip(".")
    if parsed.scheme.lower() != "https" or not host:
        return False
    try:
        _require_global_address(ipaddress.ip_address(peer))
        raw = getattr(response, "raw", None)
        sock = _response_socket(raw) if isinstance(raw, HTTPResponse) else None
        get_certificate = getattr(sock, "getpeercert", None)
        certificate = get_certificate() if callable(get_certificate) else None
        if not isinstance(certificate, dict) or not certificate:
            return False
        match_hostname(certificate, host)
    except (CertificateError, OSError, TypeError, ValueError):
        return False
    return True


def _response_socket(raw: HTTPResponse) -> Any:
    """Find the live socket in supported urllib3 response layouts.

    With ``preload_content=False``, urllib3 may leave ``connection.sock`` empty
    while the active HTTP response still owns a ``BufferedReader → SocketIO``
    chain. Reading that chain does not weaken validation: an absent, closed, or
    malformed socket still fails closed in the caller.
    """

    connection = getattr(raw, "_connection", None)
    direct = getattr(connection, "sock", None)
    if callable(getattr(direct, "getpeername", None)):
        return direct

    for http_response in (
        getattr(raw, "_fp", None),
        getattr(raw, "_original_response", None),
    ):
        file_object = getattr(http_response, "fp", None)
        socket_io = getattr(file_object, "raw", None)
        sock = getattr(socket_io, "_sock", None)
        if callable(getattr(sock, "getpeername", None)):
            return sock
    return None


def configure_public_session(loader: object, *, proxy_url: str = "") -> object:
    """Install a validating session on a WebBaseLoader-compatible object."""

    current = getattr(loader, "session", None)
    session = PublicHttpSession(proxy_url=proxy_url)
    if current is not None:
        session.headers.update(getattr(current, "headers", {}) or {})
        session.verify = getattr(current, "verify", True)
    loader.session = session  # type: ignore[attr-defined]
    return loader


__all__ = [
    "MAX_REDIRECTS",
    "MAX_URL_CHARS",
    "PublicHttpSession",
    "ProxyRequestError",
    "configure_public_session",
    "Resolver",
    "UnsafeUrlError",
    "playwright_proxy_settings",
    "validate_proxy_url",
    "validate_public_http_url",
]
