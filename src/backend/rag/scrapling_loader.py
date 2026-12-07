# REFACTOR: Optional Scrapling-backed loader for anti-bot protected sources.
from __future__ import annotations

import logging
from typing import Any

from bs4 import BeautifulSoup
from langchain_community.document_loaders.web_base import _build_metadata
from langchain_core.documents import Document

from src.utils.url_security import validate_proxy_url, validate_public_http_url

from .document_loader import LoaderFactory, default_loader_factory

logger = logging.getLogger(__name__)

# ``auto`` starts with the cheap HTTP fetcher and escalates to a real browser
# only when the response is blocked or too thin to be readable content.
LOADER_MODES = frozenset({"auto", "http", "browser"})
MIN_USEFUL_CHARS = 200
# Challenge pages return 200 with this boilerplate instead of the real body.
_CHALLENGE_MARKERS = (
    "just a moment",
    "checking your browser",
    "enable javascript and cookies to continue",
    "attention required",
)


class ScraplingLoaderUnavailableError(RuntimeError):
    """Raised when the optional Scrapling package is not installed."""


class ScraplingFetchError(RuntimeError):
    """Raised when Scrapling returns a blocked or empty response."""


def is_scrapling_available() -> bool:
    """Report whether the optional dependency can be imported."""

    try:
        import scrapling.fetchers  # noqa: F401
    except ImportError:
        return False
    return True


class ScraplingPageLoader:
    """Loader-compatible wrapper around Scrapling's HTTP and browser fetchers.

    The class only needs to satisfy the project's ``LoaderFactory`` contract:
    ``load()`` returns ``list[Document]``. Markdown output keeps its heading
    markers, so ``split_markdown_sections`` picks it up unchanged when
    structure-aware chunking is enabled.
    """

    def __init__(
        self,
        url: str,
        page_timeout: int,
        *,
        mode: str = "auto",
        proxy_url: str = "",
        solve_cloudflare: bool = False,
        adaptive: bool = False,
        fallback: LoaderFactory | None = default_loader_factory,
    ) -> None:
        self.url = url
        self.page_timeout = max(1, int(page_timeout))
        self.mode = mode if mode in LOADER_MODES else "auto"
        self.proxy_url = validate_proxy_url(proxy_url)
        self.solve_cloudflare = bool(solve_cloudflare)
        self.adaptive = bool(adaptive)
        self.fallback = fallback

    def load(self) -> list[Document]:
        """Fetch one URL and return it as a single Document.

        The destination is validated before any request leaves the process.
        Scrapling drives its own browser, so the project's in-browser request
        interceptor (``_route_public_request``) never sees these navigations;
        an explicit pre-flight check is what keeps SSRF protection intact.
        """

        validate_public_http_url(self.url)
        try:
            return [self._load_with_scrapling()]
        except Exception as exc:
            if self.fallback is None:
                raise
            logger.warning(
                "Scrapling load failed; falling back to the default loader: "
                "url=%s mode=%s error_type=%s error=%s",
                self.url,
                self.mode,
                type(exc).__name__,
                exc,
            )
            return list(self.fallback(self.url, self.page_timeout))

    def _load_with_scrapling(self) -> Document:
        if self.mode == "http":
            return self._fetch_http()
        if self.mode == "browser":
            return self._fetch_browser()
        try:
            document = self._fetch_http()
        except Exception as exc:
            logger.info(
                "Scrapling HTTP fetch unusable; escalating to browser: url=%s reason=%s",
                self.url,
                exc,
            )
        else:
            if not _needs_browser(document):
                return document
            logger.info("Scrapling HTTP body looked blocked; escalating to browser: %s", self.url)
        return self._fetch_browser()

    def _fetch_http(self) -> Document:
        Fetcher = _import_fetcher("Fetcher")
        request: dict[str, Any] = {
            "timeout": self.page_timeout,
            "stealthy_headers": True,
        }
        if self.proxy_url:
            request["proxy"] = self.proxy_url
        if self.adaptive:
            # Adaptive mode persists element fingerprints so selectors survive
            # markup changes; it is opt-in because it writes to local storage.
            request["selector_config"] = {"adaptive": True}
        return self._to_document(Fetcher.get(self.url, **request), "http")

    def _fetch_browser(self) -> Document:
        StealthyFetcher = _import_fetcher("StealthyFetcher")
        request: dict[str, Any] = {
            "headless": True,
            # Scrapling's browser fetchers take milliseconds, not seconds.
            "timeout": self.page_timeout * 1000,
            "network_idle": True,
            "block_ads": True,
            "page_setup": _secure_page_setup,
        }
        if self.proxy_url:
            request["proxy"] = self.proxy_url
        if self.solve_cloudflare:
            request["solve_cloudflare"] = True
        return self._to_document(StealthyFetcher.fetch(self.url, **request), "browser")

    def _to_document(self, page: Any, mode: str) -> Document:
        status = getattr(page, "status", None)
        if isinstance(status, int) and status >= 400:
            raise ScraplingFetchError(f"Scrapling returned HTTP {status}")

        html = _page_html(page)
        metadata: dict[str, Any] = {"source": self.url, "url": self.url}
        title = ""
        if html:
            try:
                soup = BeautifulSoup(html, "lxml")
                # Reuse the loader's own metadata builder so chunks indexed
                # through Scrapling look identical to the default path.
                metadata.update(_build_metadata(soup, self.url))
                title = str(metadata.get("title") or "").strip()
            except Exception as exc:
                logger.debug("Metadata extraction failed for %s: %s", self.url, exc)

        text = _page_markdown(page) or _page_text(page, html)
        if title and not text.lstrip().startswith("#"):
            # A leading H1 lets structure-aware splitting section this page.
            text = f"# {title}\n\n{text}"

        metadata.update(
            {
                "loader_backend": "scrapling",
                "fetch_mode": mode,
                "status_code": status,
            }
        )
        return Document(page_content=text, metadata=metadata)


def _secure_page_setup(page: Any) -> None:
    """Re-install the project's public-destination guard inside the browser.

    Validating the entry URL is not enough: a public page can still redirect
    into the private network. Scrapling drives its own browser context, so the
    guard has to be attached here, before navigation. Requires Scrapling
    v0.4.15+ for the ``page_setup`` hook.
    """

    try:
        from ..web_search.playwright_loader import _route_public_request

        page.route("**/*", _route_public_request)
    except Exception as exc:  # pragma: no cover - optional browser dependency
        logger.warning("Could not install the public-request guard: %s", exc)


def _import_fetcher(name: str) -> Any:
    try:
        from scrapling import fetchers
    except ImportError as exc:  # pragma: no cover - depends on optional install
        raise ScraplingLoaderUnavailableError(
            'Scrapling is not installed. Run: pip install "scrapling[fetchers,rag]" '
            "&& scrapling install"
        ) from exc

    fetcher = getattr(fetchers, name, None)
    if fetcher is None:
        raise ScraplingLoaderUnavailableError(
            f"Scrapling does not expose {name}; the installed version may be too old."
        )
    return fetcher


def _page_html(page: Any) -> str:
    html = getattr(page, "html_content", "")
    return html if isinstance(html, str) else ""


def _page_markdown(page: Any) -> str:
    """Convert the response to Markdown; requires Scrapling's ``rag`` extra."""

    converter = getattr(page, "markdown", None)
    if converter is None:
        return ""
    try:
        return str(converter(main_content_only=True) or "").strip()
    except Exception as exc:
        logger.debug("Scrapling markdown conversion unavailable: %s", exc)
        return ""


def _page_text(page: Any, html: str) -> str:
    getter = getattr(page, "get_all_text", None)
    if callable(getter):
        try:
            text = str(getter() or "").strip()
            if text:
                return text
        except Exception as exc:
            logger.debug("Scrapling text extraction failed: %s", exc)
    if not html:
        return ""
    return BeautifulSoup(html, "lxml").get_text(separator="\n", strip=True)


def _needs_browser(document: Document) -> bool:
    """Detect blocked or near-empty bodies that only a browser can fix."""

    text = (document.page_content or "").strip()
    if len(text) < MIN_USEFUL_CHARS:
        return True
    head = text[:600].casefold()
    return any(marker in head for marker in _CHALLENGE_MARKERS)


def scrapling_loader_factory(
    url: str,
    page_timeout: int,
    *,
    mode: str = "auto",
    proxy_url: str = "",
    solve_cloudflare: bool = False,
    adaptive: bool = False,
) -> ScraplingPageLoader:
    """Build a Scrapling loader that degrades to the default loader on failure."""

    def _fallback(target: str, timeout: int) -> Any:
        return default_loader_factory(target, timeout, proxy_url=proxy_url)

    return ScraplingPageLoader(
        url,
        page_timeout,
        mode=mode,
        proxy_url=proxy_url,
        solve_cloudflare=solve_cloudflare,
        adaptive=adaptive,
        fallback=_fallback,
    )
