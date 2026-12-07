# REFACTOR: Optional Playwright-backed loader adapter for JS-rendered pages.
from __future__ import annotations

from contextlib import suppress

from langchain_core.documents import Document

from src.utils.url_security import (
    ProxyRequestError,
    UnsafeUrlError,
    playwright_proxy_settings,
    validate_proxy_url,
    validate_public_http_url,
)


class PlaywrightLoaderUnavailableError(RuntimeError):
    """Raised when the optional browser loader cannot be constructed."""


class PlaywrightPageLoader:
    """Minimal loader-compatible wrapper around Playwright Chromium."""

    def __init__(self, url: str, page_timeout: int, *, proxy_url: str = "") -> None:
        self.url = url
        self.timeout_ms = max(1, int(page_timeout)) * 1000
        self.proxy_url = validate_proxy_url(proxy_url)

    def load(self) -> list[Document]:
        """Render one URL and return the browser DOM HTML as a Document."""

        # Validate before starting Chromium, then intercept navigations and
        # subresources so a public page cannot fetch private-network content.
        validate_public_http_url(self.url)
        try:
            from playwright.sync_api import TimeoutError, sync_playwright
        except ImportError as exc:  # pragma: no cover - depends on optional install
            raise PlaywrightLoaderUnavailableError(_PLAYWRIGHT_SETUP_MESSAGE) from exc

        with sync_playwright() as playwright:
            launch_options: dict[str, object] = {"headless": True}
            if self.proxy_url:
                launch_options["proxy"] = playwright_proxy_settings(self.proxy_url)
            try:
                browser = playwright.chromium.launch(**launch_options)
            except Exception as exc:
                if self.proxy_url:
                    raise ProxyRequestError(
                        f"Configured proxy browser launch failed ({type(exc).__name__})"
                    ) from None
                raise
            try:
                page = browser.new_page()
                page.route("**/*", _route_public_request)
                # ``load`` waits for every image, advertisement, and analytics
                # request. DOM content is the actual extraction prerequisite;
                # one bounded idle wait still lets common JS bodies render.
                response = page.goto(
                    self.url,
                    wait_until="domcontentloaded",
                    timeout=self.timeout_ms,
                )
                with suppress(TimeoutError):
                    page.wait_for_load_state("networkidle", timeout=1500)
                metadata = {
                    "source": self.url,
                    "url": self.url,
                    "title": page.title(),
                    "status_code": response.status if response else None,
                }
                return [Document(page_content=page.content(), metadata=metadata)]
            except Exception as exc:
                if self.proxy_url:
                    raise ProxyRequestError(
                        f"Configured proxy page load failed ({type(exc).__name__})"
                    ) from None
                raise
            finally:
                try:
                    browser.close()
                except Exception as exc:
                    if self.proxy_url:
                        raise ProxyRequestError(
                            f"Configured proxy browser close failed ({type(exc).__name__})"
                        ) from None
                    raise


def _route_public_request(route: object, request: object) -> None:
    """Allow public browser requests and abort private/malformed destinations."""

    url = str(getattr(request, "url", "") or "")
    if not url.lower().startswith(("http://", "https://")):
        route.continue_()  # type: ignore[attr-defined]
        return
    try:
        validate_public_http_url(url)
    except UnsafeUrlError:
        route.abort()  # type: ignore[attr-defined]
        return
    route.continue_()  # type: ignore[attr-defined]


_PLAYWRIGHT_SETUP_MESSAGE = (
    "Playwright web-search fallback requires the optional playwright package "
    "and browser runtime. Install it and run "
    "`python -m playwright install chromium` before enabling "
    "WEB_SEARCH_JS_FALLBACK_ENABLED."
)


def playwright_loader_factory(
    url: str, page_timeout: int, *, proxy_url: str = ""
) -> PlaywrightPageLoader:
    """Build a loader-compatible Playwright renderer for one URL.

    The import is intentionally lazy so normal web search, tests, and server
    startup do not require the optional Playwright runtime or browser install.
    """

    return PlaywrightPageLoader(url, page_timeout, proxy_url=proxy_url)


__all__ = [
    "PlaywrightLoaderUnavailableError",
    "PlaywrightPageLoader",
    "playwright_loader_factory",
]
