from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from copy import deepcopy
from datetime import date
from typing import Any

import requests
from langchain_community.document_loaders import WebBaseLoader
from langchain_community.document_loaders.web_base import _build_metadata
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.utils.networking import ensure_user_agent
from src.utils.url_security import UnsafeUrlError, configure_public_session

from .chunk_context import ChunkContextCache, ChunkContextConfig, apply_chunk_context
from .document_quality import DocumentQualityConfig, filter_quality_documents

ensure_user_agent()

logger = logging.getLogger(__name__)

LoaderFactory = Callable[[str, int], Any]
SplitterFactory = Callable[[int, int], Any]
LoadedDocuments = tuple[int, list[Document]]
CacheKey = tuple[str, int]


class SourceDocumentCache:
    """Small in-process cache for successfully loaded source documents."""

    def __init__(self, clock: Callable[[], float] | None = None) -> None:
        self._clock = clock or time.monotonic
        self._lock = threading.Lock()
        self._entries: dict[CacheKey, tuple[float, list[Document]]] = {}
        self._load_locks: dict[CacheKey, threading.Lock] = {}
        # Recent failures are remembered separately from successful documents so
        # degraded URLs stop consuming a full timeout on every turn, even when
        # the success cache is disabled.
        self._failures: dict[str, tuple[float, str]] = {}

    def failure_category(self, url: str, *, ttl_seconds: int) -> str | None:
        """Return the recent failure category for ``url`` while cooling down."""

        if ttl_seconds <= 0:
            return None
        with self._lock:
            entry = self._failures.get(url)
            if entry is None:
                return None
            failed_at, category = entry
            if self._clock() - failed_at > ttl_seconds:
                self._failures.pop(url, None)
                return None
            return category

    def record_failure(self, url: str, category: str, *, ttl_seconds: int) -> None:
        """Record one failed URL for a short, bounded degradation window."""

        if ttl_seconds <= 0:
            return
        with self._lock:
            self._failures[url] = (self._clock(), category)
            # Bound memory independently of URL count over a long-running server.
            if len(self._failures) > 256:
                oldest = min(self._failures, key=lambda key: self._failures[key][0])
                self._failures.pop(oldest, None)

    def clear_failure(self, url: str) -> None:
        """Drop a degraded URL as soon as it loads successfully again."""

        with self._lock:
            self._failures.pop(url, None)

    def proxy_failure(self, url: str, *, ttl_seconds: int) -> str | None:
        """Return a recent proxy failure only when proxy fallback is worthwhile.

        Direct-load failures deliberately do not mark the proxy as degraded:
        the whole point of fallback is to try the other network path next.
        """

        if ttl_seconds <= 0:
            return None
        with self._lock:
            entry = self._failures.get(("proxy", url))
            if entry is None:
                return None
            failed_at, category = entry
            if self._clock() - failed_at > ttl_seconds:
                self._failures.pop(("proxy", url), None)
                return None
            return category

    def record_proxy_failure(self, url: str, category: str, *, ttl_seconds: int) -> None:
        """Remember only a failure observed on the actual proxy attempt."""

        if ttl_seconds <= 0:
            return
        with self._lock:
            self._failures[("proxy", url)] = (self._clock(), category)
            if len(self._failures) > 256:
                oldest = min(self._failures, key=lambda key: self._failures[key][0])
                self._failures.pop(oldest, None)

    def get(
        self,
        *,
        url: str,
        page_timeout: int,
        ttl_seconds: int,
    ) -> list[Document] | None:
        """Return cached documents when the entry is present and still valid.

        Args:
            url: Source URL used for the load.
            page_timeout: Request timeout used for the load.
            ttl_seconds: Cache entry time-to-live in seconds.
        """

        if ttl_seconds <= 0:
            return None

        key = (url, page_timeout)
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                return None

            loaded_at, documents = entry
            if self._clock() - loaded_at > ttl_seconds:
                self._entries.pop(key, None)
                return None

            return _copy_documents(documents)

    def set(
        self,
        *,
        url: str,
        page_timeout: int,
        documents: Sequence[Document],
        ttl_seconds: int,
    ) -> None:
        """Cache successful document loads for the configured TTL."""

        if ttl_seconds <= 0 or not documents:
            return

        key = (url, page_timeout)
        with self._lock:
            self._entries[key] = (self._clock(), _copy_documents(documents))

    def clear(self) -> None:
        """Remove all cached source documents."""

        with self._lock:
            self._entries.clear()
            self._load_locks.clear()
            self._failures.clear()

    def _load_lock(self, *, url: str, page_timeout: int) -> threading.Lock:
        key = (url, page_timeout)
        with self._lock:
            return self._load_locks.setdefault(key, threading.Lock())


DEFAULT_SOURCE_DOCUMENT_CACHE = SourceDocumentCache()


def _copy_document(document: Document) -> Document:
    if hasattr(document, "model_copy"):
        return document.model_copy(deep=True)
    if hasattr(document, "copy"):
        return document.copy(deep=True)
    return deepcopy(document)


def _copy_documents(documents: Sequence[Document]) -> list[Document]:
    return [_copy_document(document) for document in documents]


class DateAwareWebBaseLoader(WebBaseLoader):
    """WebBaseLoader variant that preserves publication-date metadata."""

    def __init__(self, *args: Any, structure_aware: bool = False, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.structure_aware = bool(structure_aware)

    def lazy_load(self) -> Iterator[Document]:
        """Lazy load text and add publication metadata extracted from raw HTML."""

        for path in self.web_paths:
            soup = self._scrape(path, bs_kwargs=self.bs_kwargs)
            metadata = _build_metadata(soup, path)
            published_date = _extract_publication_date(str(soup), metadata)
            if published_date is not None:
                metadata["publication_date"] = published_date.isoformat()
            if self.structure_aware:
                section_documents = _html_section_documents(str(soup), metadata)
                if section_documents:
                    yield from section_documents
                    continue
            text = soup.get_text(**self.bs_get_text_kwargs)
            yield Document(page_content=text, metadata=metadata)


def _extract_publication_date(html: str, metadata: dict[str, Any]) -> date | None:
    from ..web_search.date_extractor import extract_publication_date

    return extract_publication_date(html, metadata)


# Heading tags used for HTML section splitting, most significant first.
_HTML_HEADERS_TO_SPLIT_ON = (
    ("h1", "h1"),
    ("h2", "h2"),
    ("h3", "h3"),
    ("h4", "h4"),
)


def _html_section_documents(html: str, base_metadata: dict[str, Any]) -> list[Document]:
    """Split one fetched HTML page into one Document per heading section.

    Raw HTML is only available inside the loader (before text extraction), so
    this runs there; each section keeps the page's base metadata plus a
    ``section`` label. Falls back to an empty list on any splitter failure so
    the caller can keep the whole-page document.
    """

    from langchain_text_splitters import HTMLHeaderTextSplitter

    try:
        splitter = HTMLHeaderTextSplitter(headers_to_split_on=list(_HTML_HEADERS_TO_SPLIT_ON))
        sections = splitter.split_text(html)
    except Exception as exc:
        logger.warning("HTML structure split failed; keeping whole-page text: %s", exc)
        return []

    documents: list[Document] = []
    for section in sections:
        text = (section.page_content or "").strip()
        if not text:
            continue
        metadata = dict(base_metadata)
        section_meta = dict(getattr(section, "metadata", {}) or {})
        # The splitter accumulates ancestor headings on each section; the most
        # specific (deepest) heading identifies the section best.
        label = (
            section_meta.get("h4")
            or section_meta.get("h3")
            or section_meta.get("h2")
            or section_meta.get("h1")
        )
        if label:
            metadata["section"] = str(label)
        documents.append(Document(page_content=text, metadata=metadata))
    return documents


def split_markdown_sections(documents: Sequence[Document]) -> list[Document]:
    """Split markdown documents into one Document per heading section.

    Applies to documents whose text starts with a heading marker; anything
    else passes through unchanged. Section documents keep the base metadata
    plus a ``section`` label so the regular token splitter still bounds them.
    """

    from langchain_text_splitters import MarkdownHeaderTextSplitter

    results: list[Document] = []
    for document in documents:
        content = (document.page_content or "").lstrip()
        if not content.startswith("#"):
            results.append(document)
            continue
        try:
            splitter = MarkdownHeaderTextSplitter(
                headers_to_split_on=[("#", "h1"), ("##", "h2"), ("###", "h3")],
                strip_headers=False,
            )
            sections = splitter.split_text(content)
        except Exception as exc:
            logger.warning("Markdown structure split failed; keeping whole text: %s", exc)
            results.append(document)
            continue
        for section in sections:
            metadata = dict(document.metadata)
            section_meta = dict(getattr(section, "metadata", {}) or {})
            label = section_meta.get("h3") or section_meta.get("h2") or section_meta.get("h1")
            if label:
                metadata["section"] = str(label)
            results.append(Document(page_content=section.page_content or "", metadata=metadata))
    return results


class PdfAwareLoader:
    """Loader wrapper that extracts PDF sources instead of indexing raw bytes.

    A `.pdf` URL goes straight to the PDF reader. Extension-less endpoints that
    serve PDFs (``arxiv.org/pdf/1706.03762``, CMS download handlers) are only
    detectable from the response, so the HTML result is inspected for the PDF
    file header and re-read when it matches. Without this, the HTML loader
    decodes the binary body into megabytes of noise and indexes it as prose.
    """

    def __init__(
        self,
        url: str,
        page_timeout: int,
        *,
        structure_aware: bool = False,
        proxy_url: str = "",
        proxy_fallback_only: bool = False,
    ) -> None:
        self.url = url
        self.page_timeout = page_timeout
        self.structure_aware = bool(structure_aware)
        self.proxy_url = proxy_url
        self.proxy_fallback_only = bool(proxy_fallback_only)

    def load(self) -> list[Document]:
        from ..web_search.pdf_loader import PdfPageLoader, is_pdf_url, looks_like_pdf_payload

        if is_pdf_url(self.url):
            return self._load_with_proxy_fallback(
                lambda: PdfPageLoader(
                    self.url, self.page_timeout, proxy_url=self.proxy_url
                ).load()
            )

        documents = self._load_with_proxy_fallback(self._load_html_documents)
        if any(looks_like_pdf_payload(document.page_content or "") for document in documents):
            logger.info("Re-reading %s as a PDF after detecting a PDF response body", self.url)
            return PdfPageLoader(
                self.url, self.page_timeout, proxy_url=self.proxy_url
            ).load()
        return documents

    def _load_html_documents(self) -> list[Document]:
        loader = DateAwareWebBaseLoader(
            self.url,
            requests_kwargs={"timeout": self.page_timeout},
            structure_aware=self.structure_aware,
        )
        # WebBaseLoader follows redirects through its session. Replacing that
        # session validates the destination again before every redirect send.
        configure_public_session(loader, proxy_url="")
        return list(loader.load())

    def _load_with_proxy_fallback(self, operation: Callable[[], list[Document]]) -> list[Document]:
        """Use proxy only when direct HTML loading hits a network failure."""

        if not self.proxy_fallback_only or not self.proxy_url:
            return self._load_html_with_proxy()
        try:
            return operation()
        except Exception as exc:
            if not _is_transient_http_error(exc):
                raise
            logger.info(
                "Falling back to proxy in PDF-aware loader: url=%s category=%s",
                self.url,
                source_load_error_category(exc),
            )
            return self._load_html_with_proxy()

    def _load_html_with_proxy(self) -> list[Document]:
        loader = DateAwareWebBaseLoader(
            self.url,
            requests_kwargs={"timeout": self.page_timeout},
            structure_aware=self.structure_aware,
        )
        configure_public_session(loader, proxy_url=self.proxy_url)
        return list(loader.load())


def default_loader_factory(
    url: str,
    page_timeout: int,
    *,
    structure_aware: bool = False,
    proxy_url: str = "",
    proxy_fallback_only: bool = False,
) -> PdfAwareLoader:
    return PdfAwareLoader(
        url,
        page_timeout,
        structure_aware=structure_aware,
        proxy_url=proxy_url,
        proxy_fallback_only=proxy_fallback_only,
    )


def default_splitter_factory(
    chunk_size: int,
    chunk_overlap: int,
) -> RecursiveCharacterTextSplitter:
    return RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )


# REFACTOR: Load source URLs concurrently while preserving input order.
class SourceLoadDeadlineError(RuntimeError):
    """Raised before new I/O when the shared web-turn budget is exhausted."""


class SourceLoadCooldownError(RuntimeError):
    """Raised before new I/O while a URL is degraded after a recent failure."""


def _remaining_load_timeout(page_timeout: int, deadline_at: float | None) -> int:
    configured = max(1, int(page_timeout))
    if deadline_at is None:
        return configured
    remaining = float(deadline_at) - time.time()
    if remaining <= 0:
        raise SourceLoadDeadlineError("Web turn deadline exceeded before page loading")
    return max(1, min(configured, int(remaining + 0.999)))


def _is_transient_http_error(error: BaseException) -> bool:
    category = source_load_error_category(error)
    return category in {
        "connect_timeout",
        "read_timeout",
        "timeout",
        "connection_reset",
        "connection_error",
    } or category in {"http_500", "http_502", "http_503", "http_504"}


def _new_document_loader(
    loader_factory: LoaderFactory,
    url: str,
    page_timeout: int,
    proxy_url: str,
) -> Any:
    """Keep custom loader factories unchanged while configuring the default one."""

    if loader_factory is default_loader_factory:
        return default_loader_factory(url, page_timeout, proxy_url=proxy_url)
    return loader_factory(url, page_timeout)


def _load_url_documents(
    index: int,
    url: str,
    page_timeout: int,
    loader_factory: LoaderFactory,
    *,
    cache_ttl_seconds: int,
    document_cache: SourceDocumentCache | None,
    deadline_at: float | None = None,
    max_retries: int = 0,
    failure_cache_ttl_seconds: int = 0,
    proxy_url: str = "",
    proxy_fallback_only: bool = False,
) -> LoadedDocuments:
    if document_cache is not None and failure_cache_ttl_seconds > 0:
        recent = document_cache.failure_category(url, ttl_seconds=failure_cache_ttl_seconds)
        if recent is not None:
            raise SourceLoadCooldownError(f"Skipping degraded URL after a recent {recent} failure")
        if proxy_fallback_only and proxy_url:
            proxy_failure = document_cache.proxy_failure(
                url, ttl_seconds=failure_cache_ttl_seconds
            )
            if proxy_failure is not None:
                raise SourceLoadCooldownError(
                    f"Skipping proxy fallback after a recent {proxy_failure} failure"
                )
    retries = min(2, max(0, int(max_retries)))
    for attempt in range(retries + 1):
        timeout = _remaining_load_timeout(page_timeout, deadline_at)
        try:
            loaded = _load_url_documents_once(
                index,
                url,
                timeout,
                loader_factory,
                cache_ttl_seconds=cache_ttl_seconds,
                document_cache=document_cache,
                proxy_url=proxy_url,
            )
        except Exception as exc:
            category = source_load_error_category(exc)
            if document_cache is not None and failure_cache_ttl_seconds > 0:
                document_cache.record_failure(
                    url,
                    category,
                    ttl_seconds=failure_cache_ttl_seconds,
                )
            if attempt >= retries or not _is_transient_http_error(exc):
                if proxy_fallback_only and proxy_url:
                    logger.info(
                        "Direct page load failed: url=%s category=%s error_type=%s error=%s",
                        url,
                        category,
                        type(exc).__name__,
                        exc,
                    )
                raise
            logger.info(
                "Retrying transient HTTP page load: url=%s category=%s attempt=%d/%d",
                url,
                category,
                attempt + 2,
                retries + 1,
            )
        else:
            if document_cache is not None:
                document_cache.clear_failure(url)
            return loaded
    raise AssertionError("unreachable retry loop")


def _load_url_documents_once(
    index: int,
    url: str,
    page_timeout: int,
    loader_factory: LoaderFactory,
    *,
    cache_ttl_seconds: int,
    document_cache: SourceDocumentCache | None,
    proxy_url: str = "",
) -> LoadedDocuments:
    if document_cache is None:
        loader = _new_document_loader(loader_factory, url, page_timeout, proxy_url)
        return index, list(loader.load())

    with document_cache._load_lock(url=url, page_timeout=page_timeout):
        cached_documents = document_cache.get(
            url=url,
            page_timeout=page_timeout,
            ttl_seconds=cache_ttl_seconds,
        )
        if cached_documents is not None:
            logger.debug("Using cached source documents for %s", url)
            return index, cached_documents

        loader = _new_document_loader(loader_factory, url, page_timeout, proxy_url)
        loaded_documents = list(loader.load())
        document_cache.set(
            url=url,
            page_timeout=page_timeout,
            documents=loaded_documents,
            ttl_seconds=cache_ttl_seconds,
        )
    return index, loaded_documents


def source_load_error_category(error: BaseException) -> str:
    """Return a stable operational category without changing failure behavior."""

    if isinstance(error, SourceLoadCooldownError):
        return "recent_failure_cooldown"
    if isinstance(error, SourceLoadDeadlineError):
        return "turn_deadline_exceeded"
    if isinstance(error, UnsafeUrlError):
        message = str(error).casefold()
        if "proxy" in message:
            return "proxy_error"
        return "peer_validation_failed" if "peer" in message else "url_policy_rejected"
    if isinstance(error, requests.exceptions.HTTPError):
        response = getattr(error, "response", None)
        status = getattr(response, "status_code", None)
        return f"http_{status}" if isinstance(status, int) else "http_error"
    if isinstance(error, requests.exceptions.ConnectTimeout):
        return "connect_timeout"
    if isinstance(error, requests.exceptions.ReadTimeout):
        return "read_timeout"
    if isinstance(error, requests.exceptions.Timeout):
        return "timeout"
    if isinstance(error, requests.exceptions.SSLError):
        return "tls_error"
    if isinstance(error, requests.exceptions.ProxyError):
        return "proxy_error"
    if isinstance(error, requests.exceptions.ConnectionError):
        text = str(error).casefold()
        if "connectionreseterror" in text or "connection aborted" in text:
            return "connection_reset"
        return "connection_error"

    # Playwright and loader adapters expose their own exception classes. Match
    # their documented names/messages only after the requests hierarchy above.
    text = f"{type(error).__name__}: {error}".casefold()
    if "page.goto" in text and "timeout" in text:
        return "browser_timeout"
    if "err_connection_reset" in text:
        return "browser_connection_reset"
    if type(error).__name__ == "TimeoutError":
        return "browser_timeout"
    if "net::err_name_not_resolved" in text:
        return "browser_dns_error"
    if "ssl" in text or "certificate" in text:
        return "browser_tls_error"
    return "load_error"


def _load_url_documents_with_proxy_fallback(
    index: int,
    url: str,
    page_timeout: int,
    loader_factory: LoaderFactory,
    *,
    cache_ttl_seconds: int,
    document_cache: SourceDocumentCache | None,
    deadline_at: float | None,
    max_retries: int,
    failure_cache_ttl_seconds: int,
    proxy_url: str,
) -> LoadedDocuments:
    """Try direct first, then proxy only for retryable network failures."""

    try:
        return _load_url_documents(
            index,
            url,
            page_timeout,
            loader_factory,
            cache_ttl_seconds=cache_ttl_seconds,
            document_cache=document_cache,
            deadline_at=deadline_at,
            max_retries=max_retries,
            failure_cache_ttl_seconds=failure_cache_ttl_seconds,
            proxy_url="",
            proxy_fallback_only=True,
        )
    except Exception as exc:
        category = source_load_error_category(exc)
        if not _is_transient_http_error(exc):
            raise
        logger.info("Falling back to proxy after direct network failure: url=%s category=%s", url, category)

    try:
        loaded = _load_url_documents(
            index,
            url,
            page_timeout,
            loader_factory,
            cache_ttl_seconds=cache_ttl_seconds,
            document_cache=document_cache,
            deadline_at=deadline_at,
            max_retries=0,  # one proxy attempt; do not multiply timeouts
            failure_cache_ttl_seconds=0,
            proxy_url=proxy_url,
            proxy_fallback_only=False,
        )
    except Exception as exc:
        if document_cache is not None and failure_cache_ttl_seconds > 0:
            document_cache.record_proxy_failure(
                url,
                source_load_error_category(exc),
                ttl_seconds=failure_cache_ttl_seconds,
            )
        raise

    if document_cache is not None:
        document_cache.clear_failure(url)
    return loaded


def _load_url_documents_batch(
    source_urls: Sequence[str],
    *,
    page_timeout: int,
    max_concurrent_loads: int,
    cache_ttl_seconds: int,
    document_cache: SourceDocumentCache | None,
    loader_factory: LoaderFactory,
    deadline_at: float | None = None,
    max_retries: int = 0,
    min_successful_urls: int = 0,
    failure_cache_ttl_seconds: int = 0,
    proxy_url: str = "",
    proxy_fallback_only: bool = False,
) -> tuple[list[list[Document]], list[str]]:
    if not source_urls:
        return [], []

    fallback = proxy_fallback_only and bool(proxy_url)
    load_one = _load_url_documents_with_proxy_fallback if fallback else _load_url_documents
    worker_count = min(len(source_urls), max(1, int(max_concurrent_loads)))
    docs_by_index: dict[int, list[Document]] = {}
    failed_by_index: dict[int, str] = {}
    failed_categories: dict[int, str] = {}
    # ``wait=False`` is required for the early-return path: pending URLs keep
    # their own socket/navigation timeouts, but they no longer delay this turn.
    executor = ThreadPoolExecutor(max_workers=worker_count)
    future_to_source = {
        executor.submit(
            load_one,
            index,
            url,
            page_timeout,
            loader_factory,
            cache_ttl_seconds=cache_ttl_seconds,
            document_cache=document_cache,
            deadline_at=deadline_at,
            max_retries=max_retries,
            failure_cache_ttl_seconds=failure_cache_ttl_seconds,
            proxy_url=proxy_url,
        ): (index, url)
        for index, url in enumerate(source_urls)
    }
    try:
        for future in as_completed(future_to_source):
            index, url = future_to_source[future]
            try:
                loaded_index, loaded_docs = future.result()
                docs_by_index[loaded_index] = loaded_docs
            except Exception as exc:
                failed_by_index[index] = url
                failed_categories[index] = source_load_error_category(exc)
                logger.warning(
                    "Source page load failed: url=%s category=%s timeout_s=%s error_type=%s error=%s",
                    url,
                    failed_categories[index],
                    page_timeout,
                    type(exc).__name__,
                    exc,
                )
            if min_successful_urls > 0 and len(docs_by_index) >= min_successful_urls:
                pending = [future for future in future_to_source if not future.done()]
                for future in pending:
                    future.cancel()
                logger.info(
                    "Returning early with %d successful page(s); cancelled %d pending URL(s)",
                    len(docs_by_index),
                    len(pending),
                )
                break
    finally:
        executor.shutdown(wait=False, cancel_futures=True)

    docs_nested = [
        docs_by_index[index] for index in range(len(source_urls)) if index in docs_by_index
    ]
    failed_urls = [
        failed_by_index[index] for index in range(len(source_urls)) if index in failed_by_index
    ]
    return docs_nested, failed_urls


def load_source_documents(
    source_urls: Sequence[str],
    *,
    page_load_timeout: int,
    max_concurrent_loads: int = 4,
    page_load_cache_ttl_seconds: int = 0,
    document_cache: SourceDocumentCache | None = None,
    loader_factory: LoaderFactory = default_loader_factory,
    deadline_at: float | None = None,
    max_retries: int = 0,
    min_successful_urls: int = 0,
    failure_cache_ttl_seconds: int = 0,
    proxy_url: str = "",
    proxy_fallback_only: bool = False,
) -> list[Document]:
    """Load documents from URLs, skipping failed sources as the legacy path did."""

    logger.info("LOAD WEB DOCUMENTS")
    page_timeout = max(1, int(page_load_timeout))
    cache_ttl_seconds = max(0, int(page_load_cache_ttl_seconds))
    failure_cache_ttl_seconds = max(0, int(failure_cache_ttl_seconds))
    cache = None
    if cache_ttl_seconds > 0 or failure_cache_ttl_seconds > 0:
        cache = document_cache or DEFAULT_SOURCE_DOCUMENT_CACHE
    docs_nested, failed_urls = _load_url_documents_batch(
        source_urls,
        page_timeout=page_timeout,
        max_concurrent_loads=max_concurrent_loads,
        cache_ttl_seconds=cache_ttl_seconds,
        document_cache=cache,
        loader_factory=loader_factory,
        deadline_at=deadline_at,
        max_retries=max_retries,
        min_successful_urls=min_successful_urls,
        failure_cache_ttl_seconds=failure_cache_ttl_seconds,
        proxy_url=proxy_url,
        proxy_fallback_only=proxy_fallback_only,
    )

    docs = [doc for sublist in docs_nested for doc in sublist]
    if not docs:
        failed = ", ".join(failed_urls) if failed_urls else "none"
        raise RuntimeError(f"No source documents could be loaded. Failed URLs: {failed}")

    if failed_urls:
        logger.warning(
            "Document loading continued after %d failed URL(s): %s",
            len(failed_urls),
            ", ".join(failed_urls),
        )

    return docs


def split_documents(
    documents: Sequence[Document],
    *,
    chunk_size: int,
    chunk_overlap: int,
    splitter_factory: SplitterFactory = default_splitter_factory,
) -> list[Document]:
    """Split loaded documents with the project token splitter settings."""

    logger.info("SPLIT DOCUMENTS")
    text_splitter = splitter_factory(chunk_size, chunk_overlap)
    return list(text_splitter.split_documents(list(documents)))


def load_and_split_documents(
    source_urls: Sequence[str],
    *,
    page_load_timeout: int,
    max_concurrent_loads: int = 4,
    page_load_cache_ttl_seconds: int = 0,
    document_cache: SourceDocumentCache | None = None,
    chunk_size: int,
    chunk_overlap: int,
    quality_config: DocumentQualityConfig | None = None,
    embeddings: Any | None = None,
    chunk_context_config: ChunkContextConfig | None = None,
    chat_model: Any | None = None,
    chunk_context_cache: ChunkContextCache | None = None,
    loader_factory: LoaderFactory = default_loader_factory,
    splitter_factory: SplitterFactory = default_splitter_factory,
    structure_aware: bool = False,
    proxy_url: str = "",
) -> list[Document]:
    docs = load_source_documents(
        source_urls,
        page_load_timeout=page_load_timeout,
        max_concurrent_loads=max_concurrent_loads,
        page_load_cache_ttl_seconds=page_load_cache_ttl_seconds,
        document_cache=document_cache,
        loader_factory=loader_factory,
        proxy_url=proxy_url,
    )
    # REFACTOR: Drop clearly poor loaded pages before splitting and embedding.
    docs = filter_quality_documents(docs, quality_config, embeddings=embeddings)
    if not docs:
        raise RuntimeError(
            "All loaded source documents were filtered out before indexing. "
            "No documents met the configured content quality thresholds."
        )
    if structure_aware:
        docs = split_markdown_sections(docs)
        if not docs:
            raise RuntimeError("Structure-aware splitting produced no documents for indexing.")
    splits = split_documents(
        docs,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        splitter_factory=splitter_factory,
    )
    # REFACTOR: Optional LLM contextual prefixes; None config keeps legacy chunks.
    if chunk_context_config is not None and chunk_context_config.enabled and chat_model is not None:
        splits = apply_chunk_context(
            splits,
            config=chunk_context_config,
            chat_model=chat_model,
            cache=chunk_context_cache,
        )
    return splits
