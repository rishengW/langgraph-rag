"""Optional remote reader/renderer client for JS-heavy or anti-bot pages.

A remote reading service receives only the target URL and returns extracted text.
This keeps Chromium, anti-bot handling, and heavy rendering off the local device.
The client is interface-compatible with PlaywrightPageLoader so the existing
fallback chain can use either implementation without changing call sites.
"""

from __future__ import annotations

import requests
from langchain_core.documents import Document

from src.utils.url_security import validate_public_http_url


class RemoteReaderError(RuntimeError):
    """Raised when the remote reading service fails or returns an invalid shape."""


class RemoteReaderLoader:
    """Loader-compatible adapter that delegates extraction to a remote service."""

    def __init__(
        self,
        url: str,
        page_timeout: int,
        *,
        reader_url: str,
        api_key: str = "",
        timeout_seconds: int | None = None,
    ) -> None:
        self.url = url
        self.reader_url = reader_url.rstrip("/")
        self.api_key = api_key
        self.timeout = max(1, int(timeout_seconds or page_timeout))

    def load(self) -> list[Document]:
        """POST the URL to the reader service and return extracted documents."""

        validate_public_http_url(self.url)
        endpoint = f"{self.reader_url}/read"
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        payload = {"url": self.url}

        try:
            response = requests.post(
                endpoint,
                json=payload,
                headers=headers,
                timeout=self.timeout,
            )
        except requests.RequestException as exc:
            raise RemoteReaderError(f"Remote reader request failed: {type(exc).__name__}") from None

        if response.status_code != 200:
            raise RemoteReaderError(f"Remote reader returned HTTP {response.status_code}")

        try:
            data = response.json()
        except ValueError:
            raise RemoteReaderError("Remote reader returned invalid JSON") from None

        if not isinstance(data, dict) or not isinstance(data.get("text"), str):
            raise RemoteReaderError("Remote reader response must contain a 'text' string field")

        text = data["text"].strip()
        if not text:
            raise RemoteReaderError("Remote reader returned empty text")

        return [
            Document(
                page_content=text,
                metadata={
                    "source": self.url,
                    "url": self.url,
                    "title": str(data.get("title") or ""),
                    "status_code": data.get("status_code"),
                    "fetch_method": "remote_reader",
                },
            )
        ]


def remote_reader_factory(
    url: str,
    page_timeout: int,
    *,
    reader_url: str,
    api_key: str = "",
) -> RemoteReaderLoader:
    """Build a remote reader loader with the configured service endpoint."""

    return RemoteReaderLoader(
        url,
        page_timeout,
        reader_url=reader_url,
        api_key=api_key,
    )


__all__ = [
    "RemoteReaderError",
    "RemoteReaderLoader",
    "remote_reader_factory",
]
