from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from src.backend.web_search.reader_client import (
    RemoteReaderError,
    RemoteReaderLoader,
    remote_reader_factory,
)


def test_remote_reader_posts_url_and_returns_document():
    response = MagicMock()
    response.status_code = 200
    response.json.return_value = {
        "text": "Extracted article body",
        "title": "Example Article",
        "status_code": 200,
    }

    with patch("requests.post", return_value=response) as mock_post:
        loader = RemoteReaderLoader(
            "https://example.com/article",
            10,
            reader_url="https://reader.example.com",
            api_key="test-key",
        )
        documents = loader.load()

    mock_post.assert_called_once()
    call_kwargs = mock_post.call_args
    assert call_kwargs[0][0] == "https://reader.example.com/read"
    assert call_kwargs[1]["json"] == {"url": "https://example.com/article"}
    assert call_kwargs[1]["headers"]["Authorization"] == "Bearer test-key"
    assert len(documents) == 1
    assert documents[0].page_content == "Extracted article body"
    assert documents[0].metadata["title"] == "Example Article"
    assert documents[0].metadata["fetch_method"] == "remote_reader"


def test_remote_reader_rejects_non_200_response():
    response = MagicMock()
    response.status_code = 503

    with patch("requests.post", return_value=response):
        loader = RemoteReaderLoader(
            "https://example.com/article",
            10,
            reader_url="https://reader.example.com",
        )
        with pytest.raises(RemoteReaderError, match="HTTP 503"):
            loader.load()


def test_remote_reader_rejects_invalid_json():
    response = MagicMock()
    response.status_code = 200
    response.json.side_effect = ValueError("not json")

    with patch("requests.post", return_value=response):
        loader = RemoteReaderLoader(
            "https://example.com/article",
            10,
            reader_url="https://reader.example.com",
        )
        with pytest.raises(RemoteReaderError, match="invalid JSON"):
            loader.load()


def test_remote_reader_rejects_missing_text_field():
    response = MagicMock()
    response.status_code = 200
    response.json.return_value = {"title": "No text"}

    with patch("requests.post", return_value=response):
        loader = RemoteReaderLoader(
            "https://example.com/article",
            10,
            reader_url="https://reader.example.com",
        )
        with pytest.raises(RemoteReaderError, match="text"):
            loader.load()


def test_remote_reader_rejects_empty_text():
    response = MagicMock()
    response.status_code = 200
    response.json.return_value = {"text": "   "}

    with patch("requests.post", return_value=response):
        loader = RemoteReaderLoader(
            "https://example.com/article",
            10,
            reader_url="https://reader.example.com",
        )
        with pytest.raises(RemoteReaderError, match="empty text"):
            loader.load()


def test_remote_reader_handles_network_failure():
    import requests

    with patch("requests.post", side_effect=requests.RequestException("connection refused")):
        loader = RemoteReaderLoader(
            "https://example.com/article",
            10,
            reader_url="https://reader.example.com",
        )
        with pytest.raises(RemoteReaderError, match="request failed"):
            loader.load()


def test_remote_reader_factory_builds_loader():
    loader = remote_reader_factory(
        "https://example.com/article",
        15,
        reader_url="https://reader.example.com",
        api_key="key",
    )

    assert isinstance(loader, RemoteReaderLoader)
    assert loader.reader_url == "https://reader.example.com"
    assert loader.api_key == "key"


def test_remote_reader_omits_auth_header_when_no_key():
    response = MagicMock()
    response.status_code = 200
    response.json.return_value = {"text": "body", "title": "T"}

    with patch("requests.post", return_value=response) as mock_post:
        loader = RemoteReaderLoader(
            "https://example.com/article",
            10,
            reader_url="https://reader.example.com",
        )
        loader.load()

    headers = mock_post.call_args[1]["headers"]
    assert "Authorization" not in headers


def test_fetch_pages_uses_remote_reader_when_configured(monkeypatch):
    from src.backend.web_search import content_fetcher

    response = MagicMock()
    response.status_code = 200
    response.json.return_value = {"text": "Remote reader body", "title": "Remote"}

    with patch("requests.post", return_value=response) as mock_post:
        factory = content_fetcher._build_js_factory(
            proxy_url="",
            reader_url="https://reader.example.com",
            reader_api_key="secret",
        )
        loader = factory("https://example.com/a", 10)
        documents = loader.load()

    mock_post.assert_called_once()
    call_kwargs = mock_post.call_args
    assert call_kwargs[0][0] == "https://reader.example.com/read"
    assert call_kwargs[1]["json"] == {"url": "https://example.com/a"}
    assert call_kwargs[1]["headers"]["Authorization"] == "Bearer secret"
    assert documents[0].page_content == "Remote reader body"


def test_fetch_pages_uses_playwright_when_no_reader_configured():
    from src.backend.web_search import content_fetcher

    factory = content_fetcher._build_js_factory(
        proxy_url="http://127.0.0.1:7890",
        reader_url="",
        reader_api_key="",
    )

    # The returned factory should be the Playwright wrapper, not the reader.
    loader = factory("https://example.com/a", 10)
    assert type(loader).__name__ == "PlaywrightPageLoader"
