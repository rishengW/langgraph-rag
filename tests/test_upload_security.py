from __future__ import annotations

import asyncio
from types import SimpleNamespace

from fastapi import FastAPI
from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage

from src.frontend.api.upload_security import UploadBodyLimitMiddleware
from src.frontend.chat import api as chat_api


def test_content_length_is_rejected_before_the_upload_route_runs() -> None:
    called: list[bool] = []
    app = FastAPI()
    app.state.config = SimpleNamespace(upload_max_request_bytes=64)
    app.add_middleware(UploadBodyLimitMiddleware)

    @app.post("/chat/{thread_id}/upload")
    async def upload(thread_id: str):
        called.append(True)
        return JSONResponse({"ok": True})

    with TestClient(app) as client:
        response = client.post("/chat/thread-a/upload", content=b"x" * 65)

    assert response.status_code == 413
    assert called == []


def test_chunked_body_is_bounded_without_buffering() -> None:
    sent: list[dict] = []
    consumed: list[int] = []

    async def app(scope, receive, send):
        while True:
            message = await receive()
            chunk = message.get("body") or b""
            consumed.append(len(chunk))
            if not message.get("more_body"):
                break

    middleware = UploadBodyLimitMiddleware(app)
    scope = {
        "type": "http",
        "method": "POST",
        "path": "/chat/thread-a/upload",
        "headers": [],
        "app": SimpleNamespace(
            state=SimpleNamespace(config=SimpleNamespace(upload_max_request_bytes=64))
        ),
    }
    chunks = iter(
        [
            {"type": "http.request", "body": b"x" * 40, "more_body": True},
            {"type": "http.request", "body": b"x" * 40, "more_body": False},
        ]
    )

    async def receive():
        return next(chunks)

    async def send(message):
        sent.append(message)

    asyncio.run(middleware(scope, receive, send))

    # The second 40-byte chunk trips the middleware before reaching the app.
    assert consumed == [40]
    assert sent[0]["status"] == 413
    assert sent[0]["headers"][-1] == (b"connection", b"close")


class _FakeGraph:
    def get_state(self, config):
        return SimpleNamespace(values={"messages": []})

    def invoke(self, inputs, config):
        return {"messages": [AIMessage(content="ok")]}


def test_upload_batch_file_count_is_bounded(monkeypatch, isolated_settings, tmp_path) -> None:
    settings = isolated_settings(
        source_urls=["https://chat-default.test"],
        web_search_enabled=False,
        file_read_enabled=True,
        file_read_root=str(tmp_path / "files"),
        upload_max_files=2,
    )
    monkeypatch.setattr(chat_api, "load_settings", lambda: settings)
    monkeypatch.setattr(chat_api, "build_chat_graph", lambda *args, **kwargs: _FakeGraph())

    with TestClient(chat_api.create_app()) as client:
        started = client.post("/chat", json={"web_search": False})
        assert started.status_code == 200, started.text
        thread_id = started.json()["thread_id"]
        response = client.post(
            f"/chat/{thread_id}/upload",
            files=[
                ("files", ("a.txt", b"a", "text/plain")),
                ("files", ("b.txt", b"b", "text/plain")),
                ("files", ("c.txt", b"c", "text/plain")),
            ],
        )

    assert response.status_code == 200
    assert response.json()["files"] == []
    assert "Too many files" in response.json()["errors"][0]
