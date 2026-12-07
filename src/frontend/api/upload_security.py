"""Early ASGI request-body limits for multipart chat uploads."""

from __future__ import annotations

import json
import re
from collections.abc import Awaitable, Callable
from typing import Any

ASGIReceive = Callable[[], Awaitable[dict[str, Any]]]
ASGISend = Callable[[dict[str, Any]], Awaitable[None]]
ASGIApp = Callable[[dict[str, Any], ASGIReceive, ASGISend], Awaitable[None]]

DEFAULT_UPLOAD_MAX_REQUEST_BYTES = 50_000_000
_UPLOAD_PATH = re.compile(r"^/chat/[^/]+/upload$")


class _UploadBodyTooLarge(Exception):
    pass


class UploadBodyLimitMiddleware:
    """Reject oversized upload bodies before Starlette parses multipart files.

    Content-Length is checked immediately. Chunked bodies are counted as they
    arrive, without buffering them in this middleware. The current application
    settings are read at request time because they are initialized by lifespan.
    """

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: dict[str, Any], receive: ASGIReceive, send: ASGISend) -> None:
        if (
            scope.get("type") != "http"
            or scope.get("method") != "POST"
            or not _UPLOAD_PATH.fullmatch(scope.get("path", ""))
        ):
            await self.app(scope, receive, send)
            return

        settings = getattr(scope["app"].state, "config", None)
        limit = int(
            getattr(settings, "upload_max_request_bytes", DEFAULT_UPLOAD_MAX_REQUEST_BYTES)
        )
        headers = dict(scope.get("headers") or [])
        raw_length = headers.get(b"content-length")
        if raw_length is not None:
            try:
                content_length = int(raw_length)
            except (TypeError, ValueError):
                await _json_error(scope, receive, send, 400, "Invalid Content-Length header.")
                return
            if content_length < 0:
                await _json_error(scope, receive, send, 400, "Invalid Content-Length header.")
                return
            if content_length > limit:
                await _json_error(scope, receive, send, 413, "Upload request body is too large.")
                return

        received = 0
        response_started = False

        async def limited_receive() -> dict[str, Any]:
            nonlocal received
            message = await receive()
            if message.get("type") == "http.request":
                received += len(message.get("body") or b"")
                if received > limit:
                    raise _UploadBodyTooLarge
            return message

        async def tracked_send(message: dict[str, Any]) -> None:
            nonlocal response_started
            if message.get("type") == "http.response.start":
                response_started = True
            await send(message)

        try:
            await self.app(scope, limited_receive, tracked_send)
        except _UploadBodyTooLarge:
            if not response_started:
                await _json_error(scope, receive, send, 413, "Upload request body is too large.")


async def _json_error(
    scope: dict[str, Any],
    receive: ASGIReceive,
    send: ASGISend,
    status: int,
    message: str,
) -> None:
    body = json.dumps({"detail": message}, separators=(",", ":")).encode("utf-8")
    await send(
        {
            "type": "http.response.start",
            "status": status,
            "headers": [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(body)).encode("ascii")),
                (b"cache-control", b"no-store"),
                (b"connection", b"close"),
            ],
        }
    )
    await send({"type": "http.response.body", "body": body})


__all__ = ["DEFAULT_UPLOAD_MAX_REQUEST_BYTES", "UploadBodyLimitMiddleware"]
