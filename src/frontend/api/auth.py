"""Trusted API-key authentication and principal assignment dependencies."""

from __future__ import annotations

import hashlib
import hmac
import os
import time

from fastapi import HTTPException, Request, status

from src.backend.security import Principal
from src.config.environments import UnknownEnvironmentError, active_environment


def _configured_api_key(request: Request) -> str:
    settings = getattr(request.app.state, "config", None)
    settings_key = getattr(settings, "api_key", "") if settings is not None else ""
    return (settings_key or os.getenv("API_KEY", "")).strip()


def _configured_principal(request: Request) -> Principal:
    settings = getattr(request.app.state, "config", None)
    principal_id = getattr(settings, "api_principal_id", "api-key-client")
    tenant_value = getattr(settings, "api_tenant_id", "")
    tenant_id = str(tenant_value or "").strip() or None
    return Principal(principal_id=str(principal_id or "api-key-client"), tenant_id=tenant_id)


_PROTECTED_ENVIRONMENTS = frozenset({"production", "staging"})
UI_AUTH_COOKIE_NAME = "chat_ui_auth"
UI_AUTH_MAX_AGE_SECONDS = 8 * 60 * 60
_UI_AUTH_PURPOSE = b"langgraph-rag-chat-ui-v1"


def build_ui_auth_token(expected_key: str, *, now: int | None = None) -> str:
    """Create a short-lived signed UI token without storing the API key in it."""

    expiry = int(time.time() if now is None else now) + UI_AUTH_MAX_AGE_SECONDS
    payload = str(expiry).encode("ascii")
    signature = hmac.new(expected_key.encode("utf-8"), _UI_AUTH_PURPOSE + payload, hashlib.sha256)
    return f"{expiry}.{signature.hexdigest()}"


def is_valid_ui_auth_token(token: str, expected_key: str, *, now: int | None = None) -> bool:
    """Validate expiry and signature using constant-time secret comparison."""

    if not token or not expected_key:
        return False
    expiry_text, separator, supplied_signature = token.partition(".")
    if not separator or not expiry_text.isdigit():
        return False
    expiry = int(expiry_text)
    current = int(time.time() if now is None else now)
    if expiry < current:
        return False
    payload = expiry_text.encode("ascii")
    expected = hmac.new(expected_key.encode("utf-8"), _UI_AUTH_PURPOSE + payload, hashlib.sha256)
    return hmac.compare_digest(supplied_signature, expected.hexdigest())


def ui_auth_cookie_is_secure() -> bool:
    """Use Secure cookies outside local development/testing."""

    try:
        return active_environment() in _PROTECTED_ENVIRONMENTS
    except UnknownEnvironmentError:
        return True


def require_principal(request: Request) -> Principal:
    """Authenticate the request and return only server-configured identity.

    Caller-provided request fields and arbitrary identity headers are never
    consulted, so they cannot override the trusted authentication boundary.

    Fail closed when no API key is configured in a protected environment
    (production or staging): an unauthenticated deployment is a server
    misconfiguration, not a reason to serve anonymous traffic.
    """

    expected_key = _configured_api_key(request)
    if not expected_key:
        try:
            environment = active_environment()
        except UnknownEnvironmentError as exc:
            # An unrecognized RAG_ENV is a server misconfiguration. Fail closed
            # rather than guessing whether anonymous access is acceptable.
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=f"Server misconfigured: {exc}",
            ) from exc
        if environment in _PROTECTED_ENVIRONMENTS:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="API key authentication is required but not configured.",
            )
        return _configured_principal(request)
    header = request.headers.get("Authorization", "")
    if header:
        scheme, _, supplied_key = header.partition(" ")
        is_valid = (
            scheme.lower() == "bearer"
            and bool(supplied_key)
            and hmac.compare_digest(supplied_key.strip(), expected_key)
        )
        if not is_valid:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Missing or invalid API key.",
                headers={"WWW-Authenticate": "Bearer"},
            )
        return _configured_principal(request)

    # Browser login uses a signed, expiring HttpOnly cookie. A malformed or
    # expired cookie follows the same non-disclosing 401 path as a bad bearer.
    if is_valid_ui_auth_token(request.cookies.get(UI_AUTH_COOKIE_NAME, ""), expected_key):
        return _configured_principal(request)
    raise HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Missing or invalid API key.",
        headers={"WWW-Authenticate": "Bearer"},
    )


def require_api_key(request: Request) -> None:
    """Backward-compatible guard for endpoints that do not consume identity."""

    require_principal(request)


def require_admin_api_key(request: Request) -> Principal:
    """Fail closed when no authenticated administrative boundary is configured."""

    if not _configured_api_key(request):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Not found.")
    return require_principal(request)


__all__ = [
    "UI_AUTH_COOKIE_NAME",
    "UI_AUTH_MAX_AGE_SECONDS",
    "build_ui_auth_token",
    "is_valid_ui_auth_token",
    "require_admin_api_key",
    "require_api_key",
    "require_principal",
    "ui_auth_cookie_is_secure",
]
