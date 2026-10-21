"""Tests for the validated RAG_ENV environment enum."""

from __future__ import annotations

import pytest
from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient

from src.config.environments import (
    DEFAULT_ENVIRONMENT,
    KNOWN_ENVIRONMENTS,
    UnknownEnvironmentError,
    active_environment,
)
from src.config.loader import load_selected_yaml_config
from src.frontend.api.auth import require_principal


@pytest.mark.parametrize("environment", sorted(KNOWN_ENVIRONMENTS))
def test_active_environment_accepts_known_values(
    monkeypatch: pytest.MonkeyPatch, environment: str
) -> None:
    monkeypatch.setenv("RAG_ENV", environment)
    assert active_environment() == environment


@pytest.mark.parametrize("raw", ["", "   "])
def test_active_environment_blank_falls_back_to_default(
    monkeypatch: pytest.MonkeyPatch, raw: str
) -> None:
    monkeypatch.setenv("RAG_ENV", raw)
    assert active_environment() == DEFAULT_ENVIRONMENT


def test_active_environment_unset_falls_back_to_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("RAG_ENV", raising=False)
    assert active_environment() == DEFAULT_ENVIRONMENT


def test_active_environment_normalizes_case_and_whitespace(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("RAG_ENV", "  Production ")
    assert active_environment() == "production"


@pytest.mark.parametrize("raw", ["prodution", "dev", "../../secrets", "..\\..\\secrets"])
def test_active_environment_rejects_unknown_values(
    monkeypatch: pytest.MonkeyPatch, raw: str
) -> None:
    monkeypatch.setenv("RAG_ENV", raw)
    with pytest.raises(UnknownEnvironmentError, match="Unknown RAG_ENV"):
        active_environment()


def test_loader_rejects_path_traversal_via_rag_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """RAG_ENV can no longer interpolate an escaping path into config loading."""

    monkeypatch.setenv("RAG_ENV", "../../secrets")
    with pytest.raises(UnknownEnvironmentError):
        load_selected_yaml_config()


def _mini_app() -> FastAPI:
    app = FastAPI()

    @app.get("/protected")
    async def protected(principal: object = Depends(require_principal)) -> dict[str, str]:
        return {"principal": principal.principal_id}

    return app


def test_auth_fails_closed_on_unknown_rag_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """A misspelled RAG_ENV must not silently downgrade to anonymous access."""

    monkeypatch.setenv("RAG_ENV", "prodution")
    monkeypatch.delenv("API_KEY", raising=False)

    with TestClient(_mini_app(), raise_server_exceptions=False) as client:
        response = client.get("/protected")

    assert response.status_code == 503
    assert "misconfigured" in response.json()["detail"].lower()
