"""Fail-closed tests for the local-only TLS verification override."""

from __future__ import annotations

import ssl
from pathlib import Path

import pytest

from src.config import load_settings
from src.errors import ConfigurationError
from src.utils import networking


@pytest.fixture(autouse=True)
def restore_ssl_context():
    original = ssl._create_default_https_context
    yield
    ssl._create_default_https_context = original


@pytest.mark.parametrize("environment", ["production", "staging"])
def test_tls_override_is_rejected_before_any_process_mutation(
    monkeypatch: pytest.MonkeyPatch, environment: str
) -> None:
    original_context = ssl._create_default_https_context
    monkeypatch.setenv("RAG_ENV", environment)
    monkeypatch.setenv("DISABLE_SSL_VERIFY", "true")
    monkeypatch.setenv("REQUESTS_CA_BUNDLE", "requests-ca.pem")
    monkeypatch.setenv("CURL_CA_BUNDLE", "curl-ca.pem")

    with pytest.raises(ConfigurationError, match="forbidden"):
        networking.configure_ssl_from_env()

    assert ssl._create_default_https_context is original_context
    assert networking.os.environ["REQUESTS_CA_BUNDLE"] == "requests-ca.pem"
    assert networking.os.environ["CURL_CA_BUNDLE"] == "curl-ca.pem"


@pytest.mark.parametrize("environment", ["development", "testing"])
def test_tls_override_remains_available_for_local_troubleshooting(
    monkeypatch: pytest.MonkeyPatch, environment: str
) -> None:
    monkeypatch.setenv("RAG_ENV", environment)
    monkeypatch.setenv("DISABLE_SSL_VERIFY", "  TRUE ")
    monkeypatch.setenv("REQUESTS_CA_BUNDLE", "requests-ca.pem")
    monkeypatch.setenv("CURL_CA_BUNDLE", "curl-ca.pem")

    networking.configure_ssl_from_env()

    assert ssl._create_default_https_context is ssl._create_unverified_context
    assert networking.os.environ["REQUESTS_CA_BUNDLE"] == ""
    assert networking.os.environ["CURL_CA_BUNDLE"] == ""


@pytest.mark.parametrize("raw", ["false", "1", "yes", "", "  "])
def test_non_true_override_values_do_not_disable_verification(
    monkeypatch: pytest.MonkeyPatch, raw: str
) -> None:
    original_context = ssl._create_default_https_context
    monkeypatch.setenv("RAG_ENV", "production")
    monkeypatch.setenv("DISABLE_SSL_VERIFY", raw)

    networking.configure_ssl_from_env()

    assert ssl._create_default_https_context is original_context


def test_load_settings_rechecks_gate_after_loading_dotenv(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A graph imported before .env was read must not bypass the later gate."""

    env_file = tmp_path / "settings.env"
    env_file.write_text(
        "RAG_ENV=production\nDISABLE_SSL_VERIFY=true\nDASHSCOPE_API_KEY=test-key\n",
        encoding="utf-8",
    )
    monkeypatch.delenv("RAG_ENV", raising=False)
    monkeypatch.delenv("DISABLE_SSL_VERIFY", raising=False)
    monkeypatch.setenv("REQUESTS_CA_BUNDLE", "requests-ca.pem")
    original_context = ssl._create_default_https_context
    # python-dotenv mutates os.environ outside monkeypatch. Record these values
    # as well so production settings do not leak into subsequent test cases.
    monkeypatch.setenv("DASHSCOPE_API_KEY", "original-test-key")

    # python-dotenv mutates os.environ outside monkeypatch. Remove values that
    # were absent before its recorded deletions so later tests cannot inherit
    # production authentication or the local-only TLS override.
    try:
        with pytest.raises(ConfigurationError, match="production"):
            load_settings(env_file=env_file)
    finally:
        networking.os.environ.pop("RAG_ENV", None)
        networking.os.environ.pop("DISABLE_SSL_VERIFY", None)

    assert ssl._create_default_https_context is original_context
    assert networking.os.environ["REQUESTS_CA_BUNDLE"] == "requests-ca.pem"
