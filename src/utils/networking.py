from __future__ import annotations

import logging
import os
import ssl
from typing import Any, cast

from src.errors import ConfigurationError

logger = logging.getLogger(__name__)

DEFAULT_DASHSCOPE_HTTP_BASE_URL = "https://dashscope.aliyuncs.com/api/v1"
DEFAULT_USER_AGENT = "only-subscribers/1.0"


def configure_ssl_from_env() -> None:
    """Apply the local SSL-debug override, never in staging or production.

    This check must run before *any* environment or SSL mutation. Graph modules
    historically call this during import; ``load_settings`` calls it again after
    loading .env so values supplied there cannot bypass the production gate.
    """

    if os.getenv("DISABLE_SSL_VERIFY", "").strip().lower() != "true":
        return

    # Import lazily: config.loader imports this networking module, so importing
    # the environment helper at module initialization would create a cycle.
    from src.config.environments import active_environment

    environment = active_environment()
    if environment in {"production", "staging"}:
        raise ConfigurationError(
            f"DISABLE_SSL_VERIFY=true is forbidden in {environment}. "
            "Install a trusted CA certificate or remove the override."
        )

    os.environ["REQUESTS_CA_BUNDLE"] = ""
    os.environ["CURL_CA_BUNDLE"] = ""
    try:
        ssl._create_default_https_context = cast(Any, ssl._create_unverified_context)
        logger.warning(
            "TLS certificate verification is DISABLED process-wide via "
            "DISABLE_SSL_VERIFY=true — debug use only, never enable in "
            "staging/production."
        )
    except Exception as exc:
        logger.warning("Could not disable SSL verification: %s", exc)


def parse_dashscope_base_url(raw_value: str | None) -> str:
    value = (raw_value or "").strip().rstrip("/")
    if not value:
        return ""
    if not value.startswith(("http://", "https://")):
        raise RuntimeError(
            f"DASHSCOPE_HTTP_BASE_URL must start with http:// or https://. Got: {value!r}"
        )
    return value


def configure_dashscope_base_url(base_url: str) -> None:
    """Apply DashScope base URL to environment and SDK global settings."""

    if base_url:
        os.environ["DASHSCOPE_HTTP_BASE_URL"] = base_url
        effective_url = base_url
    else:
        os.environ.pop("DASHSCOPE_HTTP_BASE_URL", None)
        effective_url = DEFAULT_DASHSCOPE_HTTP_BASE_URL

    try:
        import dashscope

        dashscope.base_http_api_url = effective_url
    except Exception:
        pass


def ensure_user_agent() -> None:
    os.environ.setdefault("USER_AGENT", DEFAULT_USER_AGENT)
