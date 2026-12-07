"""Shared, dependency-free redaction for operational text and error messages."""

from __future__ import annotations

import re
from typing import Any

REDACTED = "[REDACTED]"
REDACTION_FAILED = "[error details redacted]"

_SECRET_KEY_FRAGMENT = (
    r"(?:api[_ -]?key|authorization|bearer|access[_ -]?token|"
    r"refresh[_ -]?token|client[_ -]?secret|password|passwd|secret|token)"
)
_SECRET_ASSIGNMENT = re.compile(
    rf"(?i)(?P<key>(?<![A-Za-z0-9])(?:[A-Za-z_][\w.-]*?)?{_SECRET_KEY_FRAGMENT})"
    r"(?P<separator>\s*[\"']?\s*[:=]\s*|\s+)"
    r"(?P<value>(?:bearer\s+)?(?:\"[^\"]*\"|'[^']*'|[^\s,;\"'&]+))"
)
_BEARER_VALUE = re.compile(r"(?i)\bbearer\s+[a-z0-9._~+/=-]+")
_URL_CREDENTIALS = re.compile(r"(?i)(https?://)[^/@\s]+@")
_SECRET_QUERY = re.compile(
    r"(?i)([?&](?:[a-z_][\w.-]*?)?(?:api[_-]?key|access[_-]?token|"
    r"refresh[_-]?token|client[_-]?secret|password|secret|token)=)[^&#\s]+"
)
_SK_TOKEN = re.compile(r"(?i)\bsk-[a-z0-9_-]{16,}")
_AWS_ACCESS_KEY_ID = re.compile(r"\b(?:AKIA|ASIA)[A-Z0-9]{16}\b")


def _replace_assignment(match: re.Match[str]) -> str:
    raw_value = match.group("value")
    if (
        len(raw_value) >= 2
        and raw_value[0] in {"\"", "'"}
        and raw_value[-1] == raw_value[0]
    ):
        replacement = f"{raw_value[0]}{REDACTED}{raw_value[0]}"
    else:
        replacement = REDACTED
    return f"{match.group('key')}{match.group('separator')}{replacement}"


def redact_sensitive_text(value: Any) -> str:
    """Redact common credential shapes without ever returning the input on failure.

    This is intended for logs, not for perfectly parsing every possible secret.
    Structured tool mappings are additionally protected by their sensitive-key
    sanitizer in ``backend.mcp.policy``.
    """

    try:
        text = str(value or "")
    except Exception:
        return REDACTION_FAILED
    if not text:
        return ""
    try:
        redacted = _SECRET_ASSIGNMENT.sub(_replace_assignment, text)
        redacted = _BEARER_VALUE.sub("Bearer [REDACTED]", redacted)
        redacted = _URL_CREDENTIALS.sub(r"\1[REDACTED]@", redacted)
        redacted = _SECRET_QUERY.sub(lambda match: f"{match.group(1)}{REDACTED}", redacted)
        redacted = _SK_TOKEN.sub(REDACTED, redacted)
        return _AWS_ACCESS_KEY_ID.sub(REDACTED, redacted)
    except Exception:
        return REDACTION_FAILED


__all__ = ["REDACTED", "REDACTION_FAILED", "redact_sensitive_text"]
