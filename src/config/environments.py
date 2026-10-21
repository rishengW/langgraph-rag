"""Validated RAG_ENV environment names.

RAG_ENV drives two security-relevant decisions:

* which YAML overlay file is loaded (``config/{environment}.yaml``), and
* whether the API auth boundary fails closed (production/staging) or allows
  anonymous local access (everything else).

Both consumers therefore share this single closed enum. An unknown value —
typo like ``prodution``, or a hostile path-fragment like ``../../secrets`` —
is a hard error at startup instead of a silent security downgrade.
"""

from __future__ import annotations

import os

KNOWN_ENVIRONMENTS = frozenset({"development", "testing", "staging", "production"})
DEFAULT_ENVIRONMENT = "development"


class UnknownEnvironmentError(ValueError):
    """RAG_ENV is set to a value outside the known environment enum."""


def active_environment(environ: dict[str, str] | None = None) -> str:
    """Return the validated active environment name.

    An unset or blank RAG_ENV falls back to the default (local development).
    Anything outside ``KNOWN_ENVIRONMENTS`` raises — never silently.
    """

    source = os.environ if environ is None else environ
    raw = source.get("RAG_ENV", "").strip().lower()
    if not raw:
        return DEFAULT_ENVIRONMENT
    if raw not in KNOWN_ENVIRONMENTS:
        raise UnknownEnvironmentError(
            f"Unknown RAG_ENV {raw!r}; expected one of {sorted(KNOWN_ENVIRONMENTS)}"
        )
    return raw


__all__ = [
    "DEFAULT_ENVIRONMENT",
    "KNOWN_ENVIRONMENTS",
    "UnknownEnvironmentError",
    "active_environment",
]
