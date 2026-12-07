"""Context-local, incremental charging for actual model and tool activity."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar, Token
from dataclasses import dataclass, replace
from collections.abc import Iterator

from .identity import Principal
from .quotas import QuotaCharge, QuotaManager, estimated_cost_units


@dataclass(frozen=True, slots=True)
class _UsageScope:
    manager: QuotaManager
    principal: Principal


_CURRENT_SCOPE: ContextVar[_UsageScope | None] = ContextVar("quota_usage_scope", default=None)


@contextmanager
def usage_scope(manager: QuotaManager, principal: Principal) -> Iterator[None]:
    """Bind incremental charging to one request and its worker-thread copies."""

    token = _CURRENT_SCOPE.set(_UsageScope(manager=manager, principal=principal))
    try:
        yield
    finally:
        _CURRENT_SCOPE.reset(token)


def activate_usage_scope(manager: QuotaManager, principal: Principal) -> Token[_UsageScope | None]:
    """Set a usage scope explicitly for callers that manage their own context."""

    return _CURRENT_SCOPE.set(_UsageScope(manager=manager, principal=principal))


def reset_usage_scope(token: Token[_UsageScope | None]) -> None:
    """Restore the scope that was active before ``activate_usage_scope``."""

    _CURRENT_SCOPE.reset(token)


def charge_usage(
    *,
    tokens: int = 0,
    tool_calls: int = 0,
    retries: int = 0,
    commit: bool = True,
    settle: bool = False,
) -> None:
    """Preflight or account for work inside a metered request.

    ``QuotaCharge.requests`` is deliberately zero: admission was charged when the
    HTTP operation started. ``commit=False`` checks without recording usage.
    ``settle=True`` records already-consumed model usage after invocation, even
    when it exceeds a limit; the next preflight then rejects further activity.
    Other increments use an atomic pre-call charge with an immediately released
    concurrency lease. Outside a request scope this function deliberately no-ops.
    """

    if tokens == tool_calls == retries == 0 and commit:
        return
    scope = _CURRENT_SCOPE.get()
    if scope is None:
        return
    charge = QuotaCharge(
        requests=0,
        tokens=tokens,
        tool_calls=tool_calls,
        retries=retries,
        cost_units=0,
    )
    charge = replace(charge, cost_units=estimated_cost_units(charge))
    if settle:
        scope.manager.record_usage(scope.principal, charge)
        return
    with scope.manager.acquire(scope.principal, charge, commit=commit):
        pass


__all__ = [
    "activate_usage_scope",
    "charge_usage",
    "reset_usage_scope",
    "usage_scope",
]
