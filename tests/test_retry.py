from __future__ import annotations

from types import SimpleNamespace

import pytest

from src.utils.retry import (
    call_with_retry,
    dashscope_call_with_retry,
    invoke_with_retry,
    is_retryable_connection_error,
)


def test_retryable_connection_marker_detection():
    assert is_retryable_connection_error(TimeoutError("connection timeout"))
    assert not is_retryable_connection_error(ValueError("bad input"))


def test_call_with_retry_retries_then_succeeds(monkeypatch):
    monkeypatch.setattr("src.utils.retry.time.sleep", lambda delay: None)
    attempts = {"count": 0}

    def operation():
        attempts["count"] += 1
        if attempts["count"] == 1:
            raise TimeoutError("temporary timeout")
        return "ok"

    assert call_with_retry(operation, max_retries=2, log_label="unit") == "ok"
    assert attempts["count"] == 2


def test_call_with_retry_does_not_retry_non_retryable():
    attempts = {"count": 0}

    def operation():
        attempts["count"] += 1
        raise ValueError("bad")

    with pytest.raises(ValueError):
        call_with_retry(operation, max_retries=3)
    assert attempts["count"] == 1


def test_all_model_retry_helpers_charge_only_actual_subsequent_attempts(monkeypatch):
    from http import HTTPStatus

    from src.backend.security import Principal, QuotaManager, usage_scope
    from src.utils import retry

    monkeypatch.setattr(retry.time, "sleep", lambda _delay: None)
    manager = QuotaManager()
    principal = Principal("metered")
    attempts = {"invoke": 0, "call": 0, "dashscope": 0}
    previous_retries = 0

    def flaky(name):
        attempts[name] += 1
        if attempts[name] == 1:
            raise TimeoutError("temporary connection timeout")
        return "ok"

    def assert_one_retry():
        nonlocal previous_retries
        events = manager._principal_windows[(None, "metered")].events
        total = sum(charge.retries for _now, charge in events)
        assert total - previous_retries == 1
        previous_retries = total

    class Chain:
        def invoke(self, _input):
            return flaky("invoke")

    class Client:
        def call(self, **_kwargs):
            flaky("dashscope")
            return SimpleNamespace(status_code=HTTPStatus.OK)

    with usage_scope(manager, principal):
        assert invoke_with_retry(Chain(), {}, max_retries=2, base_delay=0) == "ok"
        assert_one_retry()
        assert call_with_retry(lambda: flaky("call"), max_retries=2, base_delay=0) == "ok"
        assert_one_retry()
        assert dashscope_call_with_retry(Client(), {}, max_retries=2, base_delay=0)
        assert_one_retry()
        # This subsequent call succeeds on its first attempt and adds no charge.
        assert invoke_with_retry(Chain(), {}, max_retries=2, base_delay=0) == "ok"
        events = manager._principal_windows[(None, "metered")].events
        assert sum(charge.retries for _now, charge in events) == previous_retries
    assert attempts == {"invoke": 3, "call": 2, "dashscope": 2}


def test_retry_quota_error_propagates_without_another_attempt(monkeypatch):
    from src.backend.security import (
        Principal,
        QuotaBudget,
        QuotaLimits,
        QuotaManager,
        usage_scope,
    )
    from src.errors import QuotaExceededError

    monkeypatch.setattr("src.utils.retry.time.sleep", lambda _delay: None)
    manager = QuotaManager(
        QuotaLimits(
            principal=QuotaBudget(
                requests_per_minute=100,
                concurrent_calls=100,
                searches_per_minute=100,
                tokens_per_minute=100,
                tool_calls_per_minute=100,
                retries_per_minute=1,
                cost_units_per_minute=100,
            )
        )
    )
    attempts = {"count": 0}

    def operation():
        attempts["count"] += 1
        raise TimeoutError("temporary connection timeout")

    with usage_scope(manager, Principal("metered")):
        with pytest.raises(QuotaExceededError):
            call_with_retry(operation, max_retries=3, base_delay=0)
    # One actual retry fits the budget; the second subsequent attempt is denied.
    assert attempts["count"] == 2
