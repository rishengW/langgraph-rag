"""Regression tests for actual, incremental model and tool quota accounting."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.tools import tool

from src.backend.application import (
    ChatApplicationService,
    TurnExecutionDependencies,
    TurnExecutionService,
    TurnRequest,
    TurnResult,
)
from src.backend.application.chat_service import _turn_charge
from src.backend.graph.events import DoneEvent
from src.backend.graph.timing import llm_usage_tokens, timed_llm_call
from src.backend.mcp import ToolExecutionPipeline, ToolPolicyError, descriptor_from_tool
from src.backend.security import (
    Principal,
    QuotaBudget,
    QuotaCharge,
    QuotaLimits,
    QuotaManager,
    ResourceOwner,
    charge_usage,
    usage_scope,
)
from src.backend.sessions import ChatSession
from src.errors import QuotaExceededError


def _budget(**overrides: int) -> QuotaBudget:
    values = {
        "requests_per_minute": 100,
        "concurrent_calls": 100,
        "searches_per_minute": 100,
        "tokens_per_minute": 100,
        "tool_calls_per_minute": 100,
        "retries_per_minute": 100,
        "cost_units_per_minute": 10_000,
    }
    values.update(overrides)
    return QuotaBudget(**values)


def _quotas(**overrides: int) -> QuotaManager:
    budget = _budget(**overrides)
    return QuotaManager(QuotaLimits(principal=budget, tenant=budget))


def _charges(manager: QuotaManager, principal: Principal) -> list[QuotaCharge]:
    key = (principal.tenant_id, principal.principal_id)
    window = manager._principal_windows.get(key)  # noqa: SLF001 - verify committed events
    return [] if window is None else [charge for _now, charge in window.events]


def _total(manager: QuotaManager, principal: Principal, field: str) -> int:
    return sum(getattr(charge, field) for charge in _charges(manager, principal))


def test_admission_does_not_reserve_model_tool_or_retry_work() -> None:
    charge = _turn_charge(searches=2)
    assert charge.requests == 1
    assert charge.searches == 2
    assert (charge.tokens, charge.tool_calls, charge.retries) == (0, 0, 0)


def test_repeated_preflight_does_not_commit_usage() -> None:
    principal = Principal("metered")
    manager = _quotas(tokens_per_minute=10)
    with usage_scope(manager, principal):
        for _ in range(3):
            charge_usage(tokens=9, commit=False)
        assert _charges(manager, principal) == []
        charge_usage(tokens=9)
        with pytest.raises(QuotaExceededError):
            charge_usage(tokens=2, commit=False)
    assert _total(manager, principal, "requests") == 0
    assert _total(manager, principal, "tokens") == 9


def test_settled_model_usage_is_never_dropped_and_blocks_next_call() -> None:
    principal = Principal("metered")
    manager = _quotas(tokens_per_minute=10)
    result = SimpleNamespace(content="answer", usage_metadata={"total_tokens": 17})
    with usage_scope(manager, principal):
        # The input estimate fits before invocation; actual provider usage does not.
        returned = timed_llm_call("agent", object(), lambda: result, prompt_chars=8)
        assert returned is result
        assert _total(manager, principal, "tokens") == 17
        with pytest.raises(QuotaExceededError):
            charge_usage(tool_calls=1)
    assert _total(manager, principal, "tool_calls") == 0


def test_model_preflight_rejects_before_provider_invocation() -> None:
    principal = Principal("metered")
    manager = _quotas(tokens_per_minute=4)
    invoked = False

    def invoke() -> None:
        nonlocal invoked
        invoked = True

    with usage_scope(manager, principal):
        with pytest.raises(QuotaExceededError):
            timed_llm_call("agent", object(), invoke, prompt_chars=40)
    assert invoked is False
    assert _charges(manager, principal) == []


@pytest.mark.parametrize(
    ("result", "expected"),
    [
        (SimpleNamespace(usage_metadata={"input_tokens": 7, "output_tokens": 5}), 12),
        (SimpleNamespace(usage_metadata={"total_tokens": 0}), 0),
        (
            SimpleNamespace(
                response_metadata={
                    "token_usage": {"prompt_tokens": 3, "completion_tokens": 4}
                }
            ),
            7,
        ),
        (SimpleNamespace(content="abcd"), 5),
    ],
)
def test_provider_usage_precedes_bounded_character_estimation(
    result: object, expected: int
) -> None:
    assert llm_usage_tokens(result, prompt_chars=16, answer_chars=4) == expected


@tool
def quota_echo(text: str) -> str:
    """Return text for quota tests."""

    return text


def test_tool_pipeline_charges_once_and_quota_error_is_not_wrapped() -> None:
    principal = Principal("metered")
    manager = _quotas(tool_calls_per_minute=1)
    pipeline = ToolExecutionPipeline()
    descriptor = descriptor_from_tool(quota_echo, source="builtin", risk_level="read")
    try:
        with usage_scope(manager, principal):
            assert (
                pipeline.execute(
                    quota_echo, descriptor, {"text": "once"}, config=None, generation=1
                )
                == "once"
            )
            with pytest.raises(QuotaExceededError):
                pipeline.execute(
                    quota_echo, descriptor, {"text": "twice"}, config=None, generation=1
                )
    finally:
        pipeline.close()
    assert _total(manager, principal, "tool_calls") == 1


def test_local_tool_rejection_is_not_charged_as_an_invocation() -> None:
    principal = Principal("metered")
    manager = _quotas()
    pipeline = ToolExecutionPipeline()
    descriptor = descriptor_from_tool(quota_echo, source="builtin", risk_level="read")
    try:
        with usage_scope(manager, principal):
            with pytest.raises(ToolPolicyError):
                pipeline.execute(
                    quota_echo, descriptor, {"unexpected": "invalid"}, config=None, generation=1
                )
        assert _total(manager, principal, "tool_calls") == 0
    finally:
        pipeline.close()


class _Lifecycle:
    def __init__(self, session: ChatSession) -> None:
        self.session = session

    def searches_for_turn(self, _session: ChatSession) -> int:
        return 0

    def require_session(self, _thread_id: str, _principal: Principal) -> ChatSession:
        return self.session

    async def refresh(self, session: ChatSession, _message: str) -> ChatSession:
        return session


class _MeteredGraph:
    def __init__(self) -> None:
        self.messages: list[object] = []

    def get_state(self, _config: object) -> object:
        return SimpleNamespace(values={"messages": list(self.messages)})

    @staticmethod
    def _perform_actual_work() -> AIMessage:
        charge_usage(tool_calls=1)
        return timed_llm_call(
            "agent",
            object(),
            lambda: AIMessage(
                content="metered answer",
                usage_metadata={
                    "input_tokens": 8,
                    "output_tokens": 5,
                    "total_tokens": 13,
                },
            ),
            prompt_chars=400,
        )

    def invoke(self, inputs: dict[str, Any], _config: object) -> dict[str, Any]:
        self.messages.extend(inputs["messages"])
        answer = self._perform_actual_work()
        self.messages.append(answer)
        return {"messages": list(self.messages)}

    def stream(self, inputs: dict[str, Any], **_kwargs: object):
        self.messages.extend(inputs["messages"])
        answer = self._perform_actual_work()
        self.messages.append(answer)
        yield {"agent": {"messages": [answer]}}


def _application(mock_settings: object, manager: QuotaManager) -> ChatApplicationService:
    session = ChatSession(
        thread_id="metered-thread",
        graph=_MeteredGraph(),
        settings=mock_settings,  # type: ignore[arg-type]
        owner=ResourceOwner.from_principal(Principal("metered")),
    )
    turns = TurnExecutionService(
        TurnExecutionDependencies(
            build_inputs=lambda _session, message: {
                "messages": [HumanMessage(content=message)]
            }
        )
    )
    return ChatApplicationService(
        lifecycle=_Lifecycle(session),  # type: ignore[arg-type]
        turns=turns,
        quotas=manager,
    )


@pytest.mark.parametrize("streaming", [False, True])
def test_application_workers_inherit_exactly_one_usage_scope(
    mock_settings: object, streaming: bool
) -> None:
    manager = _quotas()
    application = _application(mock_settings, manager)
    request = TurnRequest("metered-thread", "hello", principal=Principal("metered"))

    async def run() -> None:
        if streaming:
            events = [event async for event in application.stream_turn(request)]
            assert isinstance(events[-1], DoneEvent)
        else:
            result = await application.complete_turn(request)
            assert result.error is None
            assert result == TurnResult(
                thread_id="metered-thread",
                answer="metered answer",
                request_id=request.request_id,
            )

    asyncio.run(run())
    principal = Principal("metered")
    assert _total(manager, principal, "requests") == 1
    assert _total(manager, principal, "tool_calls") == 1
    # The 100-token preflight is not charged in addition to actual provider usage.
    assert _total(manager, principal, "tokens") == 13
    assert _total(manager, principal, "retries") == 0
    assert len(_charges(manager, principal)) == 3
