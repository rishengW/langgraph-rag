from __future__ import annotations

import logging
import re
from collections.abc import Callable, Sequence
from datetime import date
from typing import Any

from langchain_core.messages import BaseMessage
from langchain_core.output_parsers import StrOutputParser

from src.config import Settings
from src.utils.retry import invoke_with_retry

from ...llm.prompts import CONDENSE_PROMPT
from ..timing import timed_llm_call
from .common import (
    _truncate_context_text,
    bounded_chat_messages,
    cached_builder,
    new_chat_model,
)

logger = logging.getLogger(__name__)

_CONTEXT_REFERENCE_RE = re.compile(
    r"\b(?:it|its|they|them|their|this|that|these|those|he|him|his|she|her|hers|"
    r"there|former|latter|same|above|previous|earlier)\b",
    re.IGNORECASE,
)
_ELLIPTICAL_START_RE = re.compile(
    r"^\s*(?:(?:what|how)\s+about\b|and\b|but\b|tell\s+me\s+more\b|"
    r"go\s+on\b|continue\b|elaborate\b)",
    re.IGNORECASE,
)
_STANDALONE_START_RE = re.compile(
    r"^\s*(?:who|what|when|where|why|how|which|is|are|was|were|do|does|did|"
    r"can|could|should|would|will|compare|explain|describe|tell|list|show|find)\b",
    re.IGNORECASE,
)


def format_history(messages: Sequence[BaseMessage]) -> str:
    """Render prior human/assistant turns as a compact transcript."""

    lines: list[str] = []
    for msg in messages:
        role = getattr(msg, "type", None) or msg.__class__.__name__.lower()
        content = getattr(msg, "content", None)
        if not content:
            continue
        if role in ("tool", "function"):
            continue
        if role.startswith("human") or role == "user":
            lines.append(f"User: {content}")
        elif role.startswith("ai") or role == "assistant":
            lines.append(f"Assistant: {content}")
    return "\n".join(lines) if lines else "(no prior turns)"


def latest_user_index(messages: Sequence[BaseMessage]) -> int:
    """Return the index of the most recent human/user message."""

    for index in range(len(messages) - 1, -1, -1):
        msg = messages[index]
        role = getattr(msg, "type", None) or msg.__class__.__name__.lower()
        if role.startswith("human") or role == "user":
            return index
    return 0


def needs_condensation(question: str) -> bool:
    """Return whether a follow-up visibly depends on prior conversation."""

    text = (question or "").strip()
    if not text:
        return False
    if _CONTEXT_REFERENCE_RE.search(text) or _ELLIPTICAL_START_RE.search(text):
        return True

    words = re.findall(r"[\w'-]+", text, flags=re.UNICODE)
    return bool(
        words
        and len(words) <= 8
        and not text.endswith("?")
        and not _STANDALONE_START_RE.match(text)
    )


def condense_followup_question(
    messages: Sequence[BaseMessage],
    latest_text: str,
    settings: Settings,
    *,
    model: Any = None,
) -> str:
    """Rewrite a follow-up turn into a standalone question using prior turns.

    Shared by the in-graph ``condense`` node and the chat web-search refresh
    step so both contextualize a vague follow-up (e.g. "Argentina and Jordan",
    "group stage not knockout") against the conversation history before it
    drives a search. Returns ``latest_text`` unchanged when there is no prior
    history or the LLM call fails (passthrough fallback). ``model`` lets a
    caller that already built a chat model reuse it across turns.
    """

    if not needs_condensation(latest_text):
        return latest_text

    question_budget = max(1, settings.chat_context_max_chars // 2)
    prompt_question = _truncate_context_text(latest_text, question_budget)
    history_messages = bounded_chat_messages(
        messages,
        max_turns=settings.chat_context_max_turns,
        max_chars=max(1, settings.chat_context_max_chars - len(prompt_question)),
    )
    if not history_messages:
        return latest_text

    history_text = format_history(history_messages)
    if history_text == "(no prior turns)":
        return latest_text

    dated_prompt = CONDENSE_PROMPT.partial(current_date=date.today().isoformat())
    llm = model if model is not None else new_chat_model(settings)
    chain = dated_prompt | llm | StrOutputParser()
    try:
        standalone = timed_llm_call(
            "condense",
            settings,
            lambda: invoke_with_retry(
                chain,
                {"history": history_text, "question": prompt_question},
                max_retries=settings.dashscope_max_retries,
            ),
            prompt_chars=len(history_text) + len(prompt_question),
        )
        return (standalone or "").strip() or latest_text
    except Exception as exc:
        logger.error("Follow-up condense error; using raw question: %s", exc)
        return latest_text


def condense_question_factory(settings: Settings) -> Callable[[dict[str, Any]], dict[str, Any]]:
    """Condense the latest chat turn into a standalone question."""

    condense_llm = cached_builder(lambda: new_chat_model(settings))

    def condense_question(state: dict[str, Any]) -> dict[str, Any]:
        logger.info("CONDENSE QUESTION")
        messages = list(state["messages"])
        if not messages:
            return {"current_question": "", "current_question_index": 0}

        latest_idx = latest_user_index(messages)
        latest_msg = messages[latest_idx]
        latest_text = getattr(latest_msg, "content", str(latest_msg))

        history = messages[:latest_idx]
        if not history:
            return {
                "current_question": latest_text,
                "current_question_index": latest_idx,
                "rewrite_count": 0,
            }

        standalone = condense_followup_question(
            history, latest_text, settings, model=condense_llm()
        )
        logger.info("Condensed question: %r", standalone)
        return {
            "current_question": standalone,
            "current_question_index": latest_idx,
            "rewrite_count": 0,
        }

    return condense_question
