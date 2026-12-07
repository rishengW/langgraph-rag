"""LangChain tool adapter for live web-search domain providers."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import replace
from typing import TYPE_CHECKING

from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool, StructuredTool
from pydantic import BaseModel, Field

from ..web_search.discovery import discover_search_results_from_web
from ..web_search.protocol import RankedSearchResult, WebSearchProvider

if TYPE_CHECKING:
    from src.config import Settings


WebSearchDiscovery = Callable[
    [str, "Settings", WebSearchProvider | None],
    Sequence[str | RankedSearchResult],
]


class WebSearchInput(BaseModel):
    """Input schema for the live web search tool."""

    query: str = Field(..., description="Search query to send to the live web provider.")
    max_results: int | None = Field(
        default=None,
        ge=1,
        le=50,
        description="Optional provider result limit for this search.",
    )


def build_web_search_tool(
    settings: Settings,
    *,
    provider: WebSearchProvider | None = None,
    discovery: WebSearchDiscovery = discover_search_results_from_web,
) -> BaseTool:
    """Create a LangChain tool that returns provider-ranked live web URLs."""

    def _run_web_search(
        query: str,
        max_results: int | None = None,
        config: RunnableConfig = None,  # type: ignore[assignment]
    ) -> tuple[str, dict[str, object]]:
        search_settings = _settings_for_limit(settings, max_results)
        deadline_at = _deadline_from_config(config)
        discovery_kwargs = {"deadline_at": deadline_at} if deadline_at is not None else {}
        try:
            discovered = list(discovery(query, search_settings, provider, **discovery_kwargs))
        except TypeError as exc:
            if not discovery_kwargs or "deadline_at" not in str(exc):
                raise
            # Third-party discovery callables keep the historical three-arg
            # signature. Only retry for the unsupported new optional keyword.
            discovered = list(discovery(query, search_settings, provider))
        results = _coerce_ranked_results(discovered)
        urls = [result.url for result in results]
        artifact: dict[str, object] = {
            "query": query,
            "results": [result.as_dict() for result in results],
        }
        return format_web_search_results(query, urls), artifact

    return StructuredTool.from_function(
        func=_run_web_search,
        name="live_web_search",
        description=(
            "Search the live web for current, time-sensitive, or explicitly "
            "source-verifiable information that cannot be answered reliably "
            "from the conversation or stable knowledge. Use it for recent "
            "events, current versions/prices/availability, or open-ended "
            "research across multiple sources. DO NOT use it for math, logic, "
            "code explanation or rewriting, translation, summarizing or "
            "editing text the user supplied, stable well-established facts, "
            "or files uploaded to this chat; use the relevant file, math, or "
            "other specialized tool instead. Do not use web search to replace "
            "an available specialized tool for weather, stocks, currency, "
            "maps, directions, date math, or memory. For one user-supplied "
            "URL, use web_fetch to read its original text or summarize_url "
            "for a summary instead of searching. For configured source "
            "documents, use retrieve_source_documents first when available. "
            "QUERY FORMAT: use concise search-engine keywords, not a full "
            "natural-language question. Preserve named entities, identifiers, "
            "exact titles, technical terms, and constraints; remove only "
            "conversational filler. Include the relevant concrete year or "
            "date range for time-sensitive queries. Example: 'DeepSeek latest "
            "model <current-year>' rather than 'what is the latest model of "
            "DeepSeek'. Returns provider-ranked result URLs, not page content."
        ),
        args_schema=WebSearchInput,
        response_format="content_and_artifact",
    )


def format_web_search_results(query: str, urls: list[str]) -> str:
    """Format live web-search URLs for tool-call output."""

    if not urls:
        return f"No live web search results found for: {query}"
    lines = [f"Live web search results for: {query}"]
    lines.extend(f"{index}. {url}" for index, url in enumerate(urls, start=1))
    return "\n".join(lines)


def _deadline_from_config(config: RunnableConfig | None) -> float | None:
    """Read the graph budget from injected config, never model arguments."""

    if not isinstance(config, dict):
        return None
    configurable = config.get("configurable")
    if not isinstance(configurable, dict):
        return None
    value = configurable.get("web_turn_deadline_at")
    try:
        deadline = float(value or 0)
    except (TypeError, ValueError):
        return None
    return deadline if deadline > 0 else None


def _settings_for_limit(settings: Settings, max_results: int | None) -> Settings:
    if max_results is None:
        return settings
    return replace(settings, web_search_max_results=max_results)


def _coerce_ranked_results(
    results: Sequence[str | RankedSearchResult],
) -> list[RankedSearchResult]:
    ranked: list[RankedSearchResult] = []
    for provider_rank, result in enumerate(results):
        if isinstance(result, RankedSearchResult):
            ranked.append(result)
            continue
        url = str(result).strip()
        if url:
            ranked.append(RankedSearchResult(url=url, provider_rank=provider_rank))
    return ranked


__all__ = [
    "WebSearchDiscovery",
    "WebSearchInput",
    "build_web_search_tool",
    "format_web_search_results",
]
