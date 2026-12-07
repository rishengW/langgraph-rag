"""Lightweight web-search answer node for direct page-context prompting."""

from __future__ import annotations

import logging
import re
import time
import unicodedata
from collections.abc import Callable, Sequence
from difflib import SequenceMatcher
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.config import get_config
from langgraph.config import get_stream_writer

from src.config import Settings
from src.utils.retry import invoke_with_retry

from ...llm.sanitize import strip_citation_artifacts
from ..events import WebFetchEvent
from ..timing import timed_llm_call
from .common import cached_builder, chat_question_resolver, message_text, new_chat_model

logger = logging.getLogger(__name__)

QuestionResolver = Callable[[dict[str, Any]], str]

# Match URLs but stop at whitespace, brackets/parens, and any CJK/full-width
# punctuation or ideographs. Without the unicode ranges, a URL written inline in
# Chinese prose (e.g. "https://deepseek.net/zh）虽为官方渠道") would greedily
# swallow the surrounding sentence and produce an unreachable garbage URL.
_URL_RE = re.compile(r"https?://[^\s<>()\[\]{}\u3000-\u303f\uff00-\uffef\u4e00-\u9fff]+")
_YEAR_RE = re.compile(r"(?<!\d)(?:19|20)\d{2}(?!\d)")


def _announce_web_fetches(urls: Sequence[str]) -> None:
    """Announce each source URL through the LangGraph custom stream.

    Only the streaming chat runner subscribes to custom events, so MCP tools
    and the REPL discard these payloads. Every failure is swallowed: a progress
    announcement must never break the answer path.
    """

    ordered = [url for url in urls if url]
    if not ordered:
        return
    try:
        writer = get_stream_writer()
    except Exception:
        return
    if not callable(writer):
        return
    total = len(ordered)
    for url in ordered:
        try:
            writer(WebFetchEvent(url=url[:2048], total=total, node="web_answer"))
        except Exception:
            logger.debug("Dropped web fetch announcement for %s", url, exc_info=True)
            return


def web_turn_budget_node(settings: Settings) -> Callable[[dict[str, Any]], dict[str, Any]]:
    """Start one wall-clock budget per lightweight graph invocation."""

    def start(_state: dict[str, Any]) -> dict[str, Any]:
        seconds = max(1, int(getattr(settings, "web_search_total_deadline_seconds", 60)))
        return {"web_turn_deadline_at": time.time() + seconds}

    return start


def _web_turn_deadline(state: dict[str, Any], settings: Settings) -> float:
    """Reuse the graph deadline, with a direct-call compatibility fallback."""

    try:
        value = float(state.get("web_turn_deadline_at") or 0)
    except (TypeError, ValueError):
        value = 0
    if value > 0:
        return value
    seconds = max(1, int(getattr(settings, "web_search_total_deadline_seconds", 60)))
    return time.time() + seconds


def web_answer_factory(
    settings: Settings,
    question_resolver: QuestionResolver = chat_question_resolver,
) -> Callable[[dict[str, Any]], dict[str, Any]]:
    """Return a node that answers directly from fetched web pages.

    The node intentionally avoids retrievers, embeddings, Chroma, grading, and
    query rewriting. It delegates page loading and prompt assembly to the web
    search lightweight-path modules.
    """

    plain_llm = cached_builder(lambda: new_chat_model(settings))

    def web_answer(state: dict[str, Any]) -> dict[str, Any]:
        logger.info("GENERATE WEB ANSWER")
        question = question_resolver(state)
        urls = _extract_source_urls(state, settings)
        # REFACTOR: Increment the lightweight web-answer attempt counter on
        # every entry so the post-web-answer edge can bound the fallback loop
        # to a single retry. The counter is read by ``route_after_web_answer``
        # in src/backend/graph/edges.py.
        attempts = int(state.get("web_answer_attempts", 0) or 0) + 1
        deadline_at = _web_turn_deadline(state, settings)

        from ...web_search.claim_consensus import assess_status_consensus
        from ...web_search.common import is_page_text_relevant
        from ...web_search.content_fetcher import fetch_pages, is_readable_page
        from ...web_search.page_structure import structure_rejection_reason
        from ...web_search.prompt_builder import build_web_search_prompt

        _announce_web_fetches(urls)
        fetch_started_at = time.monotonic()
        pages = fetch_pages(
            urls,
            timeout=settings.page_load_timeout,
            max_tokens_per_page=settings.web_search_max_page_tokens,
            cache_ttl_seconds=settings.page_load_cache_ttl_seconds,
            max_concurrent_loads=settings.page_load_max_concurrency,
            min_readable_chars=settings.web_search_min_page_chars,
            min_readable_tokens=settings.web_search_min_page_tokens,
            relevance_query=question,
            js_fallback_enabled=settings.web_search_js_fallback_enabled,
            js_fallback_domains=settings.web_search_js_fallback_domains,
            js_force_domains=settings.web_search_js_force_domains,
            js_retry_budget=settings.web_search_js_retry_budget,
            max_link_density=settings.web_search_max_link_density,
            min_content_words=settings.web_search_min_content_words,
            deadline_at=deadline_at,
            http_max_retries=min(
                2, max(0, int(getattr(settings, "web_search_http_max_retries", 1)))
            ),
            min_successful_pages=max(
                0, int(getattr(settings, "web_search_min_successful_pages", 2))
            ),
            failure_cache_ttl_seconds=max(
                0, int(getattr(settings, "page_load_failure_cache_ttl_seconds", 60))
            ),
            js_retry_on_load_failure=bool(
                getattr(settings, "web_search_js_retry_on_load_failure", False)
            ),
            proxy_url=str(getattr(settings, "web_search_proxy_url", "") or ""),
            reader_url=str(getattr(settings, "web_search_reader_url", "") or ""),
            reader_api_key=str(getattr(settings, "web_search_reader_api_key", "") or ""),
            proxy_fallback_only=bool(
                getattr(settings, "web_search_proxy_fallback_only", True)
            ),
        )
        fetch_ms = (time.monotonic() - fetch_started_at) * 1000.0
        logger.info(
            "WEB ANSWER FETCH TIMING fetch_ms=%.0f urls=%d pages=%d",
            fetch_ms,
            len(urls),
            len(pages),
        )

        # Guard against ungrounded answers: if no fetched page produced
        # readable text (all URLs unreachable, empty, or junk), do NOT prompt
        # the model. With an empty context the LLM falls back to its training
        # data and silently answers from stale/parametric knowledge, which is
        # exactly the failure we want to avoid in a retrieval-grounded app.
        readable_pages = [
            page
            for page in pages
            if is_readable_page(
                page.text or "",
                url=page.url or "",
                title=page.title or "",
                query=question,
                min_chars=settings.web_search_min_page_chars,
                min_tokens=settings.web_search_min_page_tokens,
            )
        ]
        # Structural filtering measures the fetched page instead of guessing
        # from its URL: index/tag listings, login walls, and thin shells are
        # removed here so the lexical gate only sees real prose.
        structural_pages = readable_pages
        if settings.web_search_structure_filter_enabled:
            structural_pages = []
            for page in readable_pages:
                # Page objects supplied by callers or tests may predate
                # structural measurement, so an absent structure abstains.
                structure = getattr(page, "structure", None)
                reason = None if structure is None else structure_rejection_reason(structure)
                if reason is None or structure is None:
                    structural_pages.append(page)
                    continue
                logger.info(
                    "Filtered web source by page structure: url=%s reason=%s "
                    "link_density=%.3f content_words=%d",
                    page.url,
                    reason,
                    structure.link_density,
                    structure.content_words,
                )
        # URL-direct turns ("what does this link say?") inject the user's
        # own link; relevance/year gates exist to reject off-topic SEARCH
        # results and do not apply to a page the user explicitly named, so
        # they are skipped and every structurally-readable page is admitted.
        direct_fetch = bool(state.get("direct_fetch_urls"))
        if direct_fetch:
            topical_pages = list(structural_pages)
        else:
            topical_pages = [
                page
                for page in structural_pages
                if is_page_text_relevant(
                    page.text or "",
                    question,
                    title=page.title or "",
                )
            ]
        if not direct_fetch:
            request_context = _request_log_context()
            topical_pages = _review_edge_candidates_by_cross_encoder(
                structural_pages,
                topical_pages,
                question,
                settings,
                thread_id=request_context[0],
                request_id=request_context[1],
            )
            topical_pages = _rescue_by_provider_metadata(
                structural_pages,
                topical_pages,
                question,
                state,
            )
            topical_pages = _rescue_semantically_relevant_pages(
                structural_pages,
                topical_pages,
                question,
                settings,
            )
        date_ranked_pages, date_conflict_urls = _rank_pages_by_publication_date(
            topical_pages,
            question,
        )
        if date_conflict_urls:
            logger.info(
                "Filtered web sources with conflicting publication years: urls=%s",
                ", ".join(date_conflict_urls),
            )
        relevant_pages, duplicate_urls = _dedupe_near_duplicate_pages(date_ranked_pages)
        if duplicate_urls:
            logger.info(
                "Filtered near-duplicate web source content: urls=%s",
                ", ".join(duplicate_urls),
            )
        # Order the admitted pages by cross-encoder relevance when the configured
        # rerank strategy asks for it. This only reorders: every page that passed
        # the deterministic gates stays in the prompt, so a rerank failure or an
        # unlucky score can never drop evidence. The prompt builder consumes
        # ``pages`` in order under one token budget, so the ordering decides which
        # sources survive truncation.
        if not direct_fetch:
            relevant_pages = _rank_pages_by_cross_encoder(
                relevant_pages,
                question,
                settings,
            )
        missing_years = _missing_year_evidence(relevant_pages, question)
        if missing_years and not direct_fetch:
            logger.info(
                "Filtered web sources without complete requested-year coverage: years=%s",
                ", ".join(missing_years),
            )
            relevant_pages = []
        filtered_urls = [page.url for page in structural_pages if page not in topical_pages]
        if filtered_urls:
            logger.info(
                "Filtered readable but off-topic web source content: urls=%s",
                ", ".join(filtered_urls),
            )
        if not relevant_pages:
            _record_domain_outcomes(settings, pages, relevant_pages)
            attempted = ", ".join(page.url for page in pages if page.url) or "none"
            logger.warning(
                "No relevant readable web source content for question; skipping LLM call "
                "to avoid an ungrounded answer (attempted URLs: %s)",
                attempted,
            )
            return {
                # Do not persist or display candidates that failed the final
                # readability/relevance gate as if they grounded an answer.
                "source_urls": [],
                "messages": [
                    AIMessage(
                        content=(
                            "I couldn't retrieve readable content relevant to this "
                            "question from the web sources, so I don't have grounded "
                            "information to answer it and won't guess.\n\n"
                            f"Attempted sources: {attempted}\n\n"
                            "Suggestions:\n"
                            "- Try using specific keywords instead of a full question "
                            "(e.g. 'DeepSeek V4 Pro release' instead of 'what is the "
                            "latest model of deepseek')\n"
                            "- Include a year if your question is time-sensitive\n"
                            "- Provide a specific source URL you'd like me to read"
                        )
                    )
                ],
                # Signal the post-web-answer edge to run one expanded search
                # pass. A second failure terminates with this grounded refusal;
                # web-search mode never substitutes model training knowledge.
                "web_answer_no_readable_content": True,
                "web_answer_attempts": attempts,
                "web_turn_deadline_at": deadline_at,
            }

        _record_domain_outcomes(settings, pages, relevant_pages)

        status_consensus = assess_status_consensus(relevant_pages, question)
        if status_consensus.prompt_instruction:
            prompt = build_web_search_prompt(
                question,
                relevant_pages,
                grounding_note=status_consensus.prompt_instruction,
            )
        else:
            prompt = build_web_search_prompt(question, relevant_pages)

        try:
            result = timed_llm_call(
                "web_answer",
                settings,
                lambda: invoke_with_retry(
                    plain_llm(),
                    [HumanMessage(content=prompt)],
                    max_retries=settings.dashscope_max_retries,
                ),
                prompt_chars=len(prompt),
            )
            # Models sometimes reproduce other assistants' citation syntax
            # (e.g. the source-index/line-range marker shape). Our sources
            # carry no indices or line numbers, so those markers reference
            # nothing and are removed.
            content = strip_citation_artifacts(message_text(result))
        except Exception as exc:
            logger.error("Web answer error: %s", exc)
            content = (
                "I could not reach the chat model to synthesize an answer from "
                "the fetched web sources."
            )

        return {
            # The chat UI and session metadata should expose only sources that
            # were actually admitted to the grounded answer prompt.
            "source_urls": [page.url for page in relevant_pages if page.url],
            "messages": [AIMessage(content=content)],
            # REFACTOR: Clear the fallback flag on the success branch so a
            # later ``web_answer`` failure (e.g. a different question in the
            # same session) starts from a clean state, and stamp the attempt
            # counter for parity with the failure branch.
            "web_answer_no_readable_content": False,
            "web_answer_attempts": attempts,
            "web_turn_deadline_at": deadline_at,
        }

    return web_answer


def _extract_source_urls(state: dict[str, Any], settings: Settings) -> list[str]:
    # 1. URLs explicitly placed in graph state by the entry point.
    explicit_urls = _clean_urls(state.get("source_urls") or [])
    if explicit_urls:
        return explicit_urls

    # 2. The discovered/configured URLs the entry point set on Settings. These
    #    are the clean, provider-ranked URLs from the session's web-search
    #    discovery (e.g. the top-K kept after quality filtering) and are the
    #    authoritative source set for the session. They take precedence over
    #    the agent's in-graph live_web_search tool output, which is a narrower,
    #    lower-quality re-search that can otherwise shadow the curated URLs and
    #    send the answer node to chase junk/unreachable pages.
    settings_urls = _clean_urls(getattr(settings, "source_urls", None) or [])
    if settings_urls:
        return settings_urls

    # 3. URLs emitted by the live_web_search tool at runtime, used only when the
    #    session has no curated URLs. Only tool messages are parsed -- never
    #    AI/agent prose, which may contain URLs glued to surrounding text
    #    (e.g. "https://x.com/zh）虽为官方渠道").
    return _clean_urls(_urls_from_tool_messages(state.get("messages") or []))


def _urls_from_tool_messages(messages: Sequence[Any]) -> list[str]:
    urls: list[str] = []
    for message in messages:
        if _message_role(message) != "tool":
            continue
        urls.extend(_URL_RE.findall(message_text(message)))
    return urls


def _message_role(message: Any) -> str:
    role = getattr(message, "type", None)
    if role:
        return str(role)
    if isinstance(message, tuple | list) and message:
        return str(message[0])
    return str(message.__class__.__name__).lower()


def _clean_urls(values: Sequence[Any]) -> list[str]:
    seen: set[str] = set()
    urls: list[str] = []
    for value in values:
        url = str(value).strip().rstrip(".,;）)】」》")
        if not url or url in seen:
            continue
        seen.add(url)
        urls.append(url)
    return urls


def _record_domain_outcomes(
    settings: Settings,
    pages: Sequence[Any],
    admitted: Sequence[Any],
) -> None:
    """Feed this turn's fetch outcomes into the adaptive domain reputation prior."""

    from ...web_search.reputation import (
        OUTCOME_GROUNDED,
        OUTCOME_REJECTED,
        OUTCOME_UNREACHABLE,
        build_reputation_store,
    )

    store = build_reputation_store(settings)
    if store is None:
        return

    admitted_urls = {getattr(page, "url", "") for page in admitted}
    outcomes: list[tuple[str, str]] = []
    for page in pages:
        url = str(getattr(page, "url", "") or "")
        if not url:
            continue
        if url in admitted_urls:
            outcomes.append((url, OUTCOME_GROUNDED))
        elif getattr(page, "text", ""):
            outcomes.append((url, OUTCOME_REJECTED))
        else:
            outcomes.append((url, OUTCOME_UNREACHABLE))
    try:
        store.record_many(outcomes)
    except Exception as exc:  # noqa: BLE001 - telemetry must never break answering
        logger.warning("Could not record domain reputation outcomes: %s", exc)


def _rescue_by_provider_metadata(
    candidates: Sequence[Any],
    admitted: list[Any],
    question: str,
    state: dict[str, Any],
) -> list[Any]:
    """Re-admit pages whose provider title/snippet matches the query.

    Provider metadata is a free, deterministic signal that does not require
    loading an embedding model. It is used as a rescue layer before the optional
    semantic scorer, so lexically rejected pages get a second chance when the
    search provider clearly labelled them as on-topic.
    """

    from ...web_search.common import text_relevance_delta

    rejected = [page for page in candidates if page not in admitted]
    if not rejected:
        return admitted

    metadata_by_url: dict[str, str] = {}
    for result_set in state.get("web_search_result_metadata") or []:
        if not isinstance(result_set, list):
            continue
        for item in result_set:
            if not isinstance(item, dict):
                continue
            url = str(item.get("url") or "").strip()
            title = str(item.get("title") or "").strip()
            snippet = str(item.get("snippet") or "").strip()
            if url and (title or snippet):
                metadata_by_url[url] = f"{title} {snippet}".strip()

    if not metadata_by_url:
        return admitted

    rescued_ids: set[int] = set()
    for page in rejected:
        url = getattr(page, "url", "") or ""
        provider_text = metadata_by_url.get(url, "")
        if not provider_text:
            continue
        delta = text_relevance_delta(provider_text, question)
        if delta > 0:
            rescued_ids.add(id(page))
            logger.info(
                "Rescued page by provider title/snippet: url=%s delta=%d",
                url,
                delta,
            )

    if not rescued_ids:
        return admitted
    return [page for page in candidates if page in admitted or id(page) in rescued_ids]


def _rescue_semantically_relevant_pages(
    candidates: Sequence[Any],
    admitted: list[Any],
    question: str,
    settings: Settings,
) -> list[Any]:
    """Re-admit lexically rejected pages that are semantically on topic.

    Lexical coverage misses paraphrases and cross-language pairs. Similarity is
    only allowed to add pages back; the hard year, quantity, and typed-evidence
    checks already ran inside ``is_page_text_relevant`` and are not revisited
    here, so a rescued page still has to survive the later evidence gates.
    """

    from ...web_search.semantic import build_semantic_scorer

    scorer = build_semantic_scorer(settings)
    rejected = [page for page in candidates if page not in admitted]
    if scorer is None or not rejected:
        return admitted

    leads = [
        f"{getattr(page, 'title', '') or ''} {str(getattr(page, 'text', '') or '')[:1200]}".strip()
        for page in rejected
    ]
    similarities = scorer.similarities(question, leads)
    if len(similarities) != len(rejected):
        return admitted

    threshold = float(settings.web_search_semantic_min_similarity)
    rescued = {
        id(page): similarity
        for page, similarity in zip(rejected, similarities, strict=True)
        if similarity >= threshold
    }
    if not rescued:
        return admitted

    for page in rejected:
        if id(page) in rescued:
            logger.info(
                "Rescued semantically relevant web source: url=%s similarity=%.3f",
                getattr(page, "url", ""),
                rescued[id(page)],
            )
    # Preserve the original ranked order of the candidate list.
    return [page for page in candidates if page in admitted or id(page) in rescued]


def _request_log_context() -> tuple[str, str]:
    """Return request identifiers for score logs, never the user's query text."""

    try:
        configurable = get_config().get("configurable", {})
    except Exception:  # noqa: BLE001 - direct unit calls may have no graph config
        configurable = {}
    if not isinstance(configurable, dict):
        configurable = {}
    thread_id = str(configurable.get("thread_id") or "unknown")
    request_id = str(
        configurable.get("request_id")
        or configurable.get("run_id")
        or "unknown"
    )
    return thread_id[:128], request_id[:128]


def _review_edge_candidates_by_cross_encoder(
    candidates: Sequence[Any],
    admitted: list[Any],
    question: str,
    settings: Settings,
    *,
    max_candidates: int = 4,
    thread_id: str = "unknown",
    request_id: str = "unknown",
) -> list[Any]:
    """Review only lexical borderline pages with the configured cross-encoder.

    Hard evidence requirements (explicit years, quantities, and typed evidence)
    are never waived. A page is eligible for review only when it shares a named
    entity with the question and was rejected for insufficient lexical coverage,
    not because it missed a hard fact. Provider failure preserves the rejection.
    """

    from .common import _rerank_strategy
    from ...web_search.common import (
        _normalize_relevance_text,
        _requested_years,
        _search_query_terms,
        _YEAR_RE,
        _is_quantitative_query,
        _has_quantity_answer,
    )
    from ...web_search.evidence import has_required_answer_evidence

    if _rerank_strategy(settings) != "cross_encoder":
        return admitted

    rejected = [page for page in candidates if page not in admitted]
    if not rejected:
        return admitted

    from ...web_search.common import _term_matches_text

    query_terms = set(_search_query_terms(question))
    latin_entities = {
        term
        for term in query_terms
        if term[0].isascii()
        and term[0].isalpha()
        and term not in {"latest", "current", "news", "model", "llm"}
    }
    generic_cjk_terms = {
        "最新", "新的", "最近", "近一", "一次", "什么", "么时", "时候", "么是",
        "中国", "新闻", "官方", "消息", "访问", "来访",
    }
    candidate_terms = latin_entities or {
        term for term in query_terms if term not in generic_cjk_terms
    }
    if not candidate_terms:
        return admitted

    edge_pages: list[Any] = []
    for page in rejected:
        text = str(getattr(page, "text", "") or "")
        title = str(getattr(page, "title", "") or "")
        combined = _normalize_relevance_text(f"{title} {text}")
        if not combined.strip():
            continue
        if not any(_term_matches_text(term, combined) for term in candidate_terms):
            continue
        requested_years = _requested_years(question)
        if requested_years and not requested_years & set(_YEAR_RE.findall(combined)):
            continue
        if _is_quantitative_query(question) and not _has_quantity_answer(combined, question):
            continue
        if not has_required_answer_evidence(combined, question):
            continue
        edge_pages.append(page)

    if not edge_pages:
        return admitted

    edge_pages = edge_pages[: max(1, min(int(max_candidates), 8))]
    scores = _cross_encoder_relevance_scores(question, edge_pages, settings)
    if scores is None:
        return admitted

    from ...web_search.bm25 import bm25_scores, fuse_relevance_scores, normalize_scores

    lexical_scores = bm25_scores(
        question,
        [str(getattr(page, "text", "") or "") for page in edge_pages],
    )
    normalized_lexical_scores = normalize_scores(lexical_scores)
    semantic_weight = float(
        getattr(settings, "web_search_bm25_cross_encoder_weight", 0.75)
    )
    fused_scores = fuse_relevance_scores(
        lexical_scores,
        scores,
        cross_encoder_weight=semantic_weight,
    )
    threshold = float(getattr(settings, "web_search_cross_encoder_min_score", 0.5))
    rescued_ids = {
        id(page)
        for page, score in zip(edge_pages, fused_scores, strict=True)
        if score >= threshold
    }
    for page, lexical_score, normalized_lexical, semantic_score, fused_score in zip(
        edge_pages,
        lexical_scores,
        normalized_lexical_scores,
        scores,
        fused_scores,
        strict=True,
    ):
        logger.info(
            "Edge relevance score: thread_id=%s request_id=%s url=%s "
            "bm25_raw=%.4f bm25_norm=%.4f cross_encoder_raw=%.4f "
            "semantic_weight=%.2f fused=%.4f threshold=%.4f admitted=%s",
            thread_id,
            request_id,
            getattr(page, "url", ""),
            lexical_score,
            normalized_lexical,
            semantic_score,
            semantic_weight,
            fused_score,
            threshold,
            str(id(page) in rescued_ids).lower(),
        )
    if not rescued_ids:
        return admitted
    return [page for page in candidates if page in admitted or id(page) in rescued_ids]


def _cross_encoder_relevance_scores(
    question: str,
    pages: Sequence[Any],
    settings: Settings,
) -> list[float] | None:
    """Return raw TextReRank scores, never rank points, for edge admission."""

    from src.utils.retry import dashscope_call_with_retry

    try:
        from dashscope import TextReRank

        response = dashscope_call_with_retry(
            TextReRank,
            {
                "model": getattr(settings, "rerank_model", "gte-rerank-v2"),
                "query": question,
                "documents": [str(getattr(page, "text", "") or "") for page in pages],
                "top_n": len(pages),
                "api_key": settings.dashscope_api_key,
                "return_documents": False,
            },
        )
        results = (response.output or {}).get("results") or []
    except Exception as exc:  # noqa: BLE001 - a failed review must not admit pages
        logger.warning("Cross-encoder edge review failed; keeping lexical rejection: %s", exc)
        return None

    if len(results) != len(pages):
        logger.warning(
            "Cross-encoder edge review returned %s result(s) for %s candidate(s)",
            len(results),
            len(pages),
        )
        return None

    scores: list[float] = []
    for entry in results:
        try:
            index = int(entry.get("index", -1))
            score = float(entry.get("relevance_score", entry.get("score", -1.0)))
        except (AttributeError, TypeError, ValueError):
            return None
        if not 0 <= index < len(pages):
            return None
        scores.append((index, score))
    if {index for index, _score in scores} != set(range(len(pages))):
        logger.warning("Cross-encoder edge review returned duplicate or missing indices")
        return None
    return [score for _index, score in sorted(scores)]


def _rank_pages_by_cross_encoder(
    pages: list[Any],
    question: str,
    settings: Settings,
) -> list[Any]:
    """Reorder admitted pages by the configured cross-encoder rerank strategy.

    Reuses the main graph's ``_rerank_scores`` so the lightweight graph honours the
    same ``RERANK_STRATEGY``/``RERANK_MODEL`` configuration instead of silently
    ignoring it. Every input page is returned, only the order changes, and any
    provider failure falls back to the incoming order because ``_rerank_scores``
    itself degrades to lexical scoring. ``rerank_max_chunks`` bounds the API call.
    """

    if len(pages) <= 1:
        return pages

    from .common import _rerank_scores, _rerank_strategy

    strategy = _rerank_strategy(settings)
    if strategy == "lexical":
        return pages

    texts = [str(getattr(page, "text", "") or "") for page in pages]
    try:
        # Called directly rather than through ``timed_llm_call``: that helper logs
        # the turn's chat model in ``llm_timing``, which would misattribute this
        # rerank call to the DeepSeek chat model instead of ``RERANK_MODEL``.
        # ``_rerank_scores`` already degrades to lexical scoring on any failure.
        scores = _rerank_scores(question, texts, settings)
    except Exception as exc:  # noqa: BLE001 - ranking must never drop evidence
        logger.warning("Web page rerank failed; keeping incoming order: %s", exc)
        return pages

    if not isinstance(scores, list) or len(scores) != len(pages):
        logger.warning(
            "Web page rerank returned %s score(s) for %s page(s); keeping incoming order",
            len(scores) if isinstance(scores, list) else "non-list",
            len(pages),
        )
        return pages

    order = sorted(range(len(pages)), key=lambda index: (-float(scores[index]), index))
    ranked = [pages[index] for index in order]
    if any(page is not original for page, original in zip(ranked, pages, strict=True)):
        logger.info(
            "Reranked web sources by %s: urls=%s",
            strategy,
            ", ".join(str(getattr(page, "url", "") or "") for page in ranked),
        )
    return ranked


def _dedupe_near_duplicate_pages(
    pages: Sequence[Any],
    *,
    similarity_threshold: float = 0.88,
) -> tuple[list[Any], list[str]]:
    """Preserve ranked pages while removing syndicated copies of the same text."""

    kept: list[Any] = []
    kept_fingerprints: list[str] = []
    duplicate_urls: list[str] = []
    for page in pages:
        fingerprint = _page_fingerprint(page)
        is_duplicate = bool(fingerprint) and any(
            SequenceMatcher(None, fingerprint, existing, autojunk=False).ratio()
            >= similarity_threshold
            for existing in kept_fingerprints
        )
        if is_duplicate:
            url = str(getattr(page, "url", "") or "").strip()
            if url:
                duplicate_urls.append(url)
            continue
        kept.append(page)
        kept_fingerprints.append(fingerprint)
    return kept, duplicate_urls


def _rank_pages_by_publication_date(
    pages: Sequence[Any],
    question: str,
) -> tuple[list[Any], list[str]]:
    """Apply explicit-year compatibility and stable freshness ordering."""

    from ...web_search.recency import assess_publication_date

    ranked: list[tuple[int, int, Any]] = []
    conflict_urls: list[str] = []
    for position, page in enumerate(pages):
        assessment = assess_publication_date(
            getattr(page, "publication_date", None),
            question,
        )
        if assessment.conflicts_with_required_year:
            url = str(getattr(page, "url", "") or "").strip()
            if url:
                conflict_urls.append(url)
            continue
        ranked.append((assessment.score, position, page))

    ranked.sort(key=lambda item: (-item[0], item[1]))
    return [page for _score, _position, page in ranked], conflict_urls


def _page_fingerprint(page: Any) -> str:
    title = str(getattr(page, "title", "") or "")
    text = str(getattr(page, "text", "") or "")[:4000]
    normalized = unicodedata.normalize("NFKC", f"{title} {text}").casefold()
    return " ".join(normalized.split())


def _missing_year_evidence(pages: Sequence[Any], question: str) -> list[str]:
    """Return requested years that no admitted page can answer independently."""

    years = list(dict.fromkeys(_YEAR_RE.findall(question)))
    if len(years) < 2:
        return []

    from ...web_search.common import is_page_text_relevant

    without_years = _YEAR_RE.sub(" ", question)
    return [
        year
        for year in years
        if not any(
            is_page_text_relevant(
                str(getattr(page, "text", "") or ""),
                f"{' '.join(without_years.split())} {year}".strip(),
                title=str(getattr(page, "title", "") or ""),
            )
            for page in pages
        )
    ]


__all__ = ["web_answer_factory", "web_turn_budget_node"]
