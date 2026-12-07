"""Deterministic lexical relevance scoring for memory recall.

Pure functions, no ``Settings`` and no I/O. ``rank_records`` is the shared
ordering authority for explicit recall and automatic injection. Destructive
forget adds a stricter tokenizer plus all-term and ambiguity guards on top of
that ranking, so safety checks do not change ordinary recall behavior.

Matching is substring-based against the normalized content and tags rather than
token-equality. This project handles Mandarin queries heavily, and CJK text has
no whitespace token boundaries, so a token-equality test would score almost
every Chinese memory at zero.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from datetime import datetime

from .models import MAX_QUERY_TERMS, MIN_TERM_CHARS, MemoryRecord

# These terms carry no useful identity for a destructive keyword delete. Keep
# recall's lexical behavior unchanged; the stricter list is used only by forget.
FORGET_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "in",
        "is",
        "it",
        "its",
        "of",
        "on",
        "or",
        "that",
        "the",
        "this",
        "to",
        "was",
        "were",
        "with",
        "about",
        "all",
        "any",
        "anything",
        "everything",
        "something",
        "my",
        "mine",
        "your",
        "yours",
        "please",
        "forget",
        "delete",
        "remove",
        "memory",
        "memories",
        "note",
        "notes",
        "record",
        "records",
        "user",
        "users",
        "information",
        "info",
        "thing",
        "things",
        "stuff",
        "的",
        "了",
        "和",
        "与",
        "或",
        "及",
        "我",
        "你",
        "他",
        "她",
        "它",
        "我们",
        "我的",
        "你的",
        "记忆",
        "记录",
        "信息",
        "内容",
        "东西",
        "事情",
        "一些",
        "所有",
        "全部",
        "相关",
        "关于",
        "删除",
        "忘记",
        "一下",
        "请",
        "帮我",
        "什么",
    }
)
_FORGET_PUNCTUATION = "\"'.,!?;:，。！？；：、（）()[]{}<>"


def normalize_content(text: str) -> str:
    """Case-fold, collapse whitespace runs to one space, and trim."""

    return " ".join(str(text).casefold().split())


def derive_query_terms(query: str) -> tuple[str, ...]:
    """Return the first ``MAX_QUERY_TERMS`` distinct terms of usable length."""

    terms: list[str] = []
    seen: set[str] = set()
    for token in normalize_content(query).split(" "):
        if len(token) < MIN_TERM_CHARS or token in seen:
            continue
        seen.add(token)
        terms.append(token)
        if len(terms) >= MAX_QUERY_TERMS:
            break
    return tuple(terms)


def derive_forget_terms(query: str) -> tuple[str, ...]:
    """Return distinctive terms that are safe to use for a destructive query.

    Stopwords and punctuation-only terms are removed without changing the
    ordinary recall tokenizer. An empty result must always refuse deletion.
    """

    terms: list[str] = []
    for term in derive_query_terms(query):
        normalized = term.strip(_FORGET_PUNCTUATION)
        if normalized and normalized not in FORGET_STOPWORDS:
            terms.append(normalized)
    return tuple(terms)


def searchable_text(record: MemoryRecord) -> str:
    """Return the normalized haystack for one record: content plus tags."""

    parts = [normalize_content(record.content)]
    parts.extend(normalize_content(tag) for tag in record.tags)
    return " ".join(part for part in parts if part)


def relevance_score(record: MemoryRecord, terms: Sequence[str]) -> int:
    """Count distinct terms appearing in the record's content or tags."""

    if not terms:
        return 0
    haystack = searchable_text(record)
    if not haystack:
        return 0
    return sum(1 for term in dict.fromkeys(terms) if term in haystack)


def rank_records(
    records: Iterable[MemoryRecord],
    terms: Sequence[str],
    *,
    top_k: int | None = None,
) -> list[MemoryRecord]:
    """Rank matching records by score, then recency, then id.

    Keeps records scoring 1 or more, ordered by descending score, then
    descending ``updated_at``, then ascending ``id``. Ids are unique, so the
    order is total and two calls over an unchanged set agree exactly.
    """

    scored: list[tuple[MemoryRecord, int]] = []
    for record in records:
        score = relevance_score(record, terms)
        if score >= 1:
            scored.append((record, score))

    scored.sort(
        key=lambda pair: (-pair[1], -timestamp_epoch(pair[0].updated_at), pair[0].id)
    )
    ranked = [record for record, _ in scored]
    if top_k is not None:
        ranked = ranked[: max(0, top_k)]
    return ranked


def timestamp_epoch(timestamp: str) -> float:
    """Convert an ISO-8601 timestamp to a sortable float.

    An unparseable value sorts oldest rather than raising, so one malformed
    record cannot break a recall or make eviction non-deterministic.
    """

    try:
        return datetime.fromisoformat(timestamp).timestamp()
    except (TypeError, ValueError):
        return float("-inf")


__all__ = [
    "FORGET_STOPWORDS",
    "derive_forget_terms",
    "derive_query_terms",
    "normalize_content",
    "rank_records",
    "relevance_score",
    "searchable_text",
    "timestamp_epoch",
]
