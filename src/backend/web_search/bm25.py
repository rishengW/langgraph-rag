"""Small dependency-free BM25 scorer for edge-page admission review.

Latin text is tokenized by words; CJK text uses the same character bigrams as
the existing relevance layer. Scores are normalized within one candidate batch
so they can be combined with the provider's cross-encoder relevance score.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Sequence

_CJK_RUN_RE = re.compile(r"[㐀-䶿一-鿿豈-﫿]+")
_LATIN_RE = re.compile(r"[a-zA-Z][a-zA-Z0-9_-]{2,}")


def _tokens(text: str) -> list[str]:
    value = str(text or "").casefold()
    latin = _LATIN_RE.findall(value)
    cjk: list[str] = []
    for run in _CJK_RUN_RE.findall(value):
        if len(run) == 1:
            cjk.append(run)
        else:
            cjk.extend(run[index : index + 2] for index in range(len(run) - 1))
    return [*latin, *cjk]


def bm25_scores(
    query: str,
    documents: Sequence[str],
    *,
    k1: float = 1.5,
    b: float = 0.75,
) -> list[float]:
    """Return raw BM25 scores for each document in the supplied order."""

    if not documents:
        return []
    tokenized = [_tokens(document) for document in documents]
    query_terms = Counter(_tokens(query))
    if not query_terms:
        return [0.0] * len(documents)

    lengths = [len(tokens) for tokens in tokenized]
    average_length = sum(lengths) / max(1, len(lengths)) or 1.0
    document_frequency = {
        term: sum(1 for tokens in tokenized if term in tokens) for term in query_terms
    }
    total_documents = len(tokenized)
    scores: list[float] = []
    for tokens, length in zip(tokenized, lengths, strict=True):
        frequencies = Counter(tokens)
        score = 0.0
        for term, query_frequency in query_terms.items():
            if query_frequency <= 0:
                continue
            document_frequency_for_term = document_frequency[term]
            if not document_frequency_for_term:
                continue
            inverse_document_frequency = math.log(
                1
                + (total_documents - document_frequency_for_term + 0.5)
                / (document_frequency_for_term + 0.5)
            )
            term_frequency = frequencies.get(term, 0)
            if not term_frequency:
                continue
            denominator = term_frequency + k1 * (1 - b + b * length / average_length)
            score += inverse_document_frequency * term_frequency * (k1 + 1) / denominator
        scores.append(score)
    return scores


def normalize_scores(scores: Sequence[float]) -> list[float]:
    """Normalize one batch into [0, 1], preserving zero and tied scores."""

    if not scores:
        return []
    lowest = min(scores)
    highest = max(scores)
    if highest <= lowest:
        return [1.0 if highest > 0 else 0.0] * len(scores)
    return [(score - lowest) / (highest - lowest) for score in scores]


def fuse_relevance_scores(
    bm25: Sequence[float],
    cross_encoder: Sequence[float],
    *,
    cross_encoder_weight: float = 0.75,
) -> list[float]:
    """Fuse lexical and semantic relevance without erasing low semantic scores.

    The provider relevance score remains meaningful on its own scale. BM25 is a
    bounded auxiliary signal, not a second absolute admission threshold, so a
    weak cross-encoder score cannot become strong merely because it is the only
    candidate or because batch normalization makes it look like the best one.
    """

    if len(bm25) != len(cross_encoder):
        raise ValueError("BM25 and cross-encoder score counts differ")
    weight = max(0.0, min(1.0, float(cross_encoder_weight)))
    lexical = normalize_scores(bm25)
    return [
        weight * semantic_score + (1.0 - weight) * lexical_score
        for lexical_score, semantic_score in zip(lexical, cross_encoder, strict=True)
    ]


__all__ = ["bm25_scores", "fuse_relevance_scores", "normalize_scores"]
