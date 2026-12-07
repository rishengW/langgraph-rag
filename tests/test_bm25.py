from __future__ import annotations

import pytest

from src.backend.web_search.bm25 import (
    bm25_scores,
    fuse_relevance_scores,
    normalize_scores,
)


def test_bm25_rewards_matching_document_and_ignores_unrelated_document():
    scores = bm25_scores(
        "Trump latest visit to China",
        [
            "Donald Trump made a state visit to China in November 2026.",
            "A recipe for pasta and soup.",
        ],
    )

    assert scores[0] > 0
    assert scores[1] == 0


def test_bm25_supports_cjk_bigram_queries():
    scores = bm25_scores(
        "特朗普 最近 访问 中国",
        ["特朗普 最近 访问 中国", "烹饪 菜谱"],
    )

    assert scores[0] > 0
    assert scores[1] == 0


def test_normalize_scores_handles_empty_and_tied_values():
    assert normalize_scores([]) == []
    assert normalize_scores([0.0, 0.0]) == [0.0, 0.0]
    assert normalize_scores([2.0, 2.0]) == [1.0, 1.0]
    assert normalize_scores([1.0, 2.0, 3.0]) == [0.0, 0.5, 1.0]


def test_fused_scores_use_cross_encoder_dominant_weight():
    scores = fuse_relevance_scores(
        [0.0, 0.0],
        [1.0, 0.0],
        cross_encoder_weight=0.75,
    )

    assert scores == [0.75, 0.0]


def test_fused_scores_require_matching_lengths():
    with pytest.raises(ValueError, match="differ"):
        fuse_relevance_scores([0.1], [0.2, 0.3])
