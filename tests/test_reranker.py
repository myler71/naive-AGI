from __future__ import annotations

import pytest

from naive_agi.reranker import LexicalCrossReranker, reciprocal_rank_fusion
from tests.helpers import make_retrieved


def test_reciprocal_rank_fusion_and_lexical_reranker() -> None:
    rrf = reciprocal_rank_fusion([["a", "b", "c"], ["b", "a", "d"]])
    assert rrf["a"] == pytest.approx(rrf["b"])
    assert rrf["a"] > rrf["c"]

    c1 = make_retrieved("c1", "Medical-Surgical Nursing", "General fluid monitoring note.", 0.5)
    c2 = make_retrieved(
        "c2",
        "Medical-Surgical Nursing",
        "Diabetic ketoacidosis causes hyperglycemia, ketones, and metabolic acidosis.",
        0.45,
    )
    reranked = LexicalCrossReranker().rerank(
        "diabetic ketoacidosis hyperglycemia ketones",
        [c1, c2],
        top_k=2,
    )
    assert reranked[0].chunk.id == "c2"
