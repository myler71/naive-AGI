from __future__ import annotations

import itertools

import pytest

from naive_agi.chunker import FixedSizeChunker
from naive_agi.models import Document


def test_chunker_rejects_invalid_bounds() -> None:
    with pytest.raises(ValueError, match="chunk_size must be positive"):
        FixedSizeChunker(chunk_size=0, chunk_overlap=0)
    with pytest.raises(ValueError, match="strictly less than"):
        FixedSizeChunker(chunk_size=50, chunk_overlap=50)


def test_chunker_preserves_word_boundaries_and_overlap() -> None:
    doc = Document(
        id="d1",
        source="d1",
        content="alpha beta gamma delta epsilon zeta eta theta iota kappa",
    )
    chunks = FixedSizeChunker(chunk_size=24, chunk_overlap=10).chunk([doc])
    assert len(chunks) >= 3
    assert all(len(c.content) <= 24 for c in chunks)
    for prev, curr in itertools.pairwise(chunks):
        assert set(prev.content.split()) & set(curr.content.split())
