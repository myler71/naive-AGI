from __future__ import annotations

from pathlib import Path

import pytest

from naive_agi.models import Chunk
from naive_agi.retriever import TfidfVectorStore


def test_tfidf_store_search_book_filter_and_non_pickle_round_trip(tmp_path: Path) -> None:
    chunks = [
        Chunk(
            id="ms::1",
            document_id="ms",
            content="Diabetic ketoacidosis presents with hyperglycemia, acidosis, and ketones.",
            index=0,
            source="Medical-Surgical Nursing (p. 913)",
            metadata={"book": "Medical-Surgical Nursing", "chapter": "Ch 21", "page": "913"},
        ),
        Chunk(
            id="pmh::1",
            document_id="pmh",
            content="Schizophrenia involves hallucinations, delusions, and negative symptoms.",
            index=0,
            source="Psychiatric-Mental Health Nursing (p. 464)",
            metadata={
                "book": "Psychiatric-Mental Health Nursing",
                "chapter": "Ch 15",
                "page": "464",
            },
        ),
    ]
    store = TfidfVectorStore()
    store.build(chunks)
    before = store.search_text("diabetic ketoacidosis hyperglycemia", top_k=2)
    assert before[0].chunk.id == "ms::1"
    assert (
        store.search_text("hallucinations", top_k=2, book_filter="Medical-Surgical Nursing") == []
    )

    fp = {"version": 1}
    store.save(tmp_path / "idx", fingerprint=fp)
    assert not list((tmp_path / "idx").glob("*.pkl"))

    reloaded = TfidfVectorStore.load(tmp_path / "idx", expected_fingerprint=fp)
    assert reloaded is not None
    after = reloaded.search_text("diabetic ketoacidosis hyperglycemia", top_k=2)
    assert after[0].score == pytest.approx(before[0].score, abs=1e-5)
