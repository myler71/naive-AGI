from __future__ import annotations

import pytest

from naive_agi import __version__
from naive_agi.config import Settings
from naive_agi.models import Chunk, Document, RAGResponse, RetrievedChunk


def test_version_and_settings_validation() -> None:
    assert __version__ == "0.1.0"
    cfg = Settings(
        _env_file=None,
        llm_model="gemini-2.5-flash-lite",
        llm_fallback_models="gemini-2.5-flash, gemini-3.5-flash-lite",
    )
    assert cfg.llm_model_chain == [
        "gemini-2.5-flash-lite",
        "gemini-2.5-flash",
        "gemini-3.5-flash-lite",
    ]
    assert cfg.resolved_gemini_key is None

    with pytest.raises(ValueError, match="strictly less than"):
        Settings(_env_file=None, chunk_size=100, chunk_overlap=100)


def test_core_models_round_trip() -> None:
    doc = Document(id="d1", content="Clinical text.", source="Book (p. 1)")
    chunk = Chunk(id="d1::0", document_id="d1", content=doc.content, index=0, source=doc.source)
    resp = RAGResponse(query="q", answer="a", sources=[RetrievedChunk(chunk=chunk, score=0.9)])
    assert resp.sources[0].chunk.id == "d1::0"
