from __future__ import annotations

from pydantic import BaseModel, Field


class Document(BaseModel):
    """A raw source document/page loaded into the RAG pipeline."""

    id: str = Field(min_length=1)
    content: str = Field(min_length=1)
    source: str = Field(min_length=1)
    metadata: dict[str, str] = Field(default_factory=dict)


class Chunk(BaseModel):
    """An overlapping slice of a Document prepared for indexing and citation."""

    id: str = Field(min_length=1)
    document_id: str = Field(min_length=1)
    content: str = Field(min_length=1)
    index: int = Field(ge=0)
    source: str = Field(min_length=1)
    metadata: dict[str, str] = Field(default_factory=dict)


class RetrievedChunk(BaseModel):
    """A retrieved chunk paired with its retrieval/reranker similarity score."""

    chunk: Chunk
    score: float
    initial_rank: int | None = None
    rerank_score: float | None = None


class PipelineTrace(BaseModel):
    """Observability metadata captured for every RAG query."""

    retriever: str
    reranker: str
    generator: str
    shortlist_size: int
    returned_chunks: int
    context_tokens_est: int
    abstained: bool = False
    model_used: str | None = None
    latency_ms: float = 0.0


class RAGResponse(BaseModel):
    """Final grounded response returned by the RAG pipeline."""

    query: str
    answer: str
    sources: list[RetrievedChunk] = Field(default_factory=list)
    trace: PipelineTrace | None = None
