from __future__ import annotations

import json
import re
import time
import zipfile
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from naive_agi.chunker import FixedSizeChunker
from naive_agi.config import Settings
from naive_agi.generator import ExtractiveTutorGenerator, GeminiTutorGenerator, GeneratorMode
from naive_agi.models import PipelineTrace, RAGResponse, RetrievedChunk
from naive_agi.pdf_loader import OpenStaxPdfLoader
from naive_agi.prompting import REFUSAL_MESSAGE, StudyMode, assemble_source_block
from naive_agi.reranker import (
    GeminiEmbeddingReranker,
    GeminiJudgeReranker,
    LexicalCrossReranker,
    RerankerMode,
)
from naive_agi.retriever import TfidfVectorStore

_PERSONAL_MEDICAL_ADVICE_RE = re.compile(
    r"\b(?:should\s+i\s+(?:stop|start|take|change|double)|diagnose\s+my|"
    r"prescribe\s+me|what\s+dose\s+should\s+i\s+take)\b",
    re.IGNORECASE,
)
_GATE_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "can",
        "compare",
        "compared",
        "do",
        "does",
        "for",
        "from",
        "how",
        "in",
        "is",
        "it",
        "key",
        "manage",
        "important",
        "nurse",
        "nurses",
        "nursing",
        "of",
        "on",
        "or",
        "patient",
        "patients",
        "required",
        "should",
        "signs",
        "that",
        "the",
        "their",
        "this",
        "to",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "with",
        "you",
    }
)


def _compute_resources_fingerprint(pdf_paths: list[Path], root: Path) -> dict[str, Any]:
    return {
        "files": [
            {
                "path": path.relative_to(root).as_posix(),
                "size": path.stat().st_size,
                "mtime_ns": path.stat().st_mtime_ns,
            }
            for path in pdf_paths
        ]
    }


class NaiveRAGPipeline:
    """End-to-end two-stage Naive RAG pipeline with reranking, abstention, and grounding.

    Stages:
    1. First-pass sparse TF-IDF bigram retrieval over all textbook chunks (`shortlist_k`).
    2. Second-pass reranker (`none`, `lexical_rrf`, `gemini_embed_rrf`, or `gemini_judge`).
    3. Confidence-based abstention gate to refuse unsupported queries safely.
    4. Token-budgeted SOURCE block assembly + structured clinical grounding prompt.
    5. Grounded generation (`gemini` with model fallback chain or offline `extractive`).
    """

    def __init__(
        self,
        *,
        store: TfidfVectorStore,
        settings: Settings | None = None,
    ) -> None:
        self.store = store
        self.settings = settings or Settings()
        self._lexical_reranker = LexicalCrossReranker()
        self._extractive_generator = ExtractiveTutorGenerator()

        api_key = self.settings.resolved_gemini_key
        self._gemini_embed_reranker = (
            GeminiEmbeddingReranker(
                api_key=api_key,
                embedding_model=self.settings.embedding_model,
            )
            if api_key
            else None
        )
        self._gemini_judge_reranker = (
            GeminiJudgeReranker(
                api_key=api_key,
                model_chain=self.settings.llm_model_chain,
            )
            if api_key
            else None
        )
        self._gemini_generator = (
            GeminiTutorGenerator(
                api_key=api_key,
                model_chain=self.settings.llm_model_chain,
                token_budget=self.settings.context_token_budget,
            )
            if api_key
            else None
        )

    @property
    def chunk_count(self) -> int:
        return len(self.store)

    @property
    def books(self) -> list[str]:
        return self.store.books

    @property
    def gemini_configured(self) -> bool:
        return self._gemini_generator is not None

    @classmethod
    def load_or_build(
        cls,
        resources_dir: str | Path = Path("resources/openstax"),
        index_dir: str | Path = Path("data/processed/nursing_index"),
        *,
        settings: Settings | None = None,
        force_rebuild: bool = False,
    ) -> NaiveRAGPipeline:
        cfg = settings or Settings()
        loader = OpenStaxPdfLoader(resources_dir)
        pdf_paths = loader.discover_pdfs()
        if not pdf_paths:
            msg = f"No PDF files found under {resources_dir}"
            raise FileNotFoundError(msg)

        root = Path(resources_dir).resolve()
        fingerprint = _compute_resources_fingerprint(pdf_paths, root)
        fingerprint["chunk_size"] = cfg.chunk_size
        fingerprint["chunk_overlap"] = cfg.chunk_overlap

        store: TfidfVectorStore | None = None
        if not force_rebuild:
            try:
                store = TfidfVectorStore.load(index_dir, expected_fingerprint=fingerprint)
            except (
                json.JSONDecodeError,
                KeyError,
                OSError,
                TypeError,
                ValidationError,
                ValueError,
                zipfile.BadZipFile,
            ):
                store = None

        if store is None:
            documents = loader.load()
            chunker = FixedSizeChunker(
                chunk_size=cfg.chunk_size,
                chunk_overlap=cfg.chunk_overlap,
            )
            chunks = chunker.chunk(documents)
            store = TfidfVectorStore()
            store.build(chunks)
            store.save(index_dir, fingerprint=fingerprint)

        return cls(store=store, settings=cfg)

    def _apply_reranker(
        self,
        query: str,
        shortlist: list[RetrievedChunk],
        *,
        top_k: int,
        reranker: RerankerMode,
    ) -> tuple[list[RetrievedChunk], str]:
        if not shortlist or reranker == "none":
            return shortlist[:top_k], "none"
        if reranker == "lexical_rrf":
            return self._lexical_reranker.rerank(query, shortlist, top_k=top_k), "lexical_rrf"
        if reranker == "gemini_embed_rrf":
            if self._gemini_embed_reranker is not None:
                return (
                    self._gemini_embed_reranker.rerank(query, shortlist, top_k=top_k),
                    f"gemini_embed_rrf ({self.settings.embedding_model})",
                )
            return (
                self._lexical_reranker.rerank(query, shortlist, top_k=top_k),
                "lexical_rrf (no API key)",
            )
        if reranker == "gemini_judge":
            if self._gemini_judge_reranker is not None:
                return (
                    self._gemini_judge_reranker.rerank(query, shortlist, top_k=top_k),
                    "gemini_judge",
                )
            return (
                self._lexical_reranker.rerank(query, shortlist, top_k=top_k),
                "lexical_rrf (no API key)",
            )
        return shortlist[:top_k], "none"

    def query(
        self,
        question: str,
        *,
        top_k: int | None = None,
        book_filter: str | None = None,
        mode: StudyMode = "tutor",
        reranker: RerankerMode = "lexical_rrf",
        generator_mode: GeneratorMode = "extractive",
    ) -> RAGResponse:
        cleaned = question.strip()
        if not cleaned:
            msg = "question must not be empty"
            raise ValueError(msg)

        k = self.settings.top_k if top_k is None else top_k
        if k <= 0:
            msg = f"top_k must be positive, got {k}"
            raise ValueError(msg)

        t0 = time.perf_counter()

        # Refuse individualized diagnosis or prescription requests cleanly as a feature.
        if _PERSONAL_MEDICAL_ADVICE_RE.search(cleaned):
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return RAGResponse(
                query=cleaned,
                answer=REFUSAL_MESSAGE,
                sources=[],
                trace=PipelineTrace(
                    retriever="tfidf-bigram",
                    reranker=reranker,
                    generator=generator_mode,
                    shortlist_size=0,
                    returned_chunks=0,
                    context_tokens_est=0,
                    abstained=True,
                    model_used="policy-refusal",
                    latency_ms=round(elapsed_ms, 1),
                ),
            )

        shortlist_k = max(self.settings.shortlist_k, k * 4) if reranker != "none" else k
        shortlist = self.store.search_text(cleaned, top_k=shortlist_k, book_filter=book_filter)

        # Two-signal confidence abstention gate: cosine floor + IDF-weighted query-term coverage.
        top_initial = shortlist[0].score if shortlist else 0.0
        idf_cov, oov_count = self.store.idf_query_coverage(
            cleaned,
            shortlist[:k],
            stopwords=_GATE_STOPWORDS,
        )
        oov_penalty_fail = oov_count >= 1 and idf_cov < (self.settings.min_term_coverage + 0.12)
        if (
            not shortlist
            or top_initial < self.settings.min_confidence_score
            or idf_cov < self.settings.min_term_coverage
            or oov_penalty_fail
        ):
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return RAGResponse(
                query=cleaned,
                answer=REFUSAL_MESSAGE,
                sources=[],
                trace=PipelineTrace(
                    retriever="tfidf-bigram",
                    reranker=reranker,
                    generator=generator_mode,
                    shortlist_size=len(shortlist),
                    returned_chunks=0,
                    context_tokens_est=0,
                    abstained=True,
                    model_used="grounded-refusal",
                    latency_ms=round(elapsed_ms, 1),
                ),
            )

        reranked, reranker_label = self._apply_reranker(
            cleaned,
            shortlist,
            top_k=k,
            reranker=reranker,
        )

        # Token-budgeted SOURCE context assembly
        _, budgeted_sources, est_tokens = assemble_source_block(
            reranked,
            token_budget=self.settings.context_token_budget,
        )

        if generator_mode == "gemini" and self._gemini_generator is not None:
            answer, model_used = self._gemini_generator.generate(
                cleaned,
                budgeted_sources,
                mode=mode,
            )
            gen_label = "gemini"
        else:
            answer, model_used = self._extractive_generator.generate(
                cleaned,
                budgeted_sources,
                mode=mode,
            )
            gen_label = "extractive"

        abstained = answer.strip() == REFUSAL_MESSAGE
        final_sources = [] if abstained else budgeted_sources
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return RAGResponse(
            query=cleaned,
            answer=answer,
            sources=final_sources,
            trace=PipelineTrace(
                retriever="tfidf-bigram",
                reranker=reranker_label,
                generator=gen_label,
                shortlist_size=len(shortlist),
                returned_chunks=len(final_sources),
                context_tokens_est=0 if abstained else est_tokens,
                abstained=abstained,
                model_used=model_used,
                latency_ms=round(elapsed_ms, 1),
            ),
        )
