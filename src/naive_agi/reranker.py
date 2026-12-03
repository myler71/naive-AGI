from __future__ import annotations

import itertools
import json
import re
from collections.abc import Sequence
from typing import Any, Literal

import numpy as np
from google import genai
from google.genai import types

from naive_agi.models import RetrievedChunk

RerankerMode = Literal["none", "lexical_rrf", "gemini_embed_rrf", "gemini_judge"]

_TOKEN_RE = re.compile(r"[a-zA-Z0-9-]+")
_STOPWORDS = frozenset(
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
        "do",
        "does",
        "for",
        "from",
        "how",
        "in",
        "is",
        "it",
        "of",
        "on",
        "or",
        "should",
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
    }
)


def _content_tokens(text: str) -> list[str]:
    return [
        tok.lower()
        for tok in _TOKEN_RE.findall(text)
        if len(tok) >= 2 and tok.lower() not in _STOPWORDS
    ]


def reciprocal_rank_fusion(
    rank_lists: Sequence[Sequence[str]],
    *,
    rrf_k: int = 60,
) -> dict[str, float]:
    """Combine multiple ranked candidate lists via Reciprocal Rank Fusion (RRF)."""
    scores: dict[str, float] = {}
    for ranked in rank_lists:
        for rank, item_id in enumerate(ranked, start=1):
            scores[item_id] = scores.get(item_id, 0.0) + (1.0 / (rrf_k + rank))
    return scores


class LexicalCrossReranker:
    """Offline shortlist reranker combining term coverage, bigrams, chapter boost & RRF.

    Requires zero network calls and serves as both a fast baseline reranker and automatic
    fallback if Gemini API calls are unavailable.
    """

    def rerank(
        self,
        query: str,
        candidates: Sequence[RetrievedChunk],
        *,
        top_k: int,
    ) -> list[RetrievedChunk]:
        if not candidates or top_k <= 0:
            return []

        q_tokens = _content_tokens(query)
        q_set = set(q_tokens)
        q_bigrams = {f"{a} {b}" for a, b in itertools.pairwise(q_tokens)}

        lexical_scores: dict[str, float] = {}
        for item in candidates:
            content_lower = item.chunk.content.lower()
            chapter_lower = item.chunk.metadata.get("chapter", "").lower()
            c_set = set(_content_tokens(item.chunk.content))
            ch_set = set(_content_tokens(chapter_lower))

            coverage = (len(q_set & c_set) / len(q_set)) if q_set else 0.0
            chapter_match = (len(q_set & ch_set) / len(q_set)) if q_set else 0.0
            bigram_hits = (
                sum(1 for bg in q_bigrams if bg in content_lower) / len(q_bigrams)
                if q_bigrams
                else 0.0
            )
            # Weighted cross-signal score combining coverage, exact bigrams, and chapter heading.
            lexical_scores[item.chunk.id] = (
                (0.55 * coverage) + (0.25 * bigram_hits) + (0.20 * chapter_match)
            )

        initial_order = [item.chunk.id for item in candidates]
        rerank_order = sorted(
            initial_order,
            key=lambda cid: (-lexical_scores[cid], cid),
        )
        fused = reciprocal_rank_fusion([initial_order, rerank_order])

        by_id = {item.chunk.id: item for item in candidates}
        ordered_ids = sorted(
            initial_order,
            key=lambda cid: (-fused[cid], -lexical_scores[cid], cid),
        )
        return [
            by_id[cid].model_copy(update={"rerank_score": round(lexical_scores[cid], 4)})
            for cid in ordered_ids[:top_k]
        ]


class GeminiEmbeddingReranker:
    """Semantic Embedding Reranker using `gemini-embedding-001` + Reciprocal Rank Fusion.

    Embeds the query (`RETRIEVAL_QUERY`) and shortlisted passages (`RETRIEVAL_DOCUMENT`)
    in batched calls, computes unit-vector cosine similarity, and fuses with lexical rank.
    """

    def __init__(
        self,
        *,
        api_key: str,
        embedding_model: str = "gemini-embedding-001",
    ) -> None:
        self.client = genai.Client(api_key=api_key)
        self.embedding_model = embedding_model
        self._fallback = LexicalCrossReranker()

    def rerank(
        self,
        query: str,
        candidates: Sequence[RetrievedChunk],
        *,
        top_k: int,
    ) -> list[RetrievedChunk]:
        if not candidates or top_k <= 0:
            return []

        try:
            q_resp = self.client.models.embed_content(
                model=self.embedding_model,
                contents=query,
                config=types.EmbedContentConfig(task_type="RETRIEVAL_QUERY"),
            )
            doc_texts: list[Any] = [item.chunk.content[:2000] for item in candidates]
            doc_resp = self.client.models.embed_content(
                model=self.embedding_model,
                contents=doc_texts,
                config=types.EmbedContentConfig(task_type="RETRIEVAL_DOCUMENT"),
            )

            q_embs = q_resp.embeddings or []
            doc_embs = doc_resp.embeddings or []
            if not q_embs or len(doc_embs) != len(candidates):
                return self._fallback.rerank(query, candidates, top_k=top_k)

            q_vec = np.asarray(q_embs[0].values, dtype=np.float32)
            q_norm = float(np.linalg.norm(q_vec))
            if q_norm == 0.0:
                return self._fallback.rerank(query, candidates, top_k=top_k)
            q_unit = q_vec / q_norm

            doc_mat = np.asarray([emb.values for emb in doc_embs], dtype=np.float32)
            doc_norms = np.linalg.norm(doc_mat, axis=1, keepdims=True)
            doc_norms = np.where(doc_norms == 0.0, 1.0, doc_norms)
            doc_units = doc_mat / doc_norms

            sem_scores = (doc_units @ q_unit).tolist()
        except Exception:
            return self._fallback.rerank(query, candidates, top_k=top_k)

        sem_by_id = {
            item.chunk.id: float(score) for item, score in zip(candidates, sem_scores, strict=True)
        }
        initial_order = [item.chunk.id for item in candidates]
        semantic_order = sorted(initial_order, key=lambda cid: (-sem_by_id[cid], cid))
        fused = reciprocal_rank_fusion([initial_order, semantic_order])

        by_id = {item.chunk.id: item for item in candidates}
        ordered_ids = sorted(
            initial_order,
            key=lambda cid: (-fused[cid], -sem_by_id[cid], cid),
        )
        return [
            by_id[cid].model_copy(update={"rerank_score": round(sem_by_id[cid], 4)})
            for cid in ordered_ids[:top_k]
        ]


class GeminiJudgeReranker:
    """LLM Judge Reranker: scores shortlisted passages 0..3 using Gemini JSON output.

    Tries the configured model fallback chain and gracefully falls back to
    `LexicalCrossReranker` on network or quota errors.
    """

    def __init__(
        self,
        *,
        api_key: str,
        model_chain: Sequence[str],
    ) -> None:
        self.client = genai.Client(api_key=api_key)
        self.model_chain = list(model_chain)
        self._fallback = LexicalCrossReranker()

    def rerank(
        self,
        query: str,
        candidates: Sequence[RetrievedChunk],
        *,
        top_k: int,
    ) -> list[RetrievedChunk]:
        if not candidates or top_k <= 0:
            return []

        shortlist = list(candidates[:12])
        passages_block = "\n\n".join(
            f"PASSAGE {idx} (id={item.chunk.id}):\n"
            f"[{item.chunk.source} | {item.chunk.metadata.get('chapter', '')}]\n"
            f"{item.chunk.content[:700]}"
            for idx, item in enumerate(shortlist, start=1)
        )
        prompt = (
            "You are a clinical nursing retrieval judge.\n"
            "Score each passage's direct relevance to answering the user question on a 0-3 scale:\n"
            "0 = irrelevant, 1 = tangentially related, 2 = partially answers, "
            "3 = directly and accurately answers.\n"
            'Return ONLY valid JSON: {"scores": [{"passage": 1, "score": 3}, ...]}.\n\n'
            f"QUESTION: {query}\n\n"
            f"{passages_block}"
        )

        parsed_scores: dict[int, float] | None = None
        for model_name in self.model_chain:
            try:
                resp = self.client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        temperature=0.0,
                        response_mime_type="application/json",
                    ),
                )
                raw = (resp.text or "").strip()
                payload: dict[str, Any] = json.loads(raw)
                items = payload.get("scores", [])
                score_map: dict[int, float] = {}
                for entry in items:
                    p_idx = int(entry["passage"])
                    p_score = float(entry["score"])
                    if 1 <= p_idx <= len(shortlist):
                        score_map[p_idx] = max(0.0, min(3.0, p_score)) / 3.0
                if score_map:
                    parsed_scores = score_map
                    break
            except Exception:
                continue

        if parsed_scores is None:
            return self._fallback.rerank(query, candidates, top_k=top_k)

        scored = [
            item.model_copy(update={"rerank_score": round(parsed_scores.get(idx, 0.0), 4)})
            for idx, item in enumerate(shortlist, start=1)
        ]
        scored.sort(
            key=lambda item: (
                -(item.rerank_score or 0.0),
                -item.score,
                item.chunk.id,
            )
        )
        return scored[:top_k]
