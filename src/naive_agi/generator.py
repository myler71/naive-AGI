from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Literal

from google import genai
from google.genai import types

from naive_agi.models import RetrievedChunk
from naive_agi.prompting import (
    REFUSAL_MESSAGE,
    StudyMode,
    assemble_source_block,
    build_grounded_prompt,
    safe_markdown_inline,
)

GeneratorMode = Literal["gemini", "extractive"]

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9])")
_TOKEN_RE = re.compile(r"[a-zA-Z0-9-]+")
_FIGURE_PREFIX_RE = re.compile(r"^(?:Figure|Table|Box|Chart)\s+\d+", re.IGNORECASE)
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


def _content_tokens(text: str) -> set[str]:
    return {
        tok.lower()
        for tok in _TOKEN_RE.findall(text)
        if len(tok) >= 2 and tok.lower() not in _STOPWORDS
    }


def _extract_candidate_sentences(chunk_text: str) -> list[str]:
    normalized = " ".join(chunk_text.split())
    sentences = _SENTENCE_SPLIT_RE.split(normalized)
    candidates: list[str] = []
    for sentence in sentences:
        cleaned = sentence.strip()
        if len(cleaned) < 45 or len(cleaned) > 420:
            continue
        if _FIGURE_PREFIX_RE.match(cleaned):
            continue
        if not cleaned.endswith((".", "!", "?")):
            cleaned = f"{cleaned}."
        candidates.append(cleaned)
    return candidates


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


class ExtractiveTutorGenerator:
    """Deterministic offline grounded generator with inline `[n]` citations."""

    def __init__(self, *, max_points: int = 5) -> None:
        if max_points <= 0:
            msg = f"max_points must be positive, got {max_points}"
            raise ValueError(msg)
        self.max_points = max_points

    def generate(
        self,
        query: str,
        contexts: Sequence[RetrievedChunk],
        *,
        mode: StudyMode = "tutor",
    ) -> tuple[str, str]:
        if not contexts:
            return REFUSAL_MESSAGE, "grounded-refusal"

        query_tokens = _content_tokens(query)
        scored_sentences: list[tuple[float, int, str, set[str]]] = []

        for rank, item in enumerate(contexts, start=1):
            candidates = _extract_candidate_sentences(item.chunk.content)
            if not candidates:
                fallback = " ".join(item.chunk.content.split())[:320].rstrip()
                if fallback:
                    candidates = [f"{fallback}."]
            for sentence in candidates:
                sent_tokens = _content_tokens(sentence)
                if not sent_tokens:
                    continue
                overlap_ratio = len(query_tokens & sent_tokens) / max(len(query_tokens), 1)
                rank_signal = item.rerank_score if item.rerank_score is not None else item.score
                combined_score = (0.65 * overlap_ratio) + (0.35 * rank_signal)
                scored_sentences.append((combined_score, rank, sentence, sent_tokens))

        scored_sentences.sort(key=lambda row: (-row[0], row[1]))

        selected: list[tuple[int, str]] = []
        selected_token_sets: list[set[str]] = []
        per_chunk_count: dict[int, int] = {}

        for _score, rank, sentence, tokens in scored_sentences:
            if len(selected) >= self.max_points:
                break
            if per_chunk_count.get(rank, 0) >= 2:
                continue
            if any(_jaccard(tokens, prev) > 0.72 for prev in selected_token_sets):
                continue
            selected.append((rank, sentence))
            selected_token_sets.append(tokens)
            per_chunk_count[rank] = per_chunk_count.get(rank, 0) + 1

        if not selected:
            first_snippet = " ".join(contexts[0].chunk.content.split())[:320].rstrip()
            selected = [(1, f"{first_snippet}.")]

        safe_query = safe_markdown_inline(query)
        if mode == "exam_prep":
            lines = [
                f"### NCLEX / Nursing Exam Review: *{safe_query}*",
                "",
                "**High-Yield Key Facts:**",
            ]
            for rank, sentence in selected:
                lines.append(f"- {sentence} [{rank}]")

            lines.extend(["", "**Active-Recall Self-Check:**"])
            seen: set[str] = set()
            prompt_num = 1
            for rank, item in enumerate(contexts[:3], start=1):
                meta = item.chunk.metadata
                book = meta.get("book", item.chunk.source)
                chapter = meta.get("chapter", "General")
                page = meta.get("page", "?")
                key = f"{book}::{chapter}::{page}"
                if key in seen:
                    continue
                seen.add(key)
                lines.append(
                    f"{prompt_num}. Based on *{book}* ({chapter}, p. {page}) [{rank}], "
                    f"what priority nursing assessments or interventions apply to *{safe_query}*?"
                )
                prompt_num += 1
            lines.extend(
                [
                    "",
                    "> *Source: OpenStax Nursing Textbooks (Access for free at openstax.org). "
                    "Educational exam prep only—not clinical medical advice.*",
                ]
            )
            return "\n".join(lines), "extractive-offline"

        lines = [
            f"### Clinical Nursing Tutor Answer: *{safe_query}*",
            "",
            "**Evidence-Based Clinical Answer:**",
        ]
        for rank, sentence in selected:
            lines.append(f"- {sentence} [{rank}]")

        primary = contexts[0].chunk.metadata
        book = primary.get("book", contexts[0].chunk.source)
        chapter = primary.get("chapter", "General")
        page = primary.get("page", "?")
        lines.extend(
            [
                "",
                f"**Primary Study Reference:** *{book}* — {chapter} (p. {page}) [1].",
                "",
                "> *Educational Note: Grounded in OpenStax Nursing textbooks "
                "(Access for free at openstax.org) for study only—not medical advice.*",
            ]
        )
        return "\n".join(lines), "extractive-offline"


class GeminiTutorGenerator:
    """Grounded Gemini LLM generator using `google-genai` with automatic model fallback chain."""

    def __init__(
        self,
        *,
        api_key: str,
        model_chain: Sequence[str],
        token_budget: int = 2400,
    ) -> None:
        self.client = genai.Client(api_key=api_key)
        self.model_chain = list(model_chain)
        self.token_budget = token_budget
        self._fallback = ExtractiveTutorGenerator()

    def generate(
        self,
        query: str,
        contexts: Sequence[RetrievedChunk],
        *,
        mode: StudyMode = "tutor",
    ) -> tuple[str, str]:
        if not contexts:
            return self._fallback.generate(query, contexts, mode=mode)

        source_block, included, _ = assemble_source_block(
            contexts,
            token_budget=self.token_budget,
        )
        prompt = build_grounded_prompt(query, source_block, mode=mode)
        safe_query = safe_markdown_inline(query)
        heading = (
            f"### NCLEX / Nursing Exam Review: *{safe_query}*"
            if mode == "exam_prep"
            else f"### Clinical Nursing Tutor Answer: *{safe_query}*"
        )

        for model_name in self.model_chain:
            try:
                response = self.client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=types.GenerateContentConfig(temperature=0.1),
                )
                text = (response.text or "").strip()
                if text:
                    if REFUSAL_MESSAGE in text:
                        return REFUSAL_MESSAGE, model_name
                    return f"{heading}\n\n{text}", model_name
            except Exception:
                continue

        # Automatic graceful fallback if API quota/network fails.
        answer, _ = self._fallback.generate(query, included, mode=mode)
        return answer, "extractive-fallback"
