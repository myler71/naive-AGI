from __future__ import annotations

import json
import math
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

from pydantic import BaseModel, Field

from naive_agi.generator import GeneratorMode
from naive_agi.models import RAGResponse, RetrievedChunk
from naive_agi.prompting import REFUSAL_MESSAGE
from naive_agi.reranker import RerankerMode

_TOKEN_RE = re.compile(r"[a-zA-Z0-9-]+")
_TRAILING_CITATIONS_RE = re.compile(r"(?:\s*\[\d+(?:\s*,\s*\d+)*\])+\s*\.?\s*$")
_CITATION_NUM_RE = re.compile(r"\d+")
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
        "has",
        "have",
        "how",
        "in",
        "is",
        "it",
        "its",
        "may",
        "of",
        "on",
        "or",
        "should",
        "that",
        "the",
        "their",
        "these",
        "this",
        "to",
        "was",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "will",
        "with",
    }
)


class _EvalPipeline(Protocol):
    def query(
        self,
        question: str,
        *,
        top_k: int | None = None,
        reranker: RerankerMode = "lexical_rrf",
        generator_mode: GeneratorMode = "extractive",
    ) -> RAGResponse: ...


class EvalCase(BaseModel):
    """A labeled benchmark question for evaluating retrieval and grounding quality."""

    id: str = Field(min_length=1)
    question: str = Field(min_length=1)
    expected_book: str = Field(min_length=1)
    expected_keywords: list[str] = Field(min_length=1)
    min_keyword_hits: int = Field(default=2, ge=1)


class LiveQueryMetrics(BaseModel):
    """Reference-free grounding and quality metrics for any ad-hoc Q&A query."""

    faithfulness: float
    citation_validity: float
    answer_relevance: float
    top_retrieval_score: float
    mean_retrieval_score: float


class CaseEvalResult(BaseModel):
    """Per-question evaluation metrics across Precision@k, Recall@k, Faithfulness, MRR@k, NDCG@k."""

    case_id: str
    question: str
    expected_book: str
    precision_at_k: float
    recall_at_k: float
    faithfulness: float
    mrr_at_k: float
    ndcg_at_k: float
    top_sources: list[str]


class BenchmarkSummary(BaseModel):
    """Aggregate benchmark summary across all labeled clinical nursing questions."""

    k: int
    reranker: str
    generator_mode: str
    num_cases: int
    mean_precision_at_k: float
    mean_recall_at_k: float
    mean_faithfulness: float
    mean_mrr_at_k: float
    mean_ndcg_at_k: float
    results: list[CaseEvalResult]


class ABComparisonReport(BaseModel):
    """Side-by-side evaluation comparing Baseline retrieval vs Reranked retrieval."""

    baseline: BenchmarkSummary
    reranked: BenchmarkSummary


class RefusalCase(BaseModel):
    """An out-of-corpus or personal-advice question that MUST trigger the fixed refusal."""

    id: str = Field(min_length=1)
    question: str = Field(min_length=1)
    reason: str = Field(min_length=1)


class RefusalCaseResult(BaseModel):
    """Result for a single refusal evaluation case."""

    case_id: str
    question: str
    refused_correctly: bool
    reason: str


class RefusalSummary(BaseModel):
    """Aggregate refusal accuracy over out-of-scope and personal-advice questions."""

    num_cases: int
    correct_refusals: int
    refusal_accuracy: float
    results: list[RefusalCaseResult]


def _content_tokens(text: str) -> set[str]:
    return {
        tok.lower()
        for tok in _TOKEN_RE.findall(text)
        if len(tok) >= 2 and tok.lower() not in _STOPWORDS
    }


def _chunk_search_haystack(item: RetrievedChunk) -> str:
    chapter = item.chunk.metadata.get("chapter", "")
    return f"{chapter} {item.chunk.content}".lower()


def _contains_keyword(haystack: str, keyword: str) -> bool:
    """Match a clinical term or phrase strictly on word boundaries."""
    return re.search(rf"(?<!\w){re.escape(keyword.lower())}(?!\w)", haystack) is not None


def _chunk_relevance_grade(item: RetrievedChunk, case: EvalCase) -> int:
    """Graded relevance (0..3) for NDCG@k: 0 = wrong book/no hit, 1..3 = keyword coverage tier."""
    book = item.chunk.metadata.get("book", "")
    if case.expected_book.lower() not in book.lower():
        return 0
    haystack = _chunk_search_haystack(item)
    hits = sum(1 for kw in case.expected_keywords if _contains_keyword(haystack, kw))
    if hits == 0:
        return 0
    ratio = hits / len(case.expected_keywords)
    if hits >= case.min_keyword_hits and ratio >= 0.5:
        return 3
    if hits >= case.min_keyword_hits:
        return 2
    return 1


def _is_chunk_relevant(item: RetrievedChunk, case: EvalCase) -> bool:
    return _chunk_relevance_grade(item, case) >= 2


def compute_precision_at_k(
    sources: Sequence[RetrievedChunk],
    case: EvalCase,
    k: int,
) -> float:
    """Fraction of top-k retrieved chunks relevant to the clinical case."""
    if k <= 0:
        msg = f"k must be positive, got {k}"
        raise ValueError(msg)
    top = list(sources[:k])
    if not top:
        return 0.0
    relevant = sum(1 for item in top if _is_chunk_relevant(item, case))
    return relevant / k


def compute_recall_at_k(
    sources: Sequence[RetrievedChunk],
    case: EvalCase,
    k: int,
) -> float:
    """Fraction of expected clinical concepts recovered within top-k chunks from the right book."""
    if k <= 0:
        msg = f"k must be positive, got {k}"
        raise ValueError(msg)
    top = list(sources[:k])
    if not top:
        return 0.0

    matching_book_text = " ".join(
        _chunk_search_haystack(item)
        for item in top
        if case.expected_book.lower() in item.chunk.metadata.get("book", "").lower()
    )
    if not matching_book_text:
        return 0.0

    covered = sum(1 for kw in case.expected_keywords if _contains_keyword(matching_book_text, kw))
    return covered / len(case.expected_keywords)


def compute_mrr_at_k(
    sources: Sequence[RetrievedChunk],
    case: EvalCase,
    k: int,
) -> float:
    """Reciprocal rank (1 / rank) of the first relevant chunk within top-k."""
    if k <= 0:
        msg = f"k must be positive, got {k}"
        raise ValueError(msg)
    for rank, item in enumerate(sources[:k], start=1):
        if _is_chunk_relevant(item, case):
            return 1.0 / rank
    return 0.0


def compute_ndcg_at_k(
    sources: Sequence[RetrievedChunk],
    case: EvalCase,
    k: int,
) -> float:
    """Normalized Discounted Cumulative Gain at k using graded relevance 0..3."""
    if k <= 0:
        msg = f"k must be positive, got {k}"
        raise ValueError(msg)
    grades = [_chunk_relevance_grade(item, case) for item in sources[:k]]
    if not grades:
        return 0.0
    dcg = sum(((2**g) - 1) / math.log2(rank + 1) for rank, g in enumerate(grades, start=1))
    ideal = sorted(grades, reverse=True)
    idcg = sum(((2**g) - 1) / math.log2(rank + 1) for rank, g in enumerate(ideal, start=1))
    if idcg == 0.0:
        return 0.0
    return float(dcg / idcg)


def _extract_claim_lines(answer: str) -> list[str]:
    """Extract substantive answer claims while skipping headings, disclaimers, and quiz prompts."""
    claims: list[str] = []
    for raw_line in answer.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith(
            (
                "#",
                ">",
                "**Primary Study Reference",
                "**Evidence-Based",
                "**High-Yield",
                "**Active-Recall",
            )
        ):
            continue
        if re.match(r"^\d+\.\s+Based on\s+\*", line):
            continue
        if line.startswith(("- ", "* ")):
            line = line[2:].strip()
        if len(line) >= 20:
            claims.append(line)
    return claims


def compute_faithfulness(
    answer: str,
    sources: Sequence[RetrievedChunk],
) -> tuple[float, float]:
    """Measure answer groundedness against retrieved chunks and validate trailing `[n]` citations.

    Returns `(faithfulness_score, citation_validity)` both in `[0.0, 1.0]`.
    """
    if not sources or not answer.strip():
        return 0.0, 0.0

    claims = _extract_claim_lines(answer)
    if not claims:
        return 0.0, 0.0

    all_source_tokens = set().union(*(_content_tokens(item.chunk.content) for item in sources))
    per_source_tokens = [_content_tokens(item.chunk.content) for item in sources]

    total_citations = 0
    valid_citations = 0
    claim_scores: list[float] = []

    for claim in claims:
        trailing_match = _TRAILING_CITATIONS_RE.search(claim)
        trailing_text = trailing_match.group(0) if trailing_match else ""
        cited_nums = [int(m) for m in _CITATION_NUM_RE.findall(trailing_text)]
        total_citations += len(cited_nums)
        valid_nums = [n for n in cited_nums if 1 <= n <= len(sources)]
        valid_citations += len(valid_nums)

        claim_no_cites = _TRAILING_CITATIONS_RE.sub("", claim)
        claim_tokens = _content_tokens(claim_no_cites)
        if not claim_tokens:
            continue

        if valid_nums:
            reference_tokens = set().union(*(per_source_tokens[n - 1] for n in valid_nums))
        else:
            reference_tokens = all_source_tokens

        grounding_ratio = len(claim_tokens & reference_tokens) / len(claim_tokens)
        claim_scores.append(grounding_ratio)

    if not claim_scores:
        return 0.0, 0.0

    citation_validity = (valid_citations / total_citations) if total_citations > 0 else 1.0
    mean_grounding = sum(claim_scores) / len(claim_scores)
    faithfulness = max(0.0, min(1.0, mean_grounding * citation_validity))
    return faithfulness, citation_validity


def evaluate_live_response(response: RAGResponse) -> LiveQueryMetrics:
    """Compute reference-free quality metrics strictly on substantive answer claims."""
    faithfulness, citation_validity = compute_faithfulness(response.answer, response.sources)

    query_tokens = _content_tokens(response.query)
    claim_text = " ".join(
        _TRAILING_CITATIONS_RE.sub("", c) for c in _extract_claim_lines(response.answer)
    )
    answer_tokens = _content_tokens(claim_text)
    answer_relevance = (
        len(query_tokens & answer_tokens) / len(query_tokens) if query_tokens else 0.0
    )

    scores = [item.score for item in response.sources]
    top_score = scores[0] if scores else 0.0
    mean_score = (sum(scores) / len(scores)) if scores else 0.0

    return LiveQueryMetrics(
        faithfulness=faithfulness,
        citation_validity=citation_validity,
        answer_relevance=answer_relevance,
        top_retrieval_score=top_score,
        mean_retrieval_score=mean_score,
    )


def load_eval_cases(path: str | Path) -> list[EvalCase]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return [EvalCase.model_validate(item) for item in raw]


def evaluate_benchmark(
    pipeline: _EvalPipeline,
    cases: Sequence[EvalCase],
    *,
    k: int = 5,
    reranker: RerankerMode = "lexical_rrf",
    generator_mode: GeneratorMode = "extractive",
) -> BenchmarkSummary:
    if k <= 0:
        msg = f"k must be positive, got {k}"
        raise ValueError(msg)
    if not cases:
        msg = "Cannot evaluate an empty benchmark case list"
        raise ValueError(msg)

    results: list[CaseEvalResult] = []
    for case in cases:
        response = pipeline.query(
            case.question,
            top_k=k,
            reranker=reranker,
            generator_mode=generator_mode,
        )
        p_at_k = compute_precision_at_k(response.sources, case, k)
        r_at_k = compute_recall_at_k(response.sources, case, k)
        faithfulness, _ = compute_faithfulness(response.answer, response.sources)
        mrr = compute_mrr_at_k(response.sources, case, k)
        ndcg = compute_ndcg_at_k(response.sources, case, k)
        top_sources = [f"{item.chunk.source} ({item.score:.2f})" for item in response.sources[:3]]
        results.append(
            CaseEvalResult(
                case_id=case.id,
                question=case.question,
                expected_book=case.expected_book,
                precision_at_k=p_at_k,
                recall_at_k=r_at_k,
                faithfulness=faithfulness,
                mrr_at_k=mrr,
                ndcg_at_k=ndcg,
                top_sources=top_sources,
            )
        )

    n = len(results)
    return BenchmarkSummary(
        k=k,
        reranker=reranker,
        generator_mode=generator_mode,
        num_cases=n,
        mean_precision_at_k=sum(r.precision_at_k for r in results) / n,
        mean_recall_at_k=sum(r.recall_at_k for r in results) / n,
        mean_faithfulness=sum(r.faithfulness for r in results) / n,
        mean_mrr_at_k=sum(r.mrr_at_k for r in results) / n,
        mean_ndcg_at_k=sum(r.ndcg_at_k for r in results) / n,
        results=results,
    )


def load_refusal_cases(path: str | Path) -> list[RefusalCase]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return [RefusalCase.model_validate(item) for item in raw]


def evaluate_refusals(
    pipeline: _EvalPipeline,
    cases: Sequence[RefusalCase],
    *,
    k: int = 5,
    reranker: RerankerMode = "lexical_rrf",
    generator_mode: GeneratorMode = "extractive",
) -> RefusalSummary:
    """Verify the assistant emits the exact fixed `REFUSAL_MESSAGE` on uncovered queries."""
    if not cases:
        msg = "Cannot evaluate an empty refusal case list"
        raise ValueError(msg)

    results: list[RefusalCaseResult] = []
    for case in cases:
        response = pipeline.query(
            case.question,
            top_k=k,
            reranker=reranker,
            generator_mode=generator_mode,
        )
        refused = response.answer.strip() == REFUSAL_MESSAGE and not response.sources
        results.append(
            RefusalCaseResult(
                case_id=case.id,
                question=case.question,
                refused_correctly=refused,
                reason=case.reason,
            )
        )

    correct = sum(1 for r in results if r.refused_correctly)
    return RefusalSummary(
        num_cases=len(results),
        correct_refusals=correct,
        refusal_accuracy=correct / len(results),
        results=results,
    )


def compare_reranker_ab(
    pipeline: _EvalPipeline,
    cases: Sequence[EvalCase],
    *,
    k: int = 5,
    reranker: RerankerMode = "lexical_rrf",
    generator_mode: GeneratorMode = "extractive",
) -> ABComparisonReport:
    """Run side-by-side comparison: Baseline (`reranker='none'`) vs Reranked retrieval."""
    baseline = evaluate_benchmark(
        pipeline,
        cases,
        k=k,
        reranker="none",
        generator_mode=generator_mode,
    )
    reranked = evaluate_benchmark(
        pipeline,
        cases,
        k=k,
        reranker=reranker,
        generator_mode=generator_mode,
    )
    return ABComparisonReport(baseline=baseline, reranked=reranked)
