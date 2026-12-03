from __future__ import annotations

import math
import re
from collections.abc import Sequence
from typing import Literal

from naive_agi.models import RetrievedChunk

StudyMode = Literal["tutor", "exam_prep"]

REFUSAL_MESSAGE = (
    "INSUFFICIENT_CORPUS_EVIDENCE: The indexed medical-knowledge corpus does not contain "
    "sufficient grounded evidence to answer this question reliably. This assistant provides "
    "general medical knowledge from its indexed references only—not personal diagnosis or "
    "treatment advice."
)

_MD_ESCAPE_RE = re.compile(r"([\\*_`\[\]<>])")


def safe_markdown_inline(text: str) -> str:
    """Collapse newlines/whitespace and escape Markdown metacharacters for inline display."""
    single_line = " ".join(text.split())
    return _MD_ESCAPE_RE.sub(r"\\\1", single_line)


def estimate_tokens(text: str) -> int:
    """Fast character-based token estimate (~4 chars/token) for context budgeting."""
    if not text:
        return 0
    return max(1, math.ceil(len(text) / 4))


def assemble_source_block(
    contexts: Sequence[RetrievedChunk],
    *,
    token_budget: int = 2400,
) -> tuple[str, list[RetrievedChunk], int]:
    """Assemble retrieved chunks into a numbered SOURCE block within a strict token budget.

    Returns `(source_block_text, included_contexts, estimated_tokens)`.
    """
    if token_budget <= 0:
        msg = f"token_budget must be positive, got {token_budget}"
        raise ValueError(msg)

    blocks: list[str] = []
    included: list[RetrievedChunk] = []
    used_tokens = 0

    for rank, item in enumerate(contexts, start=1):
        meta = item.chunk.metadata
        book = meta.get("book", item.chunk.source)
        chapter = meta.get("chapter", "General")
        page = meta.get("page", "?")
        header = f"[{rank}] {book} | {chapter} | p. {page}"
        entry = f"{header}\n{item.chunk.content.strip()}"
        entry_tokens = estimate_tokens(entry)

        if included and (used_tokens + entry_tokens) > token_budget:
            break
        blocks.append(entry)
        included.append(item)
        used_tokens += entry_tokens

    return "\n\n---\n\n".join(blocks), included, used_tokens


def build_grounded_prompt(
    query: str,
    source_block: str,
    *,
    mode: StudyMode = "tutor",
) -> str:
    """Build a structured clinical prompt (Role, Task, Constraints, Format, SOURCE block)."""
    cleaned_query = " ".join(query.split())
    if mode == "exam_prep":
        role_task = (
            "ROLE: You are an expert NCLEX & Clinical Nursing Exam Prep Tutor.\n"
            "TASK: Using ONLY the provided OpenStax Nursing SOURCE passages, produce a "
            "concise high-yield exam review for the student's question."
        )
        output_format = (
            "FORMAT (Markdown):\n"
            "1. Start with `**High-Yield Key Facts:**` followed by 3-5 crisp bullet points. "
            "Every bullet MUST end with inline source citation(s) like `[1]` or `[1][2]`.\n"
            "2. Add `**Active-Recall Self-Check:**` with 2 short practice questions grounded "
            "in the cited passages.\n"
            "3. End with a 1-line educational disclaimer."
        )
    else:
        role_task = (
            "ROLE: You are a careful, evidence-based Clinical Nursing Tutor.\n"
            "TASK: Answer the student's nursing question using ONLY the provided "
            "OpenStax Nursing SOURCE passages."
        )
        output_format = (
            "FORMAT (Markdown):\n"
            "1. Start with `**Evidence-Based Clinical Answer:**` followed by 3-5 clear "
            "bullet points synthesizing the passages. Every bullet MUST end with inline "
            "citation(s) like `[1]` or `[2]`.\n"
            "2. Add `**Primary Study Reference:**` naming the top textbook, chapter, and page.\n"
            "3. End with a 1-line educational disclaimer (study tool only, not medical advice)."
        )

    constraints = (
        "STRICT GROUNDING CONSTRAINTS:\n"
        "- Use ONLY facts explicitly supported by the SOURCE passages below.\n"
        "- Reuse key clinical terms from the SOURCE passages accurately; do NOT invent facts.\n"
        "- ONLY cite numbers `[n]` that exist in the SOURCE block.\n"
        "- Do NOT give personal medical diagnosis or individualized treatment advice.\n"
        "- If the SOURCE passages do not contain enough evidence to answer, reply with this "
        f"EXACT refusal string and nothing else:\n{REFUSAL_MESSAGE}"
    )

    return (
        f"{role_task}\n\n"
        f"{constraints}\n\n"
        f"{output_format}\n\n"
        f"STUDENT QUESTION:\n{cleaned_query}\n\n"
        f"SOURCE PASSAGES:\n{source_block}"
    )
