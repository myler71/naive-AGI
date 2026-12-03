from __future__ import annotations

from pathlib import Path

import pymupdf

from naive_agi.models import Chunk, RetrievedChunk


def create_sample_pdf(path: Path, title: str, pages: list[str]) -> None:
    """Create a real multi-page PDF with an embedded TOC outline for offline tests."""
    doc = pymupdf.open()  # type: ignore[no-untyped-call]
    doc.set_metadata({"title": title})
    for text in pages:
        page = doc.new_page()
        page.insert_textbox((72, 72, 540, 720), text)
    doc.set_toc([[1, "Chapter 1 Clinical Nursing", 1]])
    doc.save(path)  # type: ignore[no-untyped-call]
    doc.close()  # type: ignore[no-untyped-call]


def make_retrieved(
    chunk_id: str,
    book: str,
    content: str,
    score: float = 0.6,
) -> RetrievedChunk:
    return RetrievedChunk(
        chunk=Chunk(
            id=chunk_id,
            document_id=chunk_id,
            content=content,
            index=0,
            source=f"{book} (p. 10)",
            metadata={"book": book, "chapter": "Ch 1", "page": "10"},
        ),
        score=score,
        initial_rank=1,
    )
