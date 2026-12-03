from __future__ import annotations

from collections.abc import Sequence

from naive_agi.models import Chunk, Document


class FixedSizeChunker:
    """Word-boundary-aware overlapping character chunker."""

    def __init__(self, chunk_size: int = 900, chunk_overlap: int = 150) -> None:
        if chunk_size <= 0:
            msg = f"chunk_size must be positive, got {chunk_size}"
            raise ValueError(msg)
        if chunk_overlap < 0:
            msg = f"chunk_overlap must be non-negative, got {chunk_overlap}"
            raise ValueError(msg)
        if chunk_overlap >= chunk_size:
            msg = (
                f"chunk_overlap ({chunk_overlap}) must be strictly less than "
                f"chunk_size ({chunk_size})"
            )
            raise ValueError(msg)

        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def chunk(self, documents: Sequence[Document]) -> list[Chunk]:
        chunks: list[Chunk] = []

        for doc in documents:
            text = doc.content.strip()
            if not text:
                continue

            start = 0
            chunk_index = 0
            text_len = len(text)

            while start < text_len:
                while start < text_len and text[start].isspace():
                    start += 1
                if start >= text_len:
                    break

                end = min(start + self.chunk_size, text_len)
                split_pos = end

                if end < text_len and not text[end].isspace():
                    min_split = start + self.chunk_overlap + 1
                    for pos in range(end, min_split - 1, -1):
                        if text[pos - 1].isspace():
                            split_pos = pos
                            break

                piece = text[start:split_pos].strip()
                if piece:
                    chunks.append(
                        Chunk(
                            id=f"{doc.id}::chunk-{chunk_index}",
                            document_id=doc.id,
                            content=piece,
                            index=chunk_index,
                            source=doc.source,
                            metadata=dict(doc.metadata),
                        )
                    )
                    chunk_index += 1

                if split_pos >= text_len:
                    break

                next_start = max(split_pos - self.chunk_overlap, start + 1)
                if next_start < split_pos and not text[next_start - 1].isspace():
                    ws_pos = next_start
                    while ws_pos < split_pos and not text[ws_pos].isspace():
                        ws_pos += 1
                    if ws_pos < split_pos or (ws_pos == split_pos and text[ws_pos].isspace()):
                        while ws_pos < text_len and text[ws_pos].isspace():
                            ws_pos += 1
                        next_start = ws_pos
                start = next_start

        return chunks
