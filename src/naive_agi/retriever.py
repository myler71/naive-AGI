from __future__ import annotations

import json
import os
import re
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.preprocessing import normalize

from naive_agi.models import Chunk, RetrievedChunk

_ALL_BOOKS_SENTINEL = "All Textbooks"
_TOKEN_PATTERN = r"(?u)\b[a-zA-Z][a-zA-Z0-9-]{1,}\b"


class TfidfVectorStore:
    """Fast, safe-serialized sparse TF-IDF bigram retriever with atomic JSON+NPZ persistence.

    Zero pickle files are ever written or loaded (`scipy.sparse.load_npz` enforces
    `allow_pickle=False`). Serves as Stage-1 first-pass retrieval before shortlist reranking.
    """

    def __init__(self, *, max_features: int = 60_000) -> None:
        if max_features <= 0:
            msg = f"max_features must be positive, got {max_features}"
            raise ValueError(msg)
        self.max_features = max_features
        self._chunks: list[Chunk] = []
        self._count_vectorizer: CountVectorizer | None = None
        self._idf: np.ndarray[Any, np.dtype[np.float64]] | None = None
        self._matrix: sparse.csr_matrix | None = None
        self._books: list[str] = []

    def __len__(self) -> int:
        return len(self._chunks)

    @property
    def books(self) -> list[str]:
        return list(self._books)

    def build(self, chunks: Sequence[Chunk]) -> None:
        if not chunks:
            msg = "Cannot build TfidfVectorStore from empty chunks"
            raise ValueError(msg)

        deduped: dict[str, Chunk] = {}
        for chunk in chunks:
            deduped[chunk.id] = chunk
        ordered_chunks = list(deduped.values())

        vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            sublinear_tf=True,
            max_features=self.max_features,
            stop_words="english",
            token_pattern=_TOKEN_PATTERN,
            norm="l2",
            dtype=np.float32,
        )
        matrix = vectorizer.fit_transform([chunk.content for chunk in ordered_chunks]).tocsr()

        self._chunks = ordered_chunks
        self._count_vectorizer = CountVectorizer(
            ngram_range=(1, 2),
            stop_words="english",
            token_pattern=_TOKEN_PATTERN,
            vocabulary={str(k): int(v) for k, v in vectorizer.vocabulary_.items()},
        )
        self._idf = np.asarray(vectorizer.idf_, dtype=np.float64)
        self._matrix = matrix
        self._books = sorted(
            {
                chunk.metadata.get("book", "")
                for chunk in ordered_chunks
                if chunk.metadata.get("book")
            }
        )

    def _transform_query(self, query: str) -> sparse.csr_matrix:
        if self._count_vectorizer is None or self._idf is None:
            msg = "TfidfVectorStore is not initialized"
            raise RuntimeError(msg)
        counts = self._count_vectorizer.transform([query]).astype(np.float64)
        if counts.nnz == 0:
            return counts.tocsr()
        counts.data = 1.0 + np.log(counts.data)
        weighted = counts.multiply(self._idf).tocsr()
        return normalize(weighted, norm="l2", copy=False).astype(np.float32)

    def search_text(
        self,
        query: str,
        *,
        top_k: int = 20,
        book_filter: str | None = None,
    ) -> list[RetrievedChunk]:
        cleaned = query.strip()
        if not cleaned:
            msg = "query must not be empty"
            raise ValueError(msg)
        if top_k <= 0:
            msg = f"top_k must be positive, got {top_k}"
            raise ValueError(msg)
        if self._count_vectorizer is None or self._matrix is None or not self._chunks:
            return []

        query_vec = self._transform_query(cleaned)
        if query_vec.nnz == 0:
            return []

        scores: np.ndarray[Any, np.dtype[np.float32]] = (
            (self._matrix @ query_vec.T).toarray().ravel()
        )

        active_filter = (
            book_filter.strip()
            if book_filter and book_filter.strip() != _ALL_BOOKS_SENTINEL
            else None
        )

        if active_filter is not None:
            candidate_indices = [
                idx
                for idx, chunk in enumerate(self._chunks)
                if chunk.metadata.get("book") == active_filter and float(scores[idx]) > 0.0
            ]
        else:
            nonzero_idx = np.flatnonzero(scores > 0.0)
            candidate_indices = [int(i) for i in nonzero_idx]

        if not candidate_indices:
            return []

        candidate_indices.sort(key=lambda idx: (-float(scores[idx]), self._chunks[idx].id))
        return [
            RetrievedChunk(
                chunk=self._chunks[idx],
                score=float(scores[idx]),
                initial_rank=rank,
            )
            for rank, idx in enumerate(candidate_indices[:top_k], start=1)
        ]

    def idf_query_coverage(
        self,
        query: str,
        sources: Sequence[RetrievedChunk],
        *,
        stopwords: frozenset[str],
    ) -> tuple[float, int]:
        """Compute IDF-weighted query term coverage in retrieved chunks and OOV token count.

        Out-of-vocabulary (OOV) domain terms receive 1.5x the maximum corpus IDF weight so
        queries about unseen drugs, devices, or species fail the grounding gate cleanly.
        """
        tokens = {
            tok.lower()
            for tok in re.findall(r"[a-zA-Z0-9-]+", query)
            if len(tok) >= 3 and tok.lower() not in stopwords
        }
        if not tokens or not sources:
            return 0.0, len(tokens)

        vocab = (self._count_vectorizer.vocabulary or {}) if self._count_vectorizer else {}
        idf = self._idf
        max_idf = float(idf.max()) if (idf is not None and len(idf) > 0) else 10.0

        combined = " ".join(
            f"{item.chunk.metadata.get('chapter', '')} {item.chunk.content}" for item in sources
        ).lower()

        total_weight = 0.0
        hit_weight = 0.0
        oov_count = 0
        for tok in tokens:
            if tok in vocab and idf is not None:
                weight = float(idf[vocab[tok]])
            else:
                weight = max_idf * 1.5
                oov_count += 1
            total_weight += weight
            if re.search(rf"(?<!\w){re.escape(tok)}(?!\w)", combined) is not None:
                hit_weight += weight

        coverage = (hit_weight / total_weight) if total_weight > 0.0 else 0.0
        return coverage, oov_count

    def save(self, index_dir: str | Path, *, fingerprint: dict[str, Any] | None = None) -> None:
        if self._count_vectorizer is None or self._idf is None or self._matrix is None:
            msg = "Cannot save an unbuilt TfidfVectorStore"
            raise RuntimeError(msg)

        out_dir = Path(index_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        chunks_payload = [chunk.model_dump(mode="json") for chunk in self._chunks]
        vocab_dict = self._count_vectorizer.vocabulary or {}
        vocab_payload = {
            "max_features": self.max_features,
            "vocabulary": {str(k): int(v) for k, v in vocab_dict.items()},
            "idf": [float(v) for v in self._idf],
            "books": self._books,
            "fingerprint": fingerprint or {},
        }

        def _atomic_write_text(target: Path, content: str) -> None:
            fd, tmp_name = tempfile.mkstemp(dir=out_dir, prefix=f".{target.name}.", suffix=".tmp")
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as handle:
                    handle.write(content)
                os.replace(tmp_name, target)
            except BaseException:
                Path(tmp_name).unlink(missing_ok=True)
                raise

        _atomic_write_text(out_dir / "chunks.json", json.dumps(chunks_payload, ensure_ascii=False))

        fd, tmp_npz = tempfile.mkstemp(dir=out_dir, prefix=".matrix.", suffix=".npz")
        os.close(fd)
        try:
            sparse.save_npz(tmp_npz, self._matrix, compressed=True)
            os.replace(tmp_npz, out_dir / "matrix.npz")
        except BaseException:
            Path(tmp_npz).unlink(missing_ok=True)
            raise

        _atomic_write_text(
            out_dir / "vectorizer.json",
            json.dumps(vocab_payload, ensure_ascii=False),
        )

    @classmethod
    def load(
        cls,
        index_dir: str | Path,
        *,
        expected_fingerprint: dict[str, Any] | None = None,
    ) -> TfidfVectorStore | None:
        in_dir = Path(index_dir)
        chunks_path = in_dir / "chunks.json"
        vocab_path = in_dir / "vectorizer.json"
        matrix_path = in_dir / "matrix.npz"
        if not (chunks_path.exists() and vocab_path.exists() and matrix_path.exists()):
            return None

        vocab_payload = json.loads(vocab_path.read_text(encoding="utf-8"))
        if (
            expected_fingerprint is not None
            and vocab_payload.get("fingerprint") != expected_fingerprint
        ):
            return None

        raw_chunks = json.loads(chunks_path.read_text(encoding="utf-8"))
        chunks = [Chunk.model_validate(item) for item in raw_chunks]
        matrix = sparse.load_npz(matrix_path).tocsr()

        if len(chunks) != matrix.shape[0]:
            msg = f"Corrupted index: {len(chunks)} chunks vs {matrix.shape[0]} matrix rows"
            raise ValueError(msg)

        idf = np.asarray(vocab_payload["idf"], dtype=np.float64)
        vocabulary = {str(k): int(v) for k, v in vocab_payload["vocabulary"].items()}

        if len(idf) != matrix.shape[1] or len(vocabulary) != matrix.shape[1]:
            msg = (
                f"Corrupted index: vocab ({len(vocabulary)}) / idf ({len(idf)}) "
                f"do not match matrix columns ({matrix.shape[1]})"
            )
            raise ValueError(msg)

        count_vectorizer = CountVectorizer(
            ngram_range=(1, 2),
            stop_words="english",
            token_pattern=_TOKEN_PATTERN,
            vocabulary=vocabulary,
        )

        store = cls(max_features=int(vocab_payload.get("max_features", 60_000)))
        store._chunks = chunks
        store._count_vectorizer = count_vectorizer
        store._idf = idf
        store._matrix = matrix
        store._books = [str(b) for b in vocab_payload.get("books", [])]
        return store
