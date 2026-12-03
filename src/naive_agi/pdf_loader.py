from __future__ import annotations

import bisect
import re
from pathlib import Path

import pymupdf

from naive_agi.models import Document

_OPENSTAX_FOOTER_RE = re.compile(r"Access for free at openstax\.org\.?", re.IGNORECASE)
_MULTI_SPACE_RE = re.compile(r"[ \t]+")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")
_INDEX_PAGE_RE = re.compile(r"^\s*(?:index|contents|references)\s*$", re.IGNORECASE)


def _clean_page_text(raw_text: str) -> str:
    text = _OPENSTAX_FOOTER_RE.sub("", raw_text)
    lines = [_MULTI_SPACE_RE.sub(" ", line).strip() for line in text.splitlines()]
    cleaned_lines = [line for line in lines if line and not line.isdigit()]
    joined = "\n".join(cleaned_lines)
    return _MULTI_NEWLINE_RE.sub("\n\n", joined).strip()


def _looks_like_toc_or_index(text: str) -> bool:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        return True
    if _INDEX_PAGE_RE.match(lines[0]):
        return True
    short_numbered = sum(
        1 for line in lines if len(line) < 90 and re.search(r"(?:\.{2,}|\s)\d{1,4}$", line)
    )
    return len(lines) >= 12 and (short_numbered / len(lines)) >= 0.45


def _extract_chapter_map(doc: pymupdf.Document) -> tuple[list[int], list[str]]:
    toc = doc.get_toc(simple=True)
    entries: list[tuple[int, str]] = []
    for item in toc:
        if len(item) < 3:
            continue
        level, title, page_num = int(item[0]), str(item[1]).strip(), int(item[2])
        if level == 1 and title and page_num >= 1:
            entries.append((page_num, " ".join(title.split())))
    if not entries:
        return [], []
    entries.sort(key=lambda pair: pair[0])
    return [pair[0] for pair in entries], [pair[1] for pair in entries]


def _chapter_for_page(page_num: int, start_pages: list[int], titles: list[str]) -> str:
    if not start_pages:
        return "General"
    idx = bisect.bisect_right(start_pages, page_num) - 1
    if idx < 0:
        return "Front Matter"
    return titles[idx]


class OpenStaxPdfLoader:
    """Loads OpenStax Nursing PDF textbooks page-by-page with chapter & page metadata.

    Rejects symlinked PDFs and any resolved path outside the configured root directory.
    """

    def __init__(
        self,
        directory: str | Path,
        *,
        min_chars: int = 120,
        skip_toc_and_index: bool = True,
    ) -> None:
        if min_chars < 0:
            msg = f"min_chars must be non-negative, got {min_chars}"
            raise ValueError(msg)
        self.directory = Path(directory)
        self.min_chars = min_chars
        self.skip_toc_and_index = skip_toc_and_index

    def discover_pdfs(self) -> list[Path]:
        if not self.directory.exists():
            msg = f"PDF resources directory does not exist: {self.directory}"
            raise FileNotFoundError(msg)
        if not self.directory.is_dir():
            msg = f"Expected a directory path, got file: {self.directory}"
            raise NotADirectoryError(msg)

        root = self.directory.resolve()
        pdf_paths: list[Path] = []
        for path in sorted(self.directory.rglob("*")):
            if path.suffix.lower() != ".pdf":
                continue
            if path.is_symlink():
                msg = f"Refusing to load symlinked PDF: {path}"
                raise ValueError(msg)
            resolved = path.resolve()
            if not resolved.is_relative_to(root):
                msg = f"Refusing to load PDF outside resources directory: {path}"
                raise ValueError(msg)
            if resolved.is_file():
                pdf_paths.append(resolved)
        return pdf_paths

    def load(self) -> list[Document]:
        root = self.directory.resolve()
        documents: list[Document] = []

        for pdf_path in self.discover_pdfs():
            rel_path = pdf_path.relative_to(root).as_posix()
            with pymupdf.open(pdf_path) as pdf_doc:  # type: ignore[no-untyped-call]
                raw_title = (pdf_doc.metadata or {}).get("title", "")
                book_title = (
                    str(raw_title).strip()
                    if raw_title and str(raw_title).strip()
                    else pdf_path.stem.replace("-WEB", "").replace("_", " ").strip()
                )
                start_pages, chapter_titles = _extract_chapter_map(pdf_doc)

                for page_idx in range(len(pdf_doc)):
                    page_num = page_idx + 1
                    chapter = _chapter_for_page(page_num, start_pages, chapter_titles)
                    if self.skip_toc_and_index and chapter.lower() in {
                        "front matter",
                        "preface",
                        "index",
                        "references",
                        "answer key",
                    }:
                        continue

                    cleaned = _clean_page_text(str(pdf_doc[page_idx].get_text("text")))
                    if len(cleaned) < self.min_chars:
                        continue
                    if self.skip_toc_and_index and _looks_like_toc_or_index(cleaned):
                        continue

                    documents.append(
                        Document(
                            id=f"{rel_path}::p{page_num}",
                            content=cleaned,
                            source=f"{book_title} (p. {page_num})",
                            metadata={
                                "book": book_title,
                                "chapter": chapter,
                                "page": str(page_num),
                                "file": rel_path,
                            },
                        )
                    )

        return documents
