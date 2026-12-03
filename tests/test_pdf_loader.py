from __future__ import annotations

from pathlib import Path

import pytest

from naive_agi.pdf_loader import OpenStaxPdfLoader
from tests.helpers import create_sample_pdf


def test_pdf_loader_extracts_chapter_metadata_and_blocks_symlinks(tmp_path: Path) -> None:
    pdf_dir = tmp_path / "pdfs"
    pdf_dir.mkdir()
    body = (
        "Diabetic ketoacidosis is an acute metabolic emergency characterized by "
        "hyperglycemia, ketonemia, metabolic acidosis, and severe dehydration requiring "
        "regular insulin infusion and isotonic fluids."
    )
    create_sample_pdf(pdf_dir / "ms.pdf", "Medical-Surgical Nursing", [body])

    docs = OpenStaxPdfLoader(pdf_dir, min_chars=50).load()
    assert len(docs) == 1
    assert docs[0].metadata["book"] == "Medical-Surgical Nursing"
    assert docs[0].metadata["chapter"] == "Chapter 1 Clinical Nursing"
    assert docs[0].metadata["page"] == "1"

    outside = tmp_path / "outside.pdf"
    create_sample_pdf(outside, "Outside", [body])
    (pdf_dir / "leak.pdf").symlink_to(outside)

    with pytest.raises(ValueError, match="symlinked PDF"):
        OpenStaxPdfLoader(pdf_dir, min_chars=50).load()
