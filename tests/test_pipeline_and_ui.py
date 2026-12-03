from __future__ import annotations

from pathlib import Path

import pytest

from naive_agi.config import Settings
from naive_agi.evaluation import (
    compare_reranker_ab,
    evaluate_refusals,
    load_eval_cases,
    load_refusal_cases,
)
from naive_agi.pipeline import NaiveRAGPipeline
from naive_agi.prompting import REFUSAL_MESSAGE
from naive_agi.ui import build_demo
from tests.helpers import create_sample_pdf


def test_pipeline_corrupt_cache_recovery_refusals_and_gradio_build(tmp_path: Path) -> None:
    pdf_dir = tmp_path / "pdfs"
    pdf_dir.mkdir()
    create_sample_pdf(
        pdf_dir / "medsurg.pdf",
        "Medical-Surgical Nursing",
        [
            "Sepsis and septic shock cause persistent hypotension, elevated serum lactate, "
            "and organ hypoperfusion requiring immediate broad-spectrum antibiotics and fluids."
        ],
    )
    cfg = Settings(_env_file=None, chunk_size=400, chunk_overlap=60)
    pipe = NaiveRAGPipeline.load_or_build(pdf_dir, tmp_path / "cache", settings=cfg)
    assert pipe.chunk_count >= 1

    # Corrupt cache -> automatic rebuild recovery
    (tmp_path / "cache" / "vectorizer.json").write_text("{broken", encoding="utf-8")
    recovered = NaiveRAGPipeline.load_or_build(pdf_dir, tmp_path / "cache", settings=cfg)
    assert recovered.chunk_count == pipe.chunk_count

    # Fixed refusal on personal Rx and uncovered queries
    personal = recovered.query("Should I stop taking my prescribed lisinopril today?")
    assert personal.answer == REFUSAL_MESSAGE
    assert personal.sources == []
    assert personal.trace is not None and personal.trace.abstained is True

    refusal_summary = evaluate_refusals(
        recovered,
        load_refusal_cases("data/eval/refusal_eval_set.json"),
        k=3,
    )
    assert refusal_summary.refusal_accuracy == pytest.approx(1.0)

    sepsis_case = load_eval_cases("data/eval/nursing_eval_set.json")[1]
    ab = compare_reranker_ab(recovered, [sepsis_case], k=1, reranker="lexical_rrf")
    assert ab.reranked.mean_faithfulness == pytest.approx(1.0)

    demo = build_demo(recovered, eval_path=tmp_path / "missing.json")
    assert demo.title == "naive-AGI — OpenStax Clinical Nursing Tutor RAG"
