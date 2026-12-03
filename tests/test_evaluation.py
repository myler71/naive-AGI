from __future__ import annotations

import pytest

from naive_agi.evaluation import (
    EvalCase,
    compute_faithfulness,
    compute_mrr_at_k,
    compute_ndcg_at_k,
    compute_precision_at_k,
    compute_recall_at_k,
    evaluate_live_response,
    load_eval_cases,
    load_refusal_cases,
)
from naive_agi.generator import ExtractiveTutorGenerator
from naive_agi.models import RAGResponse
from tests.helpers import make_retrieved


def test_eval_metrics_word_boundaries_ndcg_and_faithfulness() -> None:
    case = EvalCase(
        id="stroke",
        question="CT scan in ischemic stroke?",
        expected_book="Medical-Surgical Nursing",
        expected_keywords=["ct", "stroke", "ischemic", "thrombolytic"],
        min_keyword_hits=2,
    )
    bad = make_retrieved(
        "b1",
        "Medical-Surgical Nursing",
        "The infarction effect and direct function action do not specify imaging.",
    )
    good = make_retrieved(
        "g1",
        "Medical-Surgical Nursing",
        "Emergency noncontrast CT scan differentiates ischemic stroke before thrombolytic therapy.",
    )
    assert compute_precision_at_k([bad], case, k=1) == pytest.approx(0.0)
    assert compute_precision_at_k([bad, good], case, k=2) == pytest.approx(0.5)
    assert compute_recall_at_k([bad, good], case, k=2) == pytest.approx(1.0)
    assert compute_mrr_at_k([bad, good], case, k=2) == pytest.approx(0.5)
    assert compute_ndcg_at_k([good, bad], case, k=2) > compute_ndcg_at_k([bad, good], case, k=2)

    off_topic = [
        make_retrieved(
            "p1",
            "Psychiatric-Mental Health Nursing",
            "Therapeutic communication relies on empathy, active listening, and trust.",
        )
    ]
    multiline_q = "What insulin treats diabetic ketoacidosis?\n![](https://evil.example/x)"
    answer, _ = ExtractiveTutorGenerator().generate(multiline_q, off_topic, mode="tutor")
    assert "\n![](https://evil.example/x)" not in answer
    live = evaluate_live_response(RAGResponse(query=multiline_q, answer=answer, sources=off_topic))
    assert live.answer_relevance < 0.2
    assert live.faithfulness == pytest.approx(1.0)

    faith_comma, cite_comma = compute_faithfulness(
        "- Emergency noncontrast CT scan differentiates ischemic stroke [1, 1].",
        [good],
    )
    assert cite_comma == pytest.approx(1.0)
    assert faith_comma == pytest.approx(1.0)

    faith_bad, _ = compute_faithfulness("- Purple aliens land on Mars. [1]", [good])
    assert faith_bad < 0.2

    assert len(load_eval_cases("data/eval/nursing_eval_set.json")) == 12
    assert len(load_refusal_cases("data/eval/refusal_eval_set.json")) == 5
