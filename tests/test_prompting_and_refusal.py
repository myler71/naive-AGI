from __future__ import annotations

from naive_agi.generator import ExtractiveTutorGenerator
from naive_agi.prompting import REFUSAL_MESSAGE, assemble_source_block, build_grounded_prompt
from tests.helpers import make_retrieved


def test_token_budgeted_source_prompt_and_fixed_refusal() -> None:
    c1 = make_retrieved(
        "c1",
        "Medical-Surgical Nursing",
        "Diabetic ketoacidosis requires regular insulin infusion and fluid resuscitation.",
    )
    source_block, included, tokens = assemble_source_block([c1], token_budget=200)
    assert len(included) == 1
    assert tokens > 0

    prompt = build_grounded_prompt("What treats DKA?", source_block, mode="tutor")
    assert "STRICT GROUNDING CONSTRAINTS" in prompt
    assert REFUSAL_MESSAGE in prompt

    refusal, model = ExtractiveTutorGenerator().generate("anything", [])
    assert refusal == REFUSAL_MESSAGE
    assert model == "grounded-refusal"
