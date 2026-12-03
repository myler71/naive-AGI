from __future__ import annotations

import argparse
import json
import time
from collections.abc import Sequence
from pathlib import Path

import gradio as gr
from pydantic import ValidationError

from naive_agi.evaluation import (
    compare_reranker_ab,
    evaluate_live_response,
    evaluate_refusals,
    load_eval_cases,
    load_refusal_cases,
)
from naive_agi.generator import GeneratorMode
from naive_agi.pipeline import NaiveRAGPipeline
from naive_agi.prompting import StudyMode
from naive_agi.reranker import RerankerMode

DEFAULT_RESOURCES_DIR = Path("resources/openstax")
DEFAULT_INDEX_DIR = Path("data/processed/nursing_index")
DEFAULT_EVAL_PATH = Path("data/eval/nursing_eval_set.json")
DEFAULT_REFUSAL_PATH = Path("data/eval/refusal_eval_set.json")

_MODE_LABELS: dict[str, StudyMode] = {
    "Clinical Tutor (Q&A)": "tutor",
    "NCLEX Exam Prep / Study Drill": "exam_prep",
}

_RERANKER_LABELS: dict[str, RerankerMode] = {
    "Lexical Cross-Signal + RRF (Offline, Fast)": "lexical_rrf",
    "Gemini Embedding Reranker + RRF (gemini-embedding-001)": "gemini_embed_rrf",
    "Gemini LLM Judge Reranker (0-3 Relevance Score)": "gemini_judge",
    "None (Baseline TF-IDF Only)": "none",
}

_GENERATOR_LABELS: dict[str, GeneratorMode] = {
    "Gemini Grounded LLM (with Offline Fallback)": "gemini",
    "Offline Extractive Tutor (Zero API Calls)": "extractive",
}

_EXAMPLE_QUESTIONS: list[list[object]] = [
    [
        "What are the clinical manifestations and nursing interventions for "
        "diabetic ketoacidosis (DKA)?",
        "Clinical Tutor (Q&A)",
        "All Textbooks",
        4,
    ],
    [
        "How do nurses recognize and manage sepsis and septic shock?",
        "Clinical Tutor (Q&A)",
        "Medical-Surgical Nursing",
        4,
    ],
    [
        "What is the difference between positive and negative symptoms in "
        "schizophrenia spectrum disorder?",
        "NCLEX Exam Prep / Study Drill",
        "Psychiatric-Mental Health Nursing",
        4,
    ],
    [
        "What nursing monitoring and toxicity signs are important for patients taking lithium?",
        "Clinical Tutor (Q&A)",
        "Psychiatric-Mental Health Nursing",
        4,
    ],
    [
        "How should a psychiatric nurse assess suicide risk and ensure patient safety?",
        "NCLEX Exam Prep / Study Drill",
        "All Textbooks",
        4,
    ],
]


def _format_chunks_markdown(
    citations_rows: list[list[object]],
    chunk_texts: list[str],
) -> str:
    if not citations_rows:
        return "_No chunks retrieved (or pipeline abstained due to low confidence)._"
    blocks: list[str] = []
    for row, content in zip(citations_rows, chunk_texts, strict=True):
        cite, book, chapter, page, init_rank, cos_score, rr_score = row
        blocks.append(
            f"#### {cite} {book} — {chapter} (p. {page}) | "
            f"Initial Rank: `#{init_rank}` | Cosine: `{cos_score}` | Rerank: `{rr_score}`\n\n"
            f"{content}\n"
        )
    return "\n---\n\n".join(blocks)


def build_demo(
    pipeline: NaiveRAGPipeline,
    eval_path: str | Path = DEFAULT_EVAL_PATH,
    refusal_path: str | Path = DEFAULT_REFUSAL_PATH,
) -> gr.Blocks:
    """Create the interactive Gradio Q&A, Pipeline Inspector, and A/B Evaluation Dashboard."""
    book_choices = ["All Textbooks", *pipeline.books]
    eval_file = Path(eval_path)
    refusal_file = Path(refusal_path)
    default_gen = (
        "Gemini Grounded LLM (with Offline Fallback)"
        if pipeline.gemini_configured
        else "Offline Extractive Tutor (Zero API Calls)"
    )
    default_rr = (
        "Gemini Embedding Reranker + RRF (gemini-embedding-001)"
        if pipeline.gemini_configured
        else "Lexical Cross-Signal + RRF (Offline, Fast)"
    )

    def handle_question(
        question: str | None,
        mode_label: str | None,
        book_filter: str | None,
        top_k: int | float | None,
        reranker_label: str | None,
        generator_label: str | None,
    ) -> tuple[str, str, list[list[object]], str]:
        cleaned = (question or "").strip()
        if not cleaned:
            return (
                "Please enter a clinical nursing question to search the OpenStax textbooks.",
                "_Enter a question to inspect pipeline trace, faithfulness, and citation metrics._",
                [],
                "_No chunks retrieved yet._",
            )

        try:
            k = int(top_k) if top_k is not None else pipeline.settings.top_k
            if k <= 0:
                msg = f"Top-K must be at least 1, got {k}"
                raise ValueError(msg)

            mode = _MODE_LABELS.get(mode_label or "", "tutor")
            reranker = _RERANKER_LABELS.get(reranker_label or "", "lexical_rrf")
            gen_mode = _GENERATOR_LABELS.get(generator_label or "", "extractive")

            response = pipeline.query(
                cleaned,
                top_k=k,
                book_filter=book_filter,
                mode=mode,
                reranker=reranker,
                generator_mode=gen_mode,
            )
            metrics = evaluate_live_response(response)
        except (TypeError, ValueError) as exc:
            return (
                f"**Input error:** {exc}",
                "_Fix input parameters and try again._",
                [],
                "_No chunks retrieved._",
            )

        citations_rows: list[list[object]] = []
        chunk_texts: list[str] = []
        for idx, item in enumerate(response.sources, start=1):
            meta = item.chunk.metadata
            citations_rows.append(
                [
                    f"[{idx}]",
                    meta.get("book", item.chunk.source),
                    meta.get("chapter", "General"),
                    meta.get("page", "?"),
                    item.initial_rank if item.initial_rank is not None else idx,
                    round(item.score, 4),
                    round(item.rerank_score, 4) if item.rerank_score is not None else "-",
                ]
            )
            chunk_texts.append(item.chunk.content)

        trace = response.trace
        trace_info = (
            f"**Pipeline Trace:** Retriever=`{trace.retriever}` · "
            f"Shortlist=`{trace.shortlist_size}` -> Reranker=`{trace.reranker}` -> "
            f"Top-K=`{trace.returned_chunks}` (~`{trace.context_tokens_est}` tokens) · "
            f"Model=`{trace.model_used}` · Latency=`{trace.latency_ms:.1f} ms`"
            if trace
            else ""
        )
        live_metrics_md = (
            f"{trace_info}\n\n"
            "| Faithfulness | Citation Validity | Answer Relevance | Top-1 Cosine | "
            "Mean Cosine |\n"
            "|---:|---:|---:|---:|---:|\n"
            f"| **{metrics.faithfulness:.3f}** | **{metrics.citation_validity:.3f}** | "
            f"**{metrics.answer_relevance:.3f}** | `{metrics.top_retrieval_score:.3f}` | "
            f"`{metrics.mean_retrieval_score:.3f}` |"
        )
        chunks_md = _format_chunks_markdown(citations_rows, chunk_texts)
        return response.answer, live_metrics_md, citations_rows, chunks_md

    def handle_benchmark(
        k: int | float | None,
        reranker_label: str | None,
    ) -> tuple[str, list[list[object]]]:
        if not eval_file.is_file():
            return f"**Error:** Evaluation dataset not found at `{eval_file}`.", []

        try:
            k_int = int(k) if k is not None else 5
            if k_int <= 0:
                msg = f"Top-K must be at least 1, got {k_int}"
                raise ValueError(msg)
            rr_mode = _RERANKER_LABELS.get(reranker_label or "", "lexical_rrf")
            if rr_mode == "none":
                rr_mode = "lexical_rrf"

            cases = load_eval_cases(eval_file)
            t0 = time.perf_counter()
            report = compare_reranker_ab(
                pipeline,
                cases,
                k=k_int,
                reranker=rr_mode,
                generator_mode="extractive",
            )
            refusal_line = ""
            if refusal_file.is_file():
                refusal_summary = evaluate_refusals(
                    pipeline,
                    load_refusal_cases(refusal_file),
                    k=k_int,
                    reranker=rr_mode,
                )
                refusal_line = (
                    f"| **Refusal Accuracy** | "
                    f"`{refusal_summary.correct_refusals}/{refusal_summary.num_cases}` | "
                    f"**{refusal_summary.refusal_accuracy:.3f}** | `fixed refusal` |\n"
                )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
        except (json.JSONDecodeError, OSError, TypeError, ValidationError, ValueError) as exc:
            return f"**Benchmark error:** Failed to run evaluation (`{exc}`).", []

        base = report.baseline
        rr = report.reranked

        def _delta(after: float, before: float) -> str:
            diff = after - before
            sign = "+" if diff >= 0 else ""
            return f"{sign}{diff:.3f}"

        p_delta = _delta(rr.mean_precision_at_k, base.mean_precision_at_k)
        r_delta = _delta(rr.mean_recall_at_k, base.mean_recall_at_k)
        f_delta = _delta(rr.mean_faithfulness, base.mean_faithfulness)
        m_delta = _delta(rr.mean_mrr_at_k, base.mean_mrr_at_k)
        n_delta = _delta(rr.mean_ndcg_at_k, base.mean_ndcg_at_k)

        summary_md = (
            f"### Baseline vs Reranked A/B Evaluation "
            f"(`{rr.num_cases}` Clinical Nursing Questions @ `k={rr.k}`)\n\n"
            f"| Metric | Baseline (`none`) | Reranked (`{rr.reranker}`) | Delta |\n"
            f"|---|---:|---:|---:|\n"
            f"| **Precision@{rr.k}** | `{base.mean_precision_at_k:.3f}` | "
            f"**{rr.mean_precision_at_k:.3f}** | `{p_delta}` |\n"
            f"| **Recall@{rr.k}** | `{base.mean_recall_at_k:.3f}` | "
            f"**{rr.mean_recall_at_k:.3f}** | `{r_delta}` |\n"
            f"| **Faithfulness** | `{base.mean_faithfulness:.3f}` | "
            f"**{rr.mean_faithfulness:.3f}** | `{f_delta}` |\n"
            f"| **MRR@{rr.k}** | `{base.mean_mrr_at_k:.3f}` | "
            f"**{rr.mean_mrr_at_k:.3f}** | `{m_delta}` |\n"
            f"| **NDCG@{rr.k}** | `{base.mean_ndcg_at_k:.3f}` | "
            f"**{rr.mean_ndcg_at_k:.3f}** | `{n_delta}` |\n"
            f"{refusal_line}\n"
            f"*Evaluated across `{pipeline.chunk_count:,}` chunks in `{elapsed_ms:.1f} ms`.*"
        )

        rows: list[list[object]] = [
            [
                r.case_id,
                r.question,
                r.expected_book,
                round(r.precision_at_k, 3),
                round(r.recall_at_k, 3),
                round(r.faithfulness, 3),
                round(r.mrr_at_k, 3),
                round(r.ndcg_at_k, 3),
                r.top_sources[0] if r.top_sources else "None",
            ]
            for r in rr.results
        ]
        return summary_md, rows

    api_badge = (
        f"Gemini API: **Enabled** (`{pipeline.settings.llm_model}` / "
        f"`{pipeline.settings.embedding_model}`)"
        if pipeline.gemini_configured
        else "Gemini API: **Offline Mode** (set `GEMINI_API_KEY` in `.env` to enable)"
    )

    with gr.Blocks(title="naive-AGI — OpenStax Clinical Nursing Tutor RAG") as demo:
        gr.Markdown(
            "# naive-AGI — Clinical Nursing Tutor & Exam Prep RAG\n"
            f"Two-stage Retrieve -> Rerank (RRF / Gemini) -> Token-Budgeted Prompt -> "
            f"Grounded Generation over **`{pipeline.chunk_count:,}`** chunks from "
            f"**{' & '.join(pipeline.books)}**.\n\n{api_badge}"
        )

        with gr.Tabs():
            with gr.Tab("Clinical Nursing Q&A"):
                with gr.Row():
                    question_input = gr.Textbox(
                        label="Ask a Clinical Nursing or NCLEX Study Question",
                        placeholder=(
                            "e.g., What are the manifestations and nursing care for "
                            "diabetic ketoacidosis?"
                        ),
                        lines=2,
                        scale=4,
                    )
                    ask_button = gr.Button("Ask Tutor", variant="primary", scale=1)

                with gr.Row():
                    mode_radio = gr.Radio(
                        choices=list(_MODE_LABELS.keys()),
                        value="Clinical Tutor (Q&A)",
                        label="Study Mode",
                    )
                    book_dropdown = gr.Dropdown(
                        choices=book_choices,
                        value="All Textbooks",
                        label="Textbook Filter",
                    )
                    top_k_slider = gr.Slider(
                        minimum=1,
                        maximum=8,
                        step=1,
                        value=4,
                        label="Top-K Chunks",
                    )

                with gr.Row():
                    reranker_dropdown = gr.Dropdown(
                        choices=list(_RERANKER_LABELS.keys()),
                        value=default_rr,
                        label="Stage-2 Reranker",
                    )
                    generator_dropdown = gr.Dropdown(
                        choices=list(_GENERATOR_LABELS.keys()),
                        value=default_gen,
                        label="Answer Generator",
                    )

                filtered_examples = [
                    [
                        ex[0],
                        ex[1],
                        ex[2] if ex[2] in book_choices else "All Textbooks",
                        ex[3],
                    ]
                    for ex in _EXAMPLE_QUESTIONS
                ]
                gr.Examples(
                    examples=filtered_examples,
                    inputs=[question_input, mode_radio, book_dropdown, top_k_slider],
                    label="Sample Clinical Nursing Questions",
                )

                answer_output = gr.Markdown(label="Grounded Response")
                live_metrics_output = gr.Markdown(
                    value=(
                        "_Ask a question to inspect pipeline trace, Faithfulness, "
                        "Citation Validity, and Answer Relevance._"
                    )
                )

                citations_output = gr.Dataframe(
                    headers=[
                        "Citation",
                        "Textbook",
                        "Chapter",
                        "Page",
                        "Initial Rank",
                        "Cosine Score",
                        "Rerank Score",
                    ],
                    datatype=["str", "str", "str", "str", "number", "number", "str"],
                    label="Citations & Rerank Shifts",
                    interactive=False,
                    wrap=True,
                )

                with gr.Accordion("Retrieved Textbook Chunks", open=True):
                    chunks_output = gr.Markdown(value="_Retrieved passages will appear here._")

                ask_inputs = [
                    question_input,
                    mode_radio,
                    book_dropdown,
                    top_k_slider,
                    reranker_dropdown,
                    generator_dropdown,
                ]
                ask_outputs = [
                    answer_output,
                    live_metrics_output,
                    citations_output,
                    chunks_output,
                ]
                ask_button.click(fn=handle_question, inputs=ask_inputs, outputs=ask_outputs)
                question_input.submit(fn=handle_question, inputs=ask_inputs, outputs=ask_outputs)

            with gr.Tab("RAG Evaluation & Reranker A/B Dashboard"):
                gr.Markdown(
                    "### Automated RAG Evaluation Suite\n"
                    "Compares **Baseline Retrieval (`none`)** against your selected **Reranker** "
                    "across 12 clinical nursing questions using **Precision@k**, **Recall@k**, "
                    "**Faithfulness**, **MRR@k**, and **NDCG@k**."
                )
                with gr.Row():
                    eval_k_slider = gr.Slider(
                        minimum=1,
                        maximum=10,
                        step=1,
                        value=5,
                        label="Evaluate at Top-K",
                    )
                    eval_reranker_dropdown = gr.Dropdown(
                        choices=[
                            "Lexical Cross-Signal + RRF (Offline, Fast)",
                            "Gemini Embedding Reranker + RRF (gemini-embedding-001)",
                            "Gemini LLM Judge Reranker (0-3 Relevance Score)",
                        ],
                        value="Lexical Cross-Signal + RRF (Offline, Fast)",
                        label="Reranker to Compare Against Baseline",
                    )
                    eval_button = gr.Button("Run A/B Benchmark Evaluation", variant="primary")

                eval_summary_output = gr.Markdown(
                    value=(
                        "_Click **Run A/B Benchmark Evaluation** to measure Precision@k, "
                        "Recall@k, Faithfulness, MRR@k, and NDCG@k._"
                    )
                )
                eval_table_output = gr.Dataframe(
                    headers=[
                        "Case ID",
                        "Question",
                        "Expected Textbook",
                        "Precision@k",
                        "Recall@k",
                        "Faithfulness",
                        "MRR@k",
                        "NDCG@k",
                        "Top Retrieved Source",
                    ],
                    datatype=[
                        "str",
                        "str",
                        "str",
                        "number",
                        "number",
                        "number",
                        "number",
                        "number",
                        "str",
                    ],
                    label="Per-Question Reranked Evaluation Breakdown",
                    interactive=False,
                    wrap=True,
                )

                eval_button.click(
                    fn=handle_benchmark,
                    inputs=[eval_k_slider, eval_reranker_dropdown],
                    outputs=[eval_summary_output, eval_table_output],
                )

        gr.Markdown(
            "---\n"
            "*Source Attribution: OpenStax **Medical-Surgical Nursing** and "
            "**Psychiatric-Mental Health Nursing** (CC BY-NC-SA 4.0). "
            "Access for free at [openstax.org](https://openstax.org).*"
        )

    return demo  # type: ignore[no-any-return]


def launch_app(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint to build/load the nursing PDF index and launch Gradio."""
    parser = argparse.ArgumentParser(
        prog="naive-agi-ui",
        description="Launch the naive-AGI Clinical Nursing Tutor Gradio UI.",
    )
    parser.add_argument(
        "--resources-dir",
        type=Path,
        default=DEFAULT_RESOURCES_DIR,
        help="Directory containing OpenStax PDF textbooks.",
    )
    parser.add_argument(
        "--index-dir",
        type=Path,
        default=DEFAULT_INDEX_DIR,
        help="Cache directory for persisted TF-IDF index.",
    )
    parser.add_argument(
        "--eval-path",
        type=Path,
        default=DEFAULT_EVAL_PATH,
        help="Benchmark JSON path.",
    )
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1).")
    parser.add_argument("--port", type=int, default=7860, help="Bind port (default: 7860).")
    parser.add_argument(
        "--rebuild-index",
        action="store_true",
        help="Force rebuilding the PDF index.",
    )
    args = parser.parse_args(argv)

    pipeline = NaiveRAGPipeline.load_or_build(
        resources_dir=args.resources_dir,
        index_dir=args.index_dir,
        force_rebuild=args.rebuild_index,
    )
    demo = build_demo(pipeline, eval_path=args.eval_path)
    demo.launch(server_name=args.host, server_port=args.port)
    return 0
