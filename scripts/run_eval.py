"""Run Baseline vs Reranked RAG benchmark (Precision@k, Recall@k, Faithfulness, MRR, NDCG)."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import cast

from naive_agi.evaluation import (
    compare_reranker_ab,
    evaluate_refusals,
    load_eval_cases,
    load_refusal_cases,
)
from naive_agi.pipeline import NaiveRAGPipeline
from naive_agi.reranker import RerankerMode


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="naive-agi-eval",
        description=(
            "Run RAG benchmark (Baseline vs Reranked + Refusal) over OpenStax Nursing PDFs."
        ),
    )
    parser.add_argument("--resources-dir", type=Path, default=Path("resources/openstax"))
    parser.add_argument("--index-dir", type=Path, default=Path("data/processed/nursing_index"))
    parser.add_argument("--eval-path", type=Path, default=Path("data/eval/nursing_eval_set.json"))
    parser.add_argument(
        "--refusal-path",
        type=Path,
        default=Path("data/eval/refusal_eval_set.json"),
    )
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument(
        "--reranker",
        choices=["lexical_rrf", "gemini_embed_rrf", "gemini_judge"],
        default="lexical_rrf",
    )
    args = parser.parse_args(argv)

    pipeline = NaiveRAGPipeline.load_or_build(
        resources_dir=args.resources_dir,
        index_dir=args.index_dir,
    )
    cases = load_eval_cases(args.eval_path)
    reranker_mode = cast(RerankerMode, args.reranker)
    report = compare_reranker_ab(pipeline, cases, k=args.k, reranker=reranker_mode)

    b = report.baseline
    r = report.reranked
    print(f"naive-AGI Benchmark ({r.num_cases} cases @ k={r.k}, {pipeline.chunk_count:,} chunks)")
    print(f"{'Metric':18s} | {'Baseline':>8s} | {reranker_mode:>16s} | {'Delta':>7s}")
    print("-" * 60)
    for name, bv, rv in [
        (f"Precision@{r.k}", b.mean_precision_at_k, r.mean_precision_at_k),
        (f"Recall@{r.k}", b.mean_recall_at_k, r.mean_recall_at_k),
        ("Faithfulness", b.mean_faithfulness, r.mean_faithfulness),
        (f"MRR@{r.k}", b.mean_mrr_at_k, r.mean_mrr_at_k),
        (f"NDCG@{r.k}", b.mean_ndcg_at_k, r.mean_ndcg_at_k),
    ]:
        print(f"{name:18s} | {bv:8.3f} | {rv:16.3f} | {rv - bv:+7.3f}")

    if args.refusal_path.is_file():
        refusal_cases = load_refusal_cases(args.refusal_path)
        refusal_summary = evaluate_refusals(
            pipeline,
            refusal_cases,
            k=args.k,
            reranker=reranker_mode,
        )
        print(
            f"\nRefusal Accuracy:   {refusal_summary.correct_refusals}/{refusal_summary.num_cases} "
            f"({refusal_summary.refusal_accuracy:.3f}) on uncovered/out-of-scope queries"
        )
        for rc in refusal_summary.results:
            status = "PASS (refused)" if rc.refused_correctly else "FAIL (answered)"
            print(f"- {rc.case_id:22s} | {status}")

    print("\nPer-question (Reranked):")
    for item in r.results:
        top = item.top_sources[0] if item.top_sources else "None"
        print(
            f"- {item.case_id:22s} | P@{r.k}={item.precision_at_k:.2f} "
            f"R@{r.k}={item.recall_at_k:.2f} Faith={item.faithfulness:.2f} "
            f"MRR={item.mrr_at_k:.2f} NDCG={item.ndcg_at_k:.2f} | {top}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
