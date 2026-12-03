"""Build (or rebuild) the local OpenStax Nursing TF-IDF index cleanly from PDFs."""

from __future__ import annotations

import argparse
import sys
import time
from collections.abc import Sequence
from pathlib import Path

from naive_agi.pipeline import NaiveRAGPipeline


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="naive-agi-build-index",
        description="Parse OpenStax Nursing PDFs and persist the atomic JSON+NPZ retrieval index.",
    )
    parser.add_argument("--resources-dir", type=Path, default=Path("resources/openstax"))
    parser.add_argument("--index-dir", type=Path, default=Path("data/processed/nursing_index"))
    parser.add_argument("--force", action="store_true", help="Force full rebuild from PDFs.")
    args = parser.parse_args(argv)

    t0 = time.perf_counter()
    pipeline = NaiveRAGPipeline.load_or_build(
        resources_dir=args.resources_dir,
        index_dir=args.index_dir,
        force_rebuild=args.force,
    )
    elapsed = time.perf_counter() - t0
    print(
        f"Index ready: {pipeline.chunk_count:,} chunks across {', '.join(pipeline.books)} "
        f"({elapsed:.2f}s) -> {args.index_dir}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
