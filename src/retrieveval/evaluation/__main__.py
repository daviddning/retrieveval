"""Benchmark CLI: score one retrieval system on the eval set.

python -m retrieveval.evaluation bm25
python -m retrieveval.evaluation dense
python -m retrieveval.evaluation hybrid
python -m retrieveval.evaluation rerank
"""

from __future__ import annotations

import argparse

from ..corpus import corpus_paths, load_chunks
from ..systems import build_retriever
from .runner import format_summary, load_questions, score, summarize


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m retrieveval.evaluation")
    parser.add_argument("system", choices=["bm25", "dense", "hybrid", "rerank"])
    parser.add_argument("--corpus", default="docs", choices=["docs", "issues"])
    parser.add_argument(
        "--questions", default=None, help="path to questions jsonl (default: the corpus questions)"
    )
    args = parser.parse_args(argv)

    paths = corpus_paths(args.corpus)
    chunks = load_chunks(paths["chunks"])
    questions = (
        load_questions(args.questions) if args.questions else load_questions(paths["questions"])
    )
    retriever = build_retriever(args.system, chunks, dense_index=paths["dense_index"])

    rows = score(retriever, questions)
    summary = summarize(rows)
    print(f"system: {args.system}   scored questions: {len(rows)}")
    print(format_summary(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
