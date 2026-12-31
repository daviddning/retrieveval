"""Eyeball CLI for the retrieval systems (bm25 and dense).

python -m retrieveval.retrieval bm25 "which flag makes kubectl apply do a dry run" -k 5
python -m retrieveval.retrieval dense "which flag makes kubectl apply do a dry run" -k 5
python -m retrieveval.retrieval dense --build
python -m retrieveval.retrieval dense --corpus issues --build
"""

from __future__ import annotations

import argparse

from ..corpus import corpus_paths, load_chunks
from ..systems import build_retriever


def _print_hits(system: str, query: str, hits, by_id: dict, k: int) -> None:
    print(f"\n=== {system} | {query!r} | top {k}")
    for rank, hit in enumerate(hits, 1):
        c = by_id.get(hit.chunk_id, {})
        head = c.get("heading", "") or ""
        title = c.get("title", "")
        print(f"{rank:>2}. {hit.score:7.3f}  {hit.chunk_id}   [{title}] {head}")
        snippet = " ".join(c.get("text", "").split())[:220]
        print(f"        {snippet}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m retrieveval.retrieval")
    sub = parser.add_subparsers(dest="system", required=True)

    p = sub.add_parser("bm25", help="keyword baseline")
    p.add_argument("query")
    p.add_argument("-k", type=int, default=5)
    p.add_argument("--corpus", default="docs", choices=["docs", "issues"])

    p = sub.add_parser("dense", help="embedding baseline")
    p.add_argument("query", nargs="?")
    p.add_argument("-k", type=int, default=5)
    p.add_argument("--build", action="store_true", help="build/refresh the dense index")
    p.add_argument("--corpus", default="docs", choices=["docs", "issues"])

    args = parser.parse_args(argv)
    paths = corpus_paths(args.corpus)
    chunks = load_chunks(paths["chunks"])
    by_id = {c["id"]: c for c in chunks}

    if args.system == "dense" and args.build:
        from .dense import build_dense_index

        path = build_dense_index(chunks, index_path=paths["dense_index"])
        print(f"wrote {path}")
        if not args.query:
            return 0

    hits = build_retriever(args.system, chunks, dense_index=paths["dense_index"]).search(
        args.query, args.k
    )
    _print_hits(args.system, args.query, hits, by_id, args.k)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
