"""Retriever factory: system name -> retriever object (shared by eval + generation)."""

from __future__ import annotations

SYSTEM_NAMES = ("bm25", "dense", "hybrid", "rerank")


def build_retriever(name: str, chunks: list[dict], *, dense_index=None, rerank_model=None):
    if name == "bm25":
        from .retrieval.bm25 import BM25Index

        return BM25Index(chunks)
    if name == "dense":
        from .retrieval.dense import DenseIndex

        return DenseIndex(chunks, index_path=dense_index)
    if name == "hybrid":
        from .retrieval.hybrid import HybridIndex

        return HybridIndex(chunks, dense_index=dense_index)
    if name == "rerank":
        from .retrieval.rerank import MODEL_NAME, RerankedHybrid

        return RerankedHybrid(
            chunks, model_name=rerank_model or MODEL_NAME, dense_index=dense_index
        )
    raise ValueError(f"unknown system: {name}")
