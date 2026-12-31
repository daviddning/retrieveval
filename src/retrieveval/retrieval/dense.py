"""Dense (embedding) retrieval baseline: sentence-transformers + FAISS.

The index is built once and cached under indexes/ (gitignored); the chunk order
of data/processed/chunks.jsonl is the index id order, so both must be rebuilt
together if the chunker changes.
"""

from __future__ import annotations

from pathlib import Path

from ..paths import INDEX_DIR
from . import Hit

MODEL_NAME = "BAAI/bge-small-en-v1.5"
INDEX_PATH = INDEX_DIR / "dense-bge-small-en-v1.5.faiss"


def _model():
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(MODEL_NAME, device="cpu")


def build_dense_index(chunks: list[dict], index_path: Path | None = None, batch_size: int = 32):
    import faiss

    path = index_path or INDEX_PATH
    model = _model()
    emb = model.encode(
        [c["text"] for c in chunks],
        batch_size=batch_size,
        normalize_embeddings=True,
        show_progress_bar=True,
        convert_to_numpy=True,
    ).astype("float32")
    index = faiss.IndexFlatIP(emb.shape[1])
    index.add(emb)
    path.parent.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(path))
    return path


class DenseIndex:
    def __init__(self, chunks: list[dict], index_path: Path | None = None):
        import faiss

        path = index_path or INDEX_PATH
        if not path.exists():
            build_dense_index(chunks, path)
        self.model = _model()
        self.index = faiss.read_index(str(path))
        self.chunk_ids = [c["id"] for c in chunks]
        if self.index.ntotal != len(self.chunk_ids):
            raise ValueError(
                f"dense index has {self.index.ntotal} vectors but corpus has {len(self.chunk_ids)} chunks "
                "— rebuild the index (dense --build) after a re-chunk"
            )

    def search(self, query: str, k: int = 5) -> list[Hit]:
        q = self.model.encode([query], normalize_embeddings=True, convert_to_numpy=True).astype(
            "float32"
        )
        scores, ids = self.index.search(q, k)
        return [Hit(self.chunk_ids[int(i)], float(s)) for s, i in zip(scores[0], ids[0]) if i >= 0]
