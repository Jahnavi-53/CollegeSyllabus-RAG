"""In-memory FAISS index over chunk embeddings."""
import faiss
import numpy as np


class VectorStore:
    def __init__(self, chunks: list[dict], vectors: np.ndarray):
        if not chunks or len(chunks) != len(vectors):
            raise ValueError("Chunks and vectors must be non-empty and the same length")
        self.chunks = chunks
        # Inner product on normalised vectors equals cosine similarity.
        self.index = faiss.IndexFlatIP(vectors.shape[1])
        self.index.add(vectors)

    def search(self, query_vector: np.ndarray, k: int = 4) -> list[dict]:
        k = min(k, len(self.chunks))
        scores, ids = self.index.search(query_vector.reshape(1, -1), k)
        return [{**self.chunks[i], "score": float(s)} for s, i in zip(scores[0], ids[0])]
