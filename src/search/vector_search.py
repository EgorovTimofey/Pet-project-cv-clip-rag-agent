"""
Numpy-based cosine similarity search over CLIP embeddings.

Standing in for pgvector's ivfflat index in this MVP. For a dataset this
size (tens of thousands of 512-dim vectors), a plain in-memory matrix
multiply is fast enough (milliseconds) that an approximate index isn't
needed — pgvector would only start earning its keep at a much larger
scale. Loaded once at process start, reused for every query.
"""

from functools import lru_cache

import numpy as np
import pandas as pd

from src.config import EMBEDDINGS_PATH, EMBEDDING_IDS_PATH


class VectorStore:
    def __init__(self, embeddings: np.ndarray, ids: list[int]):
        # embeddings are expected to already be L2-normalized (that's what
        # src/models/embedder.py produces), so dot product == cosine similarity
        self.embeddings = embeddings
        self.ids = ids

    @classmethod
    def load(cls) -> "VectorStore":
        embeddings = np.load(EMBEDDINGS_PATH)
        ids = pd.read_csv(EMBEDDING_IDS_PATH)["id"].tolist()
        return cls(embeddings, ids)

    def search(self, query_embedding: np.ndarray, top_k: int = 5) -> list[dict]:
        similarities = self.embeddings @ query_embedding
        top_indices = np.argsort(similarities)[::-1][:top_k]
        return [
            {"id": int(self.ids[i]), "similarity": float(similarities[i])}
            for i in top_indices
        ]


@lru_cache(maxsize=1)
def get_vector_store() -> VectorStore:
    """Loaded once per process, cached — embeddings stay in memory for reuse."""
    return VectorStore.load()
