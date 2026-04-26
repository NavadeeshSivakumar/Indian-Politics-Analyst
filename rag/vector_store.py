"""
vector_store.py - In-memory vector store with cosine similarity search

CONCEPT: Vector Store & Cosine Similarity
------------------------------------------
A vector store is just a place to keep your chunks and their vectors,
with the ability to search them efficiently.

Our in-memory store is literally just a Python list:
  [
    { "text": "...", "vector": [...384 numbers...], "source": "dmk.txt" },
    { "text": "...", "vector": [...384 numbers...], "source": "neet.txt" },
    ...
  ]

COSINE SIMILARITY explained:
  Imagine two arrows (vectors) pointing from the origin in 384-dimensional space.
  Cosine similarity measures the *angle* between them.

  - Angle = 0°  → similarity = 1.0  (identical meaning)
  - Angle = 90° → similarity = 0.0  (unrelated)
  - Angle = 180°→ similarity = -1.0 (opposite meaning)

  Formula: cosine_similarity(A, B) = (A · B) / (|A| × |B|)
  Where · is dot product and |x| is magnitude (length) of vector

  Why cosine and not Euclidean distance?
  Because cosine ignores the length of vectors and only cares about direction.
  Direction = meaning. Two texts can have very different lengths but the same
  meaning, and cosine similarity handles this correctly.
"""

import numpy as np
from numpy.linalg import norm
from rag.embedder import embed_batch, embed_text


class VectorStore:
    """
    A simple in-memory vector store.

    Usage:
        store = VectorStore()
        store.add_chunks(chunks)              # add during indexing
        results = store.search("my query", k=3)  # search at query time
    """

    def __init__(self):
        self._store = []  # List of dicts: {text, vector, source, chunk_index}

    def add_chunks(self, chunks: list[dict]) -> None:
        """
        Embed all chunks and store them with their vectors.

        Args:
            chunks: List of {text, source, chunk_index} dicts from loader
        """
        print(f"🔢 Embedding {len(chunks)} chunks...")

        # Extract just the text for batch embedding (much faster than one by one)
        texts = [chunk["text"] for chunk in chunks]
        vectors = embed_batch(texts)

        # Store each chunk alongside its vector
        for chunk, vector in zip(chunks, vectors):
            self._store.append({
                "text":        chunk["text"],
                "source":      chunk["source"],
                "chunk_index": chunk["chunk_index"],
                "vector":      vector
            })

        print(f"✅ Vector store ready with {len(self._store)} entries")

    def search(self, query: str, k: int = 3) -> list[dict]:
        """
        Find the top-k most relevant chunks for a query.

        Steps:
          1. Embed the query into a vector
          2. Compute cosine similarity between query vector and every stored vector
          3. Sort by similarity score, return top k

        Args:
            query: The user's question as a string
            k:     Number of top results to return (default 3)

        Returns:
            List of top-k chunks sorted by relevance, each with a 'score' field added
        """
        if not self._store:
            raise ValueError("Vector store is empty. Call add_chunks() first.")

        # Step 1: Embed the query
        query_vector = embed_text(query)

        # Step 2: Score every chunk
        scored = []
        for item in self._store:
            score = self._cosine_similarity(query_vector, item["vector"])
            scored.append({
                "text":        item["text"],
                "source":      item["source"],
                "chunk_index": item["chunk_index"],
                "score":       float(score)
            })

        # Step 3: Sort by score descending and return top k
        scored.sort(key=lambda x: x["score"], reverse=True)
        return scored[:k]

    def _cosine_similarity(self, vec_a: np.ndarray, vec_b: np.ndarray) -> float:
        """
        Compute cosine similarity between two vectors.

        Formula: (A · B) / (|A| * |B|)
        """
        dot_product = np.dot(vec_a, vec_b)
        magnitude_a = norm(vec_a)
        magnitude_b = norm(vec_b)

        # Avoid division by zero
        if magnitude_a == 0 or magnitude_b == 0:
            return 0.0

        return dot_product / (magnitude_a * magnitude_b)

    def __len__(self):
        return len(self._store)