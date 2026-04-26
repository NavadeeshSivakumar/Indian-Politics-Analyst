"""
embedder.py - Convert text to embedding vectors

CONCEPT: Embeddings
-------------------
An embedding is a list of numbers (a vector) that represents the *meaning*
of a piece of text. The key insight is:

  Similar meaning → similar vectors (close together in space)
  Different meaning → different vectors (far apart in space)

Example:
  "DMK opposes NEET"         → [0.23, -0.45, 0.87, ...]
  "DMK is against NEET exam" → [0.25, -0.43, 0.85, ...]  ← very close!
  "Cauvery river dispute"    → [-0.12, 0.67, -0.34, ...]  ← very different

We use the 'all-MiniLM-L6-v2' model from sentence-transformers:
  - Free and runs 100% locally (no API key needed)
  - Fast: ~14,000 sentences/second on CPU
  - Produces 384-dimensional vectors
  - Good quality for semantic search tasks

Install: pip install sentence-transformers
"""

from sentence_transformers import SentenceTransformer
import numpy as np


# Load the model once when the module is imported
# This takes a few seconds on first run (downloads ~90MB model)
# On subsequent runs it loads from cache instantly
print("🔄 Loading embedding model (all-MiniLM-L6-v2)...")
_model = SentenceTransformer("all-MiniLM-L6-v2")
print("✅ Embedding model loaded")


def embed_text(text: str) -> np.ndarray:
    """
    Convert a single string into an embedding vector.

    Args:
        text: Any string of text

    Returns:
        numpy array of 384 floats
    """
    vector = _model.encode(text, convert_to_numpy=True)
    return vector


def embed_batch(texts: list[str]) -> list[np.ndarray]:
    """
    Convert a list of strings into embedding vectors.
    Batching is much faster than calling embed_text() in a loop.

    Args:
        texts: List of strings

    Returns:
        List of numpy arrays (one per text)
    """
    vectors = _model.encode(texts, convert_to_numpy=True, show_progress_bar=True)
    return list(vectors)


# ── Quick test ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    sample_texts = [
        "DMK opposes NEET examination",
        "DMK is against the national medical entrance test",
        "Cauvery river water dispute between Tamil Nadu and Karnataka",
    ]

    print("\nEmbedding 3 sample texts...")
    vectors = embed_batch(sample_texts)

    print(f"\nVector shape: {vectors[0].shape}")  # Should be (384,)
    print(f"First 5 values of text 1: {vectors[0][:5].round(4)}")

    # Show that similar sentences have similar vectors
    from numpy.linalg import norm
    v1, v2, v3 = vectors

    def cosine_sim(a, b):
        return np.dot(a, b) / (norm(a) * norm(b))

    print(f"\nSimilarity between text 1 and text 2 (same topic): {cosine_sim(v1, v2):.4f}")
    print(f"Similarity between text 1 and text 3 (diff topic): {cosine_sim(v1, v3):.4f}")
    # text 1 vs text 2 should be much higher than text 1 vs text 3