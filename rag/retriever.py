"""
retriever.py - Retrieve relevant chunks for a query

This is a thin wrapper that ties together the vector store search
and formats the results cleanly for the analyst to use.

CONCEPT: Top-K Retrieval
-------------------------
We don't give Claude *all* our documents — just the most relevant chunks.
This is important because:
  1. LLMs have context window limits
  2. Irrelevant context can confuse the model
  3. Focused context → better, more grounded answers

Typically k=3 to k=5 works well. More chunks = more context but
also more noise and higher cost.
"""

from rag.vector_store import VectorStore


class Retriever:
    """
    Retrieves the most relevant document chunks for a given query.
    """

    def __init__(self, vector_store: VectorStore, k: int = 3):
        """
        Args:
            vector_store: A populated VectorStore instance
            k:            Number of chunks to retrieve per query
        """
        self.vector_store = vector_store
        self.k = k

    def retrieve(self, query: str) -> list[dict]:
        """
        Find the top-k most relevant chunks for the query.

        Args:
            query: The user's question

        Returns:
            List of top-k chunk dicts with text, source, and score
        """
        results = self.vector_store.search(query, k=self.k)
        return results

    def format_context(self, results: list[dict]) -> str:
        """
        Format retrieved chunks into a clean context string
        ready to be injected into a prompt.

        Example output:
            --- Source: tamil_nadu/parties/dmk.txt ---
            DMK was founded in 1949 by C.N. Annadurai...

            --- Source: tamil_nadu/issues/neet_controversy.txt ---
            Tamil Nadu has strongly opposed NEET...
        """
        context_parts = []
        for result in results:
            context_parts.append(
                f"--- Source: {result['source']} (relevance: {result['score']:.2f}) ---\n"
                f"{result['text']}"
            )
        return "\n\n".join(context_parts)

    def get_sources(self, results: list[dict]) -> list[str]:
        """
        Extract unique source filenames from results.
        Used for displaying which documents were used.
        """
        seen = set()
        sources = []
        for r in results:
            if r["source"] not in seen:
                seen.add(r["source"])
                sources.append(r["source"])
        return sources