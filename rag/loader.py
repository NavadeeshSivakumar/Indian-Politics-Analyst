"""
loader.py - Load and chunk documents

CONCEPT: Chunking
-----------------
We can't feed an entire document into an LLM prompt — they have token limits.
Also, smaller, focused chunks retrieve more precisely.

We split each document into chunks of ~300 words with a ~50 word overlap.

Why overlap? Imagine a sentence that falls right at the boundary of two chunks.
Without overlap, that sentence gets split and loses context. Overlap ensures
every piece of content appears fully in at least one chunk.

Example (simplified):
  Full text: [word1 word2 ... word350]
  Chunk 1:   [word1   ... word300]
  Chunk 2:   [word251 ... word350]   <- 50 word overlap with chunk 1
"""

import os


def load_documents(documents_dir: str) -> list[dict]:
    """
    Walk through all subdirectories, read every .txt file,
    and return a list of chunks with metadata.

    Each chunk looks like:
    {
        "text": "chunk content here...",
        "source": "tamil_nadu/parties/dmk.txt",
        "chunk_index": 0
    }
    """
    chunks = []

    # os.walk goes through every folder and subfolder
    for root, dirs, files in os.walk(documents_dir):
        for filename in files:
            if filename.endswith(".txt"):
                filepath = os.path.join(root, filename)

                # Get a clean relative path for display (e.g. "tamil_nadu/parties/dmk.txt")
                relative_path = os.path.relpath(filepath, documents_dir)

                # Read the file content
                with open(filepath, "r", encoding="utf-8") as f:
                    text = f.read()

                # Split into chunks
                file_chunks = chunk_text(text, source=relative_path)
                chunks.extend(file_chunks)

    print(f"📄 Loaded {len(chunks)} chunks from {documents_dir}")
    return chunks


def chunk_text(
    text: str,
    source: str,
    chunk_size: int = 300,
    overlap: int = 50
) -> list[dict]:
    """
    Split text into overlapping chunks by word count.

    Args:
        text:       The full document text
        source:     Filename/path (for attribution)
        chunk_size: Words per chunk (default 300)
        overlap:    Words to overlap between chunks (default 50)

    Returns:
        List of chunk dicts with text, source, and chunk_index
    """
    words = text.split()  # Split text into individual words
    chunks = []
    chunk_index = 0

    # Step through the text, moving by (chunk_size - overlap) each time
    # This creates the sliding window effect
    step = chunk_size - overlap  # = 250 words per step

    i = 0
    while i < len(words):
        # Take a slice of words for this chunk
        chunk_words = words[i : i + chunk_size]
        chunk_text = " ".join(chunk_words)

        chunks.append({
            "text": chunk_text,
            "source": source,
            "chunk_index": chunk_index
        })

        chunk_index += 1
        i += step  # Move forward by 250 words (with 50 word overlap)

        # Stop if we've reached the end
        if i >= len(words):
            break

    return chunks


# ── Quick test ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys
    docs_dir = sys.argv[1] if len(sys.argv) > 1 else "documents"

    chunks = load_documents(docs_dir)

    print(f"\nFirst chunk example:")
    print(f"  Source: {chunks[0]['source']}")
    print(f"  Words:  {len(chunks[0]['text'].split())}")
    print(f"  Text:   {chunks[0]['text'][:200]}...")