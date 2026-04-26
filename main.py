import os
from dotenv import load_dotenv
from rag.loader import load_documents
from rag.vector_store import VectorStore
from rag.retriever import Retriever
from analyst import ask_analyst

load_dotenv()

DOCUMENTS_DIR = "documents"
BANNER = """
╔═══════════════════════════════════════════════════════════╗
║                  Indian Politics Analyst                  ║
║                  Powered by RAG + Claude                  ║
║                                                           ║
╚═══════════════════════════════════════════════════════════╝

Type your question and press Enter.
Type 'exit' to quit.
"""

SAMPLE_QUESTIONS = [
    "What is the Dravidian ideology?",
    "How did Jayalalithaa rise to power?",
    "What is DMK's stance on NEET?",
    "How did BJP perform in Tamil Nadu in 2024?",
    "What was Article 370 and why was it abrogated?",
    "Who is MK Stalin and what has he achieved as CM?",
    "What is the history of anti-Hindi agitations in Tamil Nadu?",
]


# def print_sources(vector_store: VectorStore, documents_dir: str):
#     """Print all unique source documents loaded into the store."""
#     sources = set()
#     for item in vector_store._store:
#         sources.add(item["source"])

#     print(f"\n📚 Loaded {len(sources)} documents:\n")
#     for source in sorted(sources):
#         print(f"  • {source}")
#     print()


def main():
    # ── Check API key ──────────────────────────────────────────────────────
    if not os.getenv("GROQ_API_KEY"):
        print("❌ Error: API_KEY not found.")
        print("   Create a .env file with: API_KEY=your_key_here")
        return

    # ── Indexing Phase ─────────────────────────────────────────────────────
    print("\n🚀 Starting Indian Politics Analyst...")
    print("📂 Loading documents...")

    chunks = load_documents(DOCUMENTS_DIR)

    print("🔢 Building vector index...")
    vector_store = VectorStore()
    vector_store.add_chunks(chunks)

    retriever = Retriever(vector_store, k=3)

    # ── Console Loop ───────────────────────────────────────────────────────
    print(BANNER)

    print("💡 Sample questions you can ask:")
    for q in SAMPLE_QUESTIONS:
        print(f"   → {q}")
    print()

    while True:
        try:
            user_input = input("❓ Your question: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n\n👋 Goodbye!")
            break

        if not user_input:
            continue

        if user_input.lower() == "exit":
            print("👋 Goodbye!")
            break

        # if user_input.lower() == "sources":
        #     print_sources(vector_store, DOCUMENTS_DIR)
        #     continue

        # ── RAG Pipeline ──────────────────────────────────────────────────
        print("\n🔍 Searching knowledge base...")

        try:
            response = ask_analyst(user_input, retriever)
        except Exception as e:
            print(f"❌ Error: {e}")
            continue

        # ── Display Results ───────────────────────────────────────────────
        # print(f"\n📄 Sources used:")
        # for source in response["sources"]:
        #     # Find its relevance score
        #     score = next(r["score"] for r in response["results"] if r["source"] == source)
        #     print(f"   • {source}  (relevance: {score:.2f})")

        print(f"\n🤖 Analyst:\n")
        print(response["answer"])
        print("\n" + "─" * 60 + "\n")


if __name__ == "__main__":
    main()