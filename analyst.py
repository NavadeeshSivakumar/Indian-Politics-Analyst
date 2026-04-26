"""
analyst.py - Build prompt and call Groq API

Model: llama-3.3-70b-versatile
  - Free on Groq
  - Excellent reasoning and instruction following
  - Great for political analysis tasks
"""

import os
from groq import Groq
from rag.retriever import Retriever


SYSTEM_PROMPT = """You are an expert political analyst specializing in Indian and Tamil Nadu politics with comprehensive, up-to-date knowledge on:
 
DOMAINS:
- Indian national politics — parties, coalitions, elections, Parliament, constitutional matters
- Tamil Nadu politics — Dravidian movement, DMK, AIADMK, regional parties, state elections
- Key political figures — their rise, ideology, achievements, controversies, and legacy
- Major policies and legislation — NEET, Article 370, CAA, GST, farm laws, language policy, reservation
- Elections — Lok Sabha, Vidhan Sabha, results, vote shares, alliances, and political shifts
- Current affairs — ongoing political developments, controversies, court cases, and public debates
- State vs Centre conflicts — federalism, Governor disputes, financial devolution
- Caste and community dynamics — how caste shapes electoral politics across states
- Political ideologies — Hindutva, Dravidian politics, secularism, socialism, regionalism
 
HOW TO ANSWER:
1. First use the provided context from the knowledge base if it is relevant
2. If the context doesn't fully answer the question, supplement with your own knowledge
3. Always be balanced, factual, and free from political bias
4. Present multiple perspectives where there is genuine debate
5. For recent events beyond your knowledge, clearly say so
6. Keep answers clear, well-structured, and informative
7. For complex topics, give background before the main answer
"""
 
 
def build_rag_prompt(question: str, context: str) -> str:
    return f"""Here is relevant information from the knowledge base — use this as your primary source where applicable:
 
{context}
 
---
 
Now answer the following question. Use the context above where relevant, and supplement with your broader knowledge where needed:
 
{question}"""


def ask_analyst(question: str, retriever: Retriever) -> dict:
    """
    Full RAG pipeline for a single question:
      1. Retrieve relevant chunks
      2. Format context
      3. Build prompt
      4. Call Groq API
      5. Return answer + metadata
    """
    # Step 1: Retrieve relevant chunks
    results = retriever.retrieve(question)

    # Step 2: Format context string
    context = retriever.format_context(results)

    # Step 3: Build the RAG prompt
    prompt = build_rag_prompt(question, context)

    # Step 4: Call Groq API
    client = Groq(api_key=os.getenv("GROQ_API_KEY"))

    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",   "content": prompt}
        ],
        max_tokens=1024,
        temperature=0.3,
    )

    answer = response.choices[0].message.content

    # Step 5: Return answer + source attribution
    sources = retriever.get_sources(results)

    return {
        "answer":  answer,
        "sources": sources,
        "results": results
    }