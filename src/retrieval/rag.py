import os
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer, CrossEncoder
from pinecone import Pinecone
from openai import OpenAI
from langsmith.wrappers import wrap_openai
from src.retrieval.hybrid_search import add_table_context, bm25_search, reciprocal_rank_fusion

load_dotenv()

embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
reranker = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')    # ← new
openai_client = wrap_openai(OpenAI())    # logs prompts + token usage to LangSmith when LANGSMITH_TRACING=true
pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))
index = pc.Index(os.getenv("PINECONE_INDEX_NAME"))


def retrieve_relevant_chunks(query, top_k=15, company=None):
    """
    Retrieves top_k candidates from Pinecone.
    We now retrieve 10 instead of 5 — the reranker will cut it down to 5.
    More candidates gives the reranker more to work with.
    """
    query_vector = embedding_model.encode(query).tolist()

    pinecone_filter = {"company": {"$eq": company}} if company else None

    results = index.query(
        vector=query_vector,
        top_k=top_k,
        include_metadata=True,
        filter=pinecone_filter
    )

    chunks = []
    for match in results.matches:
        chunks.append({
            "id": match.id,
            "text": match.metadata["text"],
            "source": match.metadata["source"],
            "page_number": match.metadata["page_number"],
            "company": match.metadata["company"],
            "chunk_type": match.metadata.get("chunk_type", "prose"), 
            "similarity_score": round(match.score, 3)
        })

    return chunks

def hybrid_retrieve(query, top_k=30, company=None):
    """
    Runs vector search and BM25 in parallel, fuses with RRF.
    Replaces the old single-source retrieve_relevant_chunks() call in ask().
    """
    vector_chunks = retrieve_relevant_chunks(query, top_k=top_k, company=company)
    bm25_chunks = bm25_search(query, top_k=top_k, company=company)
    return add_table_context(reciprocal_rank_fusion(vector_chunks, bm25_chunks, k=60, top_k=top_k))


def rerank_chunks(query, chunks, top_n=10, diversify=True, table_slots=5, prose_slots=5):
    """
    Reranks all candidates with the cross-encoder, then optionally diversifies
    the final selection so tables aren't starved out purely by rerank score.

    diversify=True: take the top `table_slots` table chunks and top `prose_slots`
    prose chunks independently (each sorted by rerank score), then merge and
    re-sort the combined set. This guarantees table representation even when
    the cross-encoder's score gap between tables and prose is large — a flat
    score bonus can't reliably overcome an 8+ point gap, but a guaranteed slot
    count can.

    diversify=False: falls back to plain top_n by rerank score (old behavior),
    useful for A/B comparison.
    """
    pairs = [[query, chunk["text"]] for chunk in chunks]
    scores = reranker.predict(pairs)

    for i, chunk in enumerate(chunks):
        chunk["rerank_score"] = round(float(scores[i]), 4)

    all_ranked = sorted(chunks, key=lambda x: x["rerank_score"], reverse=True)

    if not diversify:
        return all_ranked[:top_n]

    tables = [c for c in all_ranked if c.get("chunk_type") == "table"][:table_slots]
    prose = [c for c in all_ranked if c.get("chunk_type") != "table"][:prose_slots]

    selected = tables + prose
    selected_ids = {c["id"] for c in selected}

    # Backfill: if one bucket came up short (e.g. no tables retrieved at all),
    # use the freed slots for the next-highest-ranked remaining chunks,
    # regardless of type, instead of returning fewer than top_n.
    if len(selected) < top_n:
        remaining = [c for c in all_ranked if c["id"] not in selected_ids]
        selected += remaining[: top_n - len(selected)]

    selected.sort(key=lambda x: x["rerank_score"], reverse=True)
    return selected[:top_n]


def build_prompt(query, chunks):
    """
    Builds the prompt we send to GPT.
    """
    context_pieces = []
    for i, chunk in enumerate(chunks):
        about = f"[About this table: {chunk['context']}]\n" if chunk.get("context") else ""
        context_pieces.append(
            f"[Source {i+1}: {chunk['source']}, Page {chunk['page_number']}]\n{about}{chunk['text']}"
        )
    context = "\n\n".join(context_pieces)

    prompt = f"""You are a financial analyst assistant helping users understand SEC 10-K annual filings.

The documents in this system are 10-K filings from:
- Apple (technology company) — reports "net sales" split into Products and Services segments
- Allstate (insurance company) — uses insurance terminology like "combined ratio", "net premiums written", "loss ratio", and "underwriting income"
- Progressive (insurance company) — also an insurer, uses similar terminology to Allstate

Important: Insurance companies measure profitability differently than technology companies.
A "combined ratio" below 100% means the insurer is profitable on underwriting.
"Net premiums written" is the insurance equivalent of revenue.

Answer the question based ONLY on the context provided below.
If the answer is not in the context, say "I don't have enough information in the provided documents to answer that."
Always cite which document and page number your answer comes from.
Choosing between similar figures: a filing often reports the same metric at several levels (whole company, a group of segments, one segment, one product line).
- If the question names only the company, answer with the figure that covers the most of the company, and say what it covers.
- If the question names a segment or product, use the figure for exactly that.
- A "Total" row only totals its own table. Check the table's heading and description to see what it covers.
Be concise and precise — this is a financial analysis tool, not a conversation.

Context:
{context}

Question: {query}

Answer:"""

    return prompt


def ask(query, company=None):
    """
    Main function — retrieve, rerank, generate.
    """
    print(f"\nQuestion: {query}")
    if company:
        print(f"Filtering to: {company}")

    # Step 1 — retrieve 30 candidates from Pinecone
    print("Retrieving candidates from Pinecone...")
    chunks = hybrid_retrieve(query, top_k=30, company=company)
    print(f"Retrieved {len(chunks)} candidates")

    # Step 2 — rerank down to 10
    print("Reranking...")
    chunks = rerank_chunks(query, chunks, top_n=10)
    print(f"Top 10 after reranking:")
    for chunk in chunks:
        print(f"  - {chunk['company']} | {chunk['source']} page {chunk['page_number']} (rerank: {chunk['rerank_score']})")

    # Step 3 — build prompt
    prompt = build_prompt(query, chunks)

    # Step 4 — generate answer
    print("Generating answer...")
    response = openai_client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "user", "content": prompt}
        ],
        temperature=0
    )

    answer = response.choices[0].message.content

    return {
        "question": query,
        "answer": answer,
        "company_filter": company,
        "sources": [
            {
                "source": chunk["source"],
                "company": chunk["company"],
                "page_number": chunk["page_number"],
                "similarity_score": chunk.get("similarity_score", None),  # Safe fallback
                "rrf_score": chunk.get("rrf_score", None),
                "rerank_score": chunk["rerank_score"]
            }
            for chunk in chunks
        ]
    }


if __name__ == "__main__":
    # Test 1 — Apple R&D spend (table_extraction, previously failing — no answer at all)
    print("\n" + "="*60)
    print("TEST 1: Apple R&D spend (previously failing — table_extraction)")
    result = ask("How much did Apple spend on research and development in 2025?", company="Apple")
    print(f"\nANSWER:\n{result['answer']}")
    print(f"\nSOURCES:")
    for source in result['sources']:
        print(f"  - {source['company']} | {source['source']}, page {source['page_number']} (rerank: {source['rerank_score']})")

    # Test 2 — Allstate net income (previously failing — likely ambiguity, not retrieval)
    print("\n" + "="*60)
    print("TEST 2: Allstate net income (previously failing — ambiguity control)")
    result = ask("What was Allstate's net income in 2025?", company="Allstate")
    print(f"\nANSWER:\n{result['answer']}")
    print(f"\nSOURCES:")
    for source in result['sources']:
        print(f"  - {source['company']} | {source['source']}, page {source['page_number']} (rerank: {source['rerank_score']})")

    # Test 3 — Allstate vs Progressive net income (previously PASSING — regression check)
    print("\n" + "="*60)
    print("TEST 3: Allstate vs Progressive net income (previously passing — regression check)")
    result = ask("Which company had higher net income in 2025, Allstate or Progressive?")
    print(f"\nANSWER:\n{result['answer']}")
    print(f"\nSOURCES:")
    for source in result['sources']:
        print(f"  - {source['company']} | {source['source']}, page {source['page_number']} (rerank: {source['rerank_score']})")