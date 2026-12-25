# Financial RAG Pipeline

RAG over SEC 10-Ks (Apple, Allstate, Progressive): Pinecone + BM25 hybrid (RRF),
cross-encoder reranker, LangGraph agent, GPT-4o-mini.

## Working style
Owner is a data scientist (7 yrs) pivoting to RAG/ML engineering. While experiences, take things at a managable pace. Prioritize learning the roadmap
pieces over maximizing eval score. Don't tune retrieval or reranking until the
system is fully built out.

## Key files
- src/agents/graph.py: active LangGraph pipeline
- src/retrieval/rag.py: hybrid_retrieve, rerank_chunks, build_prompt
- src/retrieval/hybrid_search.py: BM25 + RRF (k=60)
- src/ingestion/ingest.py, src/embeddings/embed.py
- eval/evaluate.py (imports ask() from graph.py), eval/ground_truth.json (13 Qs)

## Current graph
extract_query (tool calling + Pydantic, retry loop) -> clarify | detect_ambiguity
-> rewrite -> retrieve -> guardrail -> aggregator -> route -> generate_{table,prose,mixed}
- company resolves to a name, "multiple" (unfiltered), or "unspecified" (clarify)
- missing year defaults to MOST_RECENT_FILING_YEAR; ask(query, company=None) override optional
- retrieval pool widens (30/20) when question is flagged ambiguous

## Eval: 11-12/13 (varies by run)
Was reported as 10/13 before the Dec 2026 fixes: Q9 answer key corrected to 87.4 (87.1 is
the statutory ratio), and the scorer now accepts correctly rounded billions (Q7).
- Q12 open, real miss: answers 63.5 (p44 table), expected consolidated 63.8 (p40)
- Q4 flaky: same chunks, but sometimes answers Products margin (36.8) instead of total (46.9)
- Q10 is a weak test: passes if the answer mentions "Progressive" at all
- Q6 root cause was reranker under-scoring, not RRF

## Roadmap
1. Multi-turn conversation state (MessagesState): clarify_node currently loses the original question
2. Auto-Merging Retriever (LlamaIndex)
3. Observability (LangSmith)
4. Later: query decomposition/fan-out for multi-company comparisons, MCP, UI, ChromaDB