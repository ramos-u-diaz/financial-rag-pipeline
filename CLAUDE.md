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
- eval/evaluate_conversations.py + conversations.json: multi-turn tests (optional arg = repeats)
- chat.py: terminal chat for trying the agent by hand
- src/api/main.py: FastAPI (POST /query with optional company, thread_id); streamlit_app.py: chat page
- docker-compose.yml: api (Dockerfile) + ui (Dockerfile.ui); run with `docker compose up --build`
- requirements-api.txt / requirements-ui.txt are pinned for the containers; requirements.txt adds dev tools.
  A new runtime import in src/ must be added to requirements-api.txt

## Current graph
contextualize (history -> standalone question) -> extract_query (tool calling + Pydantic, retry loop) -> clarify | detect_ambiguity
-> rewrite -> retrieve -> guardrail -> aggregator -> route -> generate_{table,prose,mixed}
comparisons: extract_query -> research_company (one parallel Send per company) -> compare
-> record_turn (saves the answer to messages)
- ask(..., thread_id=X) shares history via an in-memory checkpointer; no thread_id = standalone
- only `messages` persists between turns; new per-question state fields must be reset in _new_turn()
- company resolves to a name, "multiple" (needs sub_questions, one per company), or "unspecified" (clarify)
- missing year defaults to MOST_RECENT_FILING_YEAR; ask(query, company=None) override optional
- retrieval pool widens (30/20) when question is flagged ambiguous

## Eval: 11-12/13 (varies by run)
Was reported as 10/13 before the Dec 2026 fixes: Q9 answer key corrected to 87.4 (87.1 is
the statutory ratio), and the scorer now accepts correctly rounded billions (Q7).
- Q12 open, real miss: answers 63.5 (p44 table), expected consolidated 63.8 (p40)
- Q4 flaky: same chunks, but sometimes answers Products margin (36.8) instead of total (46.9)
- Q10 is a weak test: passes if the answer mentions "Progressive" at all
- "R&D" fails (not in the 13): extraction returns metric_as_written "R&D spend", which is not in
  the question, so the regex rewrite never swaps in the filing term. Fix with an LLM-written search query
- state["year"] is extracted but never used in retrieval or prompts, so questions without a year can
  get an older year's figure
- Q6 root cause was reranker under-scoring, not RRF

## Roadmap
1. Done: eval cleanup, LangSmith tracing, multi-turn conversation,
   multi-company comparisons (fan-out), API + chat page + Docker running locally
2. AWS deployment predates the agent (current status not checked). Before redeploying: API needs ~750 MB RAM, and chat history is
   in memory (lost on restart, not shared between copies), so it needs a database checkpointer
3. Next: retrieval tuning: more eval questions first, then LLM query rewrite, table chunk context,
   embedding model, Auto-Merging Retriever (LlamaIndex)
4. README and resume polish
Optional: MCP, ChromaDB
