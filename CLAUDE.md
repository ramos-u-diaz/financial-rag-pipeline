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
- src/ingestion/label_tables.py: adds an AI-written "context" note to table chunks (~$0.20 for all; re-run after
  ingest.py). Shown to the answering model only, not embedded or searched
- src/ingestion/ingest.py, src/embeddings/embed.py (embed.py wipes and reloads the whole Pinecone index).
  Chunk IDs are positions in all_10K_chunks.json, so the file and Pinecone must be updated together
- eval/evaluate.py (imports ask() from graph.py), eval/ground_truth.json (55 Qs)
- eval/evaluate_conversations.py + conversations.json: multi-turn tests (optional arg = repeats)
- chat.py: terminal chat for trying the agent by hand
- src/api/main.py: FastAPI (POST /query with optional company, thread_id); streamlit_app.py: chat page
- docker-compose.yml: api (Dockerfile) + ui (Dockerfile.ui); run with `docker compose up --build`
- requirements-api.txt / requirements-ui.txt are pinned for the containers; requirements.txt adds dev tools.
  A new runtime import in src/ must be added to requirements-api.txt

## Current graph
contextualize (history -> standalone question) -> extract_query (tool calling + Pydantic, retry loop) -> clarify | detect_ambiguity
-> rewrite (uses the search_query written by extract_query) -> retrieve -> guardrail -> aggregator -> route -> generate_{table,prose,mixed}
comparisons: extract_query -> research_company (one parallel Send per company) -> compare
-> record_turn (saves the answer to messages)
- ask(..., thread_id=X) shares history via an in-memory checkpointer; no thread_id = standalone
- only `messages` persists between turns; new per-question state fields must be reset in _new_turn()
- company resolves to a name, "multiple" (needs sub_questions, one per company), or "unspecified" (clarify)
- missing year defaults to MOST_RECENT_FILING_YEAR; ask(query, company=None) override optional
- retrieval pool widens (30/20) when question is flagged ambiguous

## Eval: 55 questions (13 original, 21 tune, 21 holdout)
Baseline 2026-12-25, 3 runs each: 79% correct (original 92%, tune 73%, holdout 76%); right page retrieved 81%.
After LLM query rewriting 2026-12-26: 90% (original 92%, tune 94%, holdout 86%); right page 95%.
After table labels + "which figure to prefer" rule 2026-12-26: 93% (original 100%, tune 97%, holdout 86%, no change).
- Weakest category is comparisons (58%); add new comparison questions to "tune" rather than reading holdout misses
- For test runs set LANGSMITH_TRACING=false so evals do not use up the trace quota
- Tried and rejected: dropping the year from search_query; reranking with the user's original question;
  asking for abbreviations in search_query ("... (R&D)")
- Search is not the bottleneck: for all 29 single-figure original/tune questions, a chunk with the answer reaches the
  model. Vector search alone ranks some long tables low (total assets 36th), but BM25 and reranking recover them
Run `python eval/evaluate.py --repeats 3`. Improve using "tune" misses only; check "holdout" at the end.
Answers were verified against the PDFs with PyMuPDF, not against our own chunks.
- Allstate combined ratio still flips between 84.9 (Allstate Protection) and 85.2 (all Property-Liability)
- state["year"] is extracted but never used in retrieval or prompts, so questions without a year can
  get an older year's figure
- Q6 root cause was reranker under-scoring, not RRF

## Roadmap
1. Done: eval cleanup, LangSmith tracing, multi-turn conversation,
   multi-company comparisons (fan-out), API + chat page + Docker running locally
2. AWS deployment predates the agent (current status not checked). Before redeploying: API needs ~750 MB RAM, and chat history is
   in memory (lost on restart, not shared between copies), so it needs a database checkpointer
3. Next: retrieval tuning (query rewriting, HTML cleanup, table labels done): comparisons,
   embedding model, Auto-Merging Retriever (LlamaIndex)
4. README and resume polish
Optional: MCP, ChromaDB
