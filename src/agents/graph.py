import json
import re
from typing import TypedDict, Optional
from langgraph.graph import StateGraph, END

from src.retrieval.rag import (
    hybrid_retrieve,
    rerank_chunks,
    build_prompt,
    openai_client,
)


class RAGState(TypedDict):
    query: str
    original_query: str
    company: Optional[str]
    is_ambiguous: bool
    ambiguity_note: Optional[str]
    ambiguous_term: Optional[str]
    chunks: list
    route: Optional[str]        # "table" | "prose" | "mixed"
    answer: Optional[str]
    sources: list


KNOWN_COMPANIES = ["Apple", "Allstate", "Progressive"]

ANALYZER_SYSTEM_PROMPT = """You are a financial terminology classifier for a 10-K question-answering system.

Given a user's question, determine if it asks about a financial metric that commonly has MULTIPLE distinct, legitimately-reported figures in SEC 10-K filings.

Respond ONLY with JSON, no other text, in this exact format:
{"is_ambiguous": true or false, "ambiguous_term": "the core metric term, e.g. 'net income', or null", "ambiguity_note": "short note on what to disambiguate, or null"}

If the question is NOT about this kind of naturally-ambiguous financial term, return is_ambiguous: false.
"""


# ---- Node 1: Analyzer ----

def analyzer_node(state: RAGState) -> RAGState:
    """
    Classifies whether the query's key term is one that commonly has multiple
    distinct, legitimately-reported figures in 10-K filings. Uses a cheap LLM
    call so it generalizes beyond cases we've manually diagnosed.
    """
    response = openai_client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": ANALYZER_SYSTEM_PROMPT},
            {"role": "user", "content": state["query"]},
        ],
        temperature=0,
        response_format={"type": "json_object"},
    )

    try:
        result = json.loads(response.choices[0].message.content)
        state["is_ambiguous"] = bool(result.get("is_ambiguous", False))
        state["ambiguity_note"] = result.get("ambiguity_note")
        state["ambiguous_term"] = result.get("ambiguous_term")
    except (json.JSONDecodeError, AttributeError):
        state["is_ambiguous"] = False
        state["ambiguity_note"] = None
        state["ambiguous_term"] = None

    return state


# ---- Node 2: Query rewrite ----

def query_rewrite_node(state: RAGState) -> RAGState:
    """
    Strips the company name from the query text used for retrieval, when a
    company filter is already active — the filter already scopes retrieval,
    so repeating the name in free text only dilutes the embedding vector.
    state["original_query"] preserves natural phrasing for the LLM prompt.
    """
    state["original_query"] = state["query"]
    query = state["query"]

    if state["company"]:
        for name in KNOWN_COMPANIES:
            query = re.sub(rf"\b{name}'?s?\b", "", query, flags=re.IGNORECASE)
        query = re.sub(r"\s+", " ", query).strip()
        query = re.sub(r"^\s*'s\b", "", query).strip()

    state["query"] = query
    return state


# ---- Node 3: Retrieve ----

def retrieve_node(state: RAGState) -> RAGState:
    """
    Wraps existing hybrid_retrieve() + rerank_chunks() from rag.py.
    """
    chunks = hybrid_retrieve(state["query"], top_k=15, company=state["company"])
    chunks = rerank_chunks(state["query"], chunks, top_n=10, diversify=True)
    state["chunks"] = chunks
    return state


# ---- Node 4: Guardrail ----

def guardrail_node(state: RAGState) -> RAGState:
    """
    When analyzer flagged ambiguity, checks whether the retrieved chunks
    actually contain evidence of more than one distinct figure NEAR the
    specific ambiguous term the analyzer identified (e.g. "net income"),
    not just any dollar-shaped number in the chunk set. If so, strengthens
    ambiguity_note into an explicit instruction. If the ambiguity isn't
    actually visible in what was retrieved, softens back to a plain answer.
    """
    if not state["is_ambiguous"] or not state.get("ambiguous_term"):
        state["is_ambiguous"] = False
        state["ambiguity_note"] = None
        return state

    term = state["ambiguous_term"].lower()
    numbers_seen = set()

    for chunk in state["chunks"]:
        heading = (chunk.get("heading") or "").lower()
        text_lower = chunk["text"].lower()
        if term not in heading and term not in text_lower:
            continue
        found = re.findall(r'\$?\d{1,3}(?:,\d{3})+(?:\.\d+)?', chunk["text"])
        numbers_seen.update(found)

    if len(numbers_seen) <= 1:
        state["is_ambiguous"] = False
        state["ambiguity_note"] = None
        return state

    state["ambiguity_note"] = (
        f"{state['ambiguity_note']} The retrieved context may contain more than one "
        f"distinct reported figure for this metric. You MUST identify and report "
        f"EVERY distinct figure you find, explicitly labeled with what each one "
        f"represents, rather than choosing only one."
    )
    return state

# ---- Node 4.1: Guardrail ----

def aggregator_node(state: RAGState) -> RAGState:
    """
    When guardrail confirmed real ambiguity, extracts each distinct figure
    found near the analyzer-identified ambiguous_term, with surrounding
    context, into an explicit Evidence Summary block. Also instructs the
    LLM to surface its own uncertainty rather than answering confidently
    and burying the ambiguity.
    """
    if not state["is_ambiguous"] or not state.get("ambiguous_term"):
        return state

    term = state["ambiguous_term"].lower()
    evidence_lines = []
    seen_numbers = set()

    for chunk in state["chunks"]:
        heading = (chunk.get("heading") or "").lower()
        text_lower = chunk["text"].lower()
        if term not in heading and term not in text_lower:
            continue

        for match in re.finditer(r'\$?\d{1,3}(?:,\d{3})+(?:\.\d+)?', chunk["text"]):
            number = match.group()
            if number in seen_numbers:
                continue
            seen_numbers.add(number)
            start = max(0, match.start() - 80)
            end = min(len(chunk["text"]), match.end() + 20)
            window = chunk["text"][start:end].replace("\n", " ").strip()
            evidence_lines.append(
                f"- {number} (source: {chunk['source']} p{chunk['page_number']}): ...{window}..."
            )

    if evidence_lines:
        state["ambiguity_note"] = (
            f"{state['ambiguity_note']}\n\n"
            f"Evidence Summary (distinct figures found near '{state['ambiguous_term']}'):\n"
            + "\n".join(evidence_lines)
            + "\n\nWhen you answer, lead with the most likely figure, but explicitly "
              "note that this question has more than one valid interpretation, name "
              "the other figure(s) found, and suggest the user clarify which one they need."
        )

    return state


# ---- Node 5: Router ----

def route_node(state: RAGState) -> RAGState:
    """
    Routes based on which chunk_type holds the top-ranked chunk, not raw
    counts -- counts are unreliable here because rerank_chunks() already
    deliberately balances table/prose representation via diversification,
    so a count-based split rarely clears any meaningful threshold.
    """
    chunks = state["chunks"]
    if not chunks:
        state["route"] = "prose"
        return state

    top_chunk = max(chunks, key=lambda c: c.get("rerank_score", float("-inf")))
    top_type = top_chunk.get("chunk_type", "prose")

    # Check if there's a close second-place chunk of the OTHER type --
    # if the top table and top prose scores are close, treat as genuinely
    # mixed rather than forcing a specialist that might not fit.
    other_type = "prose" if top_type == "table" else "table"
    other_top = max(
        (c for c in chunks if c.get("chunk_type") == other_type),
        key=lambda c: c.get("rerank_score", float("-inf")),
        default=None,
    )

    if other_top and abs(top_chunk["rerank_score"] - other_top["rerank_score"]) < 1.0:
        state["route"] = "mixed"
    else:
        state["route"] = top_type

    return state


def _route_decision(state: RAGState) -> str:
    """Conditional edge function -- returns the route as the next node name."""
    return state["route"]


# ---- Node 6a: Table specialist ----

TABLE_SPECIALIST_INSTRUCTIONS = """You are reading structured financial tables from SEC 10-K filings.
Tables may have multi-year columns (e.g. 2025, 2024, 2023) — be precise about
which year's column you are reading from. Row labels and column headers
determine what a number means; do not infer values that aren't explicitly
present in a row/column intersection. Quote the exact figure as it appears,
including its unit (millions, billions, percentage)."""


def generate_table_node(state: RAGState) -> RAGState:
    """
    Generation path tuned for table-dominated evidence: instructs the model
    to read row/column structure carefully and avoid inferring values.
    """
    prompt = build_prompt(state["original_query"], state["chunks"])
    prompt = f"{TABLE_SPECIALIST_INSTRUCTIONS}\n\n{prompt}"

    if state["is_ambiguous"] and state["ambiguity_note"]:
        prompt += f"\n\nNote: {state['ambiguity_note']}"

    response = openai_client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
    )
    state["answer"] = response.choices[0].message.content
    state["sources"] = _build_sources(state["chunks"])
    return state


# ---- Node 6b: Prose specialist ----

PROSE_SPECIALIST_INSTRUCTIONS = """You are reading narrative financial disclosures from SEC 10-K filings.
Prose sections often explain context, trends, or drivers behind a number rather
than stating the number itself. If the exact figure requested isn't explicitly
stated in the prose provided, say so rather than estimating from surrounding
context."""


def generate_prose_node(state: RAGState) -> RAGState:
    """
    Generation path tuned for prose-dominated evidence: instructs the model
    to distinguish between narrative context and actual stated figures.
    """
    prompt = build_prompt(state["original_query"], state["chunks"])
    prompt = f"{PROSE_SPECIALIST_INSTRUCTIONS}\n\n{prompt}"

    if state["is_ambiguous"] and state["ambiguity_note"]:
        prompt += f"\n\nNote: {state['ambiguity_note']}"

    response = openai_client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
    )
    state["answer"] = response.choices[0].message.content
    state["sources"] = _build_sources(state["chunks"])
    return state


# ---- Node 6c: Mixed ----

def generate_mixed_node(state: RAGState) -> RAGState:
    """
    Generation path for evidence sets with no clear table/prose majority:
    uses the original generic prompt, unmodified -- this is the same
    behavior as before the specialist split.
    """
    prompt = build_prompt(state["original_query"], state["chunks"])

    if state["is_ambiguous"] and state["ambiguity_note"]:
        prompt += f"\n\nNote: {state['ambiguity_note']}"

    response = openai_client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
    )
    state["answer"] = response.choices[0].message.content
    state["sources"] = _build_sources(state["chunks"])
    return state


def _build_sources(chunks):
    return [
        {
            "source": c["source"],
            "company": c["company"],
            "page_number": c["page_number"],
            "chunk_type": c.get("chunk_type"),
            "rerank_score": c.get("rerank_score"),
        }
        for c in chunks
    ]


# ---- Graph assembly ----

def build_graph():
    graph = StateGraph(RAGState)

    graph.add_node("analyzer", analyzer_node)
    graph.add_node("rewrite", query_rewrite_node)
    graph.add_node("retrieve", retrieve_node)
    graph.add_node("guardrail", guardrail_node)
    graph.add_node("aggregator", aggregator_node)
    graph.add_node("route", route_node)
    graph.add_node("generate_table", generate_table_node)
    graph.add_node("generate_prose", generate_prose_node)
    graph.add_node("generate_mixed", generate_mixed_node)

    graph.set_entry_point("analyzer")
    graph.add_edge("analyzer", "rewrite")
    graph.add_edge("rewrite", "retrieve")
    graph.add_edge("retrieve", "guardrail")
    graph.add_edge("guardrail", "aggregator")
    graph.add_edge("aggregator", "route")

    graph.add_conditional_edges(
        "route",
        _route_decision,
        {
            "table": "generate_table",
            "prose": "generate_prose",
            "mixed": "generate_mixed",
        },
    )

    graph.add_edge("generate_table", END)
    graph.add_edge("generate_prose", END)
    graph.add_edge("generate_mixed", END)

    return graph.compile()


def ask(query, company=None):
    """
    Drop-in equivalent to rag.py's ask(), for eval/comparison.
    """
    app = build_graph()
    result = app.invoke({
        "query": query,
        "original_query": query,
        "company": company,
        "is_ambiguous": False,
        "ambiguity_note": None,
        "chunks": [],
        "route": None,
        "answer": None,
        "sources": [],
    })
    return {
        "question": query,
        "answer": result["answer"],
        "company_filter": company,
        "route": result["route"],
        "sources": result["sources"],
    }


if __name__ == "__main__":
    result = ask("How much did Apple spend on research and development in 2025?", company="Apple")
    print(f"\nROUTE: {result['route']}")
    print(f"\nANSWER:\n{result['answer']}")
    print(f"\nSOURCES:")
    for s in result["sources"]:
        print(f"  - {s['company']} | {s['source']}, page {s['page_number']} ({s['chunk_type']}, rerank: {s['rerank_score']})")