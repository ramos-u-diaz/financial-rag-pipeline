import json
import re
from typing import Annotated, TypedDict, Optional, Literal
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from langgraph.types import Send
from pydantic import BaseModel, ValidationError, model_validator



from src.retrieval.rag import (
    hybrid_retrieve,
    rerank_chunks,
    build_prompt,
    openai_client,
)


def collect_results(existing, new):
    """
    Reducer for company_results. The company branches run in parallel, so
    their results are added together instead of overwriting each other.
    None clears the list, which _new_turn() uses to start each question fresh.
    """
    if new is None:
        return []
    return (existing or []) + new


class RAGState(TypedDict):
    # Carries over between turns. add_messages appends instead of overwriting.
    messages: Annotated[list[AnyMessage], add_messages]

    # Everything below belongs to ONE question and is reset by _new_turn().
    query: str
    original_query: str
    company_override: Optional[str]  # set by the caller (e.g. a UI dropdown)
    company: Optional[str]           # worked out from the question
    year: Optional[int]              # NEW
    search_query: Optional[str]      # what we search for, in 10-K wording
    metric: Optional[str]            # NEW
    validation_error: Optional[str]  # NEW
    retry_count: int                 # NEW
    is_ambiguous: bool
    ambiguity_note: Optional[str]
    ambiguous_term: Optional[str]
    chunks: list
    route: Optional[str]
    answer: Optional[str]
    sources: list
    sub_questions: list              # one per company, comparisons only
    company_results: Annotated[list, collect_results]


class CompanyQuestion(BaseModel):
    company: Literal["Apple", "Allstate", "Progressive"]
    question: str


class FinancialQuerySchema(BaseModel):
    company: Literal["Apple", "Allstate", "Progressive", "multiple", "unspecified"]
    year: int
    metric: str
    search_query: str
    sub_questions: list[CompanyQuestion] = []

    @model_validator(mode="after")
    def check_sub_questions(self):
        """A comparison needs one sub-question per company. Failing here triggers the retry loop."""
        if self.company == "multiple":
            companies = {q.company for q in self.sub_questions}
            if not companies:
                raise ValueError("company is 'multiple' but sub_questions is empty; write one per company")
            if len(companies) == 1:  # e.g. comparing two metrics of the same company
                self.company = companies.pop()
        return self


KNOWN_COMPANIES = ["Apple", "Allstate", "Progressive"]
MOST_RECENT_FILING_YEAR = 2025 

AMBIGUITY_SYSTEM_PROMPT = """You are a financial terminology classifier for a 10-K question-answering system.

Given a user's question, determine if it asks about a financial metric that commonly has MULTIPLE distinct, legitimately-reported figures in SEC 10-K filings.

This is about the METRIC ITSELF being inherently ambiguous in financial filings — not about which company or year is meant, that's already resolved.

Examples of naturally-ambiguous terms in 10-Ks:
- "net income" (vs "net income applicable to common shareholders", "net income attributable to [company]")
- "combined ratio" (vs "statutory combined ratio" -- insurers often report both, and they differ)
- "underwriting income/profit" (may be reported per-segment vs companywide total)

Respond ONLY with JSON, no other text, in this exact format:
{"is_ambiguous": true or false, "ambiguous_term": "the core metric term, e.g. 'net income', or null", "ambiguity_note": "short note on what to disambiguate, or null"}

If the question is NOT about this kind of naturally-ambiguous financial term, return is_ambiguous: false.
"""

EXTRACT_QUERY_SYSTEM_PROMPT = f"""You extract structured info from questions about 10-K filings.

Available companies: Apple, Allstate, Progressive. No others exist.

For the "company" field:
- If exactly ONE of the three companies is named anywhere in the question, return that company, whatever the question is about.
- A company's own products and brands count as naming it (e.g. iPad, App Store, or AirPods means Apple; National General means Allstate; Snapshot means Progressive).
- If the question names or implies TWO OR MORE of the three companies (e.g. comparisons, "between X and Y"), return "multiple".
- If the question compares or ranks companies without naming them (e.g. "which company had the highest..."), return "multiple" and cover all three.
- Comparing two metrics or years of the SAME company is NOT "multiple"; return that company.
- If NO company is named or implied at all, return "unspecified". Do NOT guess a company just because one seems likely — only use a real company name if the question actually references it.

For "year": if no year is given, use your best inference from context, or 0 if truly unknown.
For "sub_questions": only when company is "multiple". Write one complete, standalone question per company that asks for that company's side of the comparison, keeping the same metric and year. If the user gave no year, write {MOST_RECENT_FILING_YEAR}. Otherwise return an empty list.
Example: "Who had higher net income in 2025, Allstate or Progressive?" -> "What was Allstate's net income in 2025?" and "What was Progressive's net income in 2025?"
For "metric": extract what is being asked about (e.g. "net income", "combined ratio", "number of employees").
For "search_query": write a short search phrase (not a question) to find the answer in the filing.
- Use the wording a 10-K would use, and spell out abbreviations.
- Keep every detail that narrows the answer, such as segment, product, region, or type of figure.
- Include the year if the user gave one. Leave out company names, because the search is already limited to that company's filing.
Examples:
- "How much does Allstate owe its lenders?" -> "total debt outstanding"
- "What did Apple pay out to shareholders in dividends in 2025?" -> "dividends and dividend equivalents declared 2025"
- "What could hurt Progressive's business?" -> "risk factors that could adversely affect our business"
"""


CONTEXTUALIZE_SYSTEM_PROMPT = """You rewrite the user's latest message in a conversation about SEC 10-K filings into ONE standalone question.

Rules:
- Fill in only what is missing (company, metric, year), using the most recent relevant messages.
- If the assistant just asked for clarification, combine the user's reply with their earlier question.
- If the latest message is already a complete question, return it unchanged.
- Take the company, metric, and year only from what the USER wrote, never from figures or dates in the assistant's answers. If the user gave no year, do not add one.
- If something is missing and the conversation does not provide it, leave it out. Never guess a company.
- Do NOT answer the question. Return only the rewritten question.

Examples:
- User asked "What was the net income?", assistant asked which company, user says "Apple" -> What was Apple's net income?
- User asked "What was Apple's net income in 2025?", then says "What about Progressive?" -> What was Progressive's net income in 2025?
"""

MAX_HISTORY_MESSAGES = 6  # last 3 question/answer pairs


# ---- Node 0: Turn a follow-up into a standalone question ----

def contextualize_node(state: RAGState) -> dict:
    """
    Uses the chat history to fill in what a follow-up leaves out, so every
    later node can treat it like a normal single question. The first message
    of a conversation has no history, so it skips the LLM call.
    """
    history = state["messages"][-(MAX_HISTORY_MESSAGES + 1):]
    if len(history) <= 1:
        return {}

    response = openai_client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": CONTEXTUALIZE_SYSTEM_PROMPT},
            {"role": "user", "content": (
                "Conversation:\n"
                + "\n".join(f"{m.type}: {m.content}" for m in history[:-1])
                + f"\n\nLatest message: {history[-1].content}"
            )},
        ],
        temperature=0,
    )
    standalone = (response.choices[0].message.content or "").strip()
    if not standalone:
        return {}
    return {"query": standalone, "original_query": standalone}


# ---- Node 1: Analyzer tool ----

EXTRACT_QUERY_TOOL = {
    "type": "function",
    "function": {
        "name": "extract_financial_query",
        "description": "Extract the company, fiscal year, and financial metric being asked about.",
        "parameters": {
            "type": "object",
            "properties": {
                "company": {
                    "type": "string",
                    "enum": ["Apple", "Allstate", "Progressive", "multiple", "unspecified"],
                    "description": "The company name if exactly one is referenced; 'multiple' if two+ are referenced (e.g. comparisons); 'unspecified' if none is named."
                    },
                "year": {"type": "integer"},
                "search_query": {"type": "string", "description": "A short search phrase in 10-K wording, without company names."},
                "metric": {"type": "string", "description": "The same metric in STANDARD 10-K reporting terminology, e.g. 'research and development expenses' not 'R&D spend', 'net income' not 'profit'."},
                "sub_questions": {
                    "type": "array",
                    "description": "One standalone question per company when company is 'multiple'; otherwise empty.",
                    "items": {
                        "type": "object",
                        "properties": {
                            "company": {"type": "string", "enum": ["Apple", "Allstate", "Progressive"]},
                            "question": {"type": "string"},
                        },
                        "required": ["company", "question"],
                    },
                },
            },
            "required": ["company", "year", "metric", "search_query", "sub_questions"],
        },
    },
}


def extract_query_node(state: RAGState) -> RAGState:
    """
    Replaces the old free-text JSON analyzer. Asks the LLM to call a tool
    with structured args instead of writing JSON into a system prompt.
    On retry (validation_error set), includes the error so the model can
    self-correct instead of repeating the same mistake.
    """
    messages = [
        {"role": "system", "content": EXTRACT_QUERY_SYSTEM_PROMPT},
        {"role": "user", "content": state["original_query"] or state["query"]},
    ]

    if state.get("validation_error"):
        messages.append({
            "role": "user",
            "content": f"Your last attempt was invalid: {state['validation_error']}. Please correct it."
        })

    response = openai_client.chat.completions.create(
        model="gpt-4o-mini",
        messages=messages,
        tools=[EXTRACT_QUERY_TOOL],
        tool_choice={"type": "function", "function": {"name": "extract_financial_query"}},
        temperature=0,
    )

    tool_call = response.choices[0].message.tool_calls[0]
    args = json.loads(tool_call.function.arguments)

    manual_company = state.get("company_override") if state.get("company_override") in KNOWN_COMPANIES else None

    try:
        validated = FinancialQuerySchema(**args)
        state["company"] = manual_company or validated.company
        state["year"] = validated.year if validated.year else MOST_RECENT_FILING_YEAR
        state["search_query"] = validated.search_query
        state["metric"] = validated.metric
        state["sub_questions"] = [q.model_dump() for q in validated.sub_questions]
        state["validation_error"] = None
    except ValidationError as e:
        state["validation_error"] = str(e)

    state["retry_count"] = state.get("retry_count", 0) + 1
    return state


MAX_RETRIES = 3

def _validation_decision(state: RAGState):
    if state["validation_error"] and state["retry_count"] < MAX_RETRIES:
        return "retry"
    if state.get("company") == "unspecified":
        return "clarify"
    if not state.get("metric"):
        return "clarify"
    if state.get("company") == "multiple":
        # Fan out: one parallel research_company run per sub-question
        return [Send("research_company", q) for q in state["sub_questions"]]
    return "proceed"


# ---- Node 1.1: clarify node ----

def clarify_node(state: RAGState) -> RAGState:
    missing = []
    if state.get("company") == "unspecified":
        missing.append("which company (Apple, Allstate, or Progressive)")
    if not state.get("metric"):
        missing.append("what financial metric")

    state["answer"] = "Could you clarify " + " and ".join(missing) + " you're asking about?"
    state["route"] = "clarify"
    state["sources"] = []
    return state

# ---- Node 1.2: Ambiguity detection ----

def detect_ambiguity_node(state: RAGState) -> RAGState:
    """
    Checks whether the resolved metric term (already known to apply to a
    specific company/year via extract_query_node) is itself the kind of
    term that commonly has multiple distinct, legitimately-reported figures
    in 10-K filings. Separate from company/year/metric resolution -- this
    fires even when the target is fully unambiguous.
    """
    response = openai_client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": AMBIGUITY_SYSTEM_PROMPT},
            {"role": "user", "content": state["original_query"] or state["query"]},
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

def query_rewrite_node(state: RAGState) -> dict:
    """
    Searches with the phrase the LLM wrote in extract_query_node, which uses
    the filing's wording and leaves out the company (the filter covers that).
    state["original_query"] keeps the user's own question for the answer step.
    """
    return {"query": (state.get("search_query") or "").strip() or state["original_query"]}


# ---- Node 3: Retrieve ----

def retrieve_node(state: RAGState) -> RAGState:
    """
    Wraps existing hybrid_retrieve() + rerank_chunks() from rag.py.
    """
    company_filter = state["company"] if state["company"] in KNOWN_COMPANIES else None

    # Ambiguous terms (e.g. "net income") can have the correct figure buried
    # below top-10 after reranking, since the term appears near many numbers
    # in a filing. Widen the candidate pool so the guardrail/aggregator have
    # more evidence to actually catch the ambiguity, instead of only seeing
    # whatever narrowly survived a normal-width rerank.

    if state.get("is_ambiguous"):
        top_k, top_n = 30, 20
    else:
        top_k, top_n = 15, 10

    chunks = hybrid_retrieve(state["query"], top_k=top_k, company=company_filter)
    chunks = rerank_chunks(state["query"], chunks, top_n=top_n, diversify=True)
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


# ---- Comparison path: research each company, then combine ----

def research_company_node(sub_question: dict) -> dict:
    """
    Runs the normal single-company pipeline for one company. Each company
    gets its own search, so none can crowd the others out of the results.
    Receives only the sub-question from Send, not the full state.
    """
    company, question = sub_question["company"], sub_question["question"]
    result = single_turn_app.invoke(_new_turn(question, company))
    return {"company_results": [{
        "company": company,
        "question": question,
        "answer": result["answer"],
        "sources": result["sources"],
    }]}


COMPARE_SYSTEM_PROMPT = """You combine research findings about several companies' 10-K filings into one comparison.

Rules:
- Answer the user's question in the first sentence, then give each company's figure.
- Copy figures exactly as the findings state them, never rounded further. If a finding gives both an exact and a rounded figure, use the exact one.
- Cite the file name and page for every figure. Never write "Source 1" or similar; the user cannot see source numbers.
- Use ONLY the findings provided. If a company's figure is missing, say so and do not rank that company.
- When a company has several versions of a figure, compare the versions with the closest matching definition and name the one you used.
- Different names for the same idea are comparable (Apple's "total net sales" is its total revenue).
- Check units before ranking: $11,308 million is $11.308 billion.
- For a combined ratio, loss ratio, or expense ratio, LOWER is better.
- Be concise."""


def compare_node(state: RAGState) -> dict:
    """Runs once, after every research_company branch has finished."""
    results = sorted(state["company_results"], key=lambda r: r["company"])
    findings = "\n\n".join(f"{r['company']} ({r['question']}):\n{r['answer']}" for r in results)

    response = openai_client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": COMPARE_SYSTEM_PROMPT},
            {"role": "user", "content": f"Question: {state['original_query']}\n\nFindings:\n{findings}"},
        ],
        temperature=0,
    )
    return {
        "answer": response.choices[0].message.content,
        "sources": [source for r in results for source in r["sources"]],
        "route": "compare",
    }


# ---- Node 7: Save the answer to the conversation ----

def record_turn_node(state: RAGState) -> dict:
    """Every path ends here, so clarifying questions are remembered too."""
    return {"messages": [AIMessage(content=state["answer"])]}


# ---- Graph assembly ----

def build_graph(checkpointer=None):
    graph = StateGraph(RAGState)

    graph.add_node("contextualize", contextualize_node)
    graph.add_node("extract_query", extract_query_node)
    graph.add_node("clarify", clarify_node)
    graph.add_node("detect_ambiguity", detect_ambiguity_node)
    graph.add_node("rewrite", query_rewrite_node)
    graph.add_node("retrieve", retrieve_node)
    graph.add_node("guardrail", guardrail_node)
    graph.add_node("aggregator", aggregator_node)
    graph.add_node("route", route_node)
    graph.add_node("generate_table", generate_table_node)
    graph.add_node("generate_prose", generate_prose_node)
    graph.add_node("generate_mixed", generate_mixed_node)
    graph.add_node("research_company", research_company_node)
    graph.add_node("compare", compare_node)
    graph.add_node("record_turn", record_turn_node)

    graph.set_entry_point("contextualize")
    graph.add_edge("contextualize", "extract_query")

    graph.add_conditional_edges(
        "extract_query",
        _validation_decision,
        {
            "retry": "extract_query",
            "clarify": "clarify",
            "proceed": "detect_ambiguity",   # was "rewrite"
            "research_company": "research_company",  # reached through Send
        },
    )

    graph.add_edge("research_company", "compare")
    graph.add_edge("compare", "record_turn")

    graph.add_edge("clarify", "record_turn")
    graph.add_edge("detect_ambiguity", "rewrite")   # new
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

    graph.add_edge("generate_table", "record_turn")
    graph.add_edge("generate_prose", "record_turn")
    graph.add_edge("generate_mixed", "record_turn")

    graph.add_edge("record_turn", END)

    return graph.compile(checkpointer=checkpointer)


# One-off questions keep nothing. Chat questions share one in-memory
# checkpointer, so conversations last until the Python process stops.
# checkpointer=False also stops company research inside a chat from being saved.
single_turn_app = build_graph(checkpointer=False)
chat_app = build_graph(checkpointer=InMemorySaver())


def _new_turn(query, company=None):
    """
    Input for one question. The checkpointer restores the previous turn's
    state, so every per-question field must be reset here or it leaks into
    the next question. `messages` is the exception: it gets appended to.
    """
    return {
        "messages": [HumanMessage(content=query)],
        "query": query,
        "original_query": query,
        "company_override": company,
        "company": None,
        "year": None,
        "search_query": None,
        "metric": None,
        "validation_error": None,
        "retry_count": 0,
        "is_ambiguous": False,
        "ambiguity_note": None,
        "ambiguous_term": None,
        "chunks": [],
        "route": None,
        "answer": None,
        "sources": [],
        "sub_questions": [],
        "company_results": None,  # None clears it (see collect_results)
    }


def ask(query, company=None, thread_id=None):
    """
    company: optional manual override. If None (default), extract_query_node
    works it out from the question.
    thread_id: optional conversation ID. Questions with the same thread_id
    share a message history. If None, the question stands alone.
    """
    turn = _new_turn(query, company)
    if thread_id:
        result = chat_app.invoke(turn, config={"configurable": {"thread_id": thread_id}})
    else:
        result = single_turn_app.invoke(turn)

    return {
        "question": query,
        "standalone_question": result["original_query"],
        "answer": result["answer"],
        "company_filter": result.get("company"),
        "route": result["route"],
        "sources": result.get("sources", []),
    }


if __name__ == "__main__":
    test_cases = [
        "How much did Apple spend on research and development in 2025?",  # normal, fully specified
        "What was the net income?",                                        # no company -> clarify
        "Compare the combined ratio between Allstate and Progressive.",   # multiple companies -> unfiltered
        "What was Apple's R&D spend?",                                     # no year -> default to 2025, no clarify
        "What was Progressive's net income?",                              # known ambiguous term -> detect_ambiguity should fire
    ]

    for q in test_cases:
        result = ask(q)
        print(f"\n{'='*60}\nQ: {q}")
        print(f"ROUTE: {result['route']} | COMPANY: {result['company_filter']}")
        print(f"ANSWER:\n{result['answer']}")
        if result["sources"]:
            print("SOURCES:")
            for s in result["sources"]:
                print(f"  - {s['company']} | {s['source']}, p{s['page_number']} ({s['chunk_type']}, rerank: {s['rerank_score']})")