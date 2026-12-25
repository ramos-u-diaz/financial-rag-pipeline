import logging
from typing import Literal, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from src.agents.graph import ask

logger = logging.getLogger("uvicorn.error")

app = FastAPI(
    title="Financial RAG Pipeline",
    description="Conversational question answering over SEC 10-K filings",
    version="4.0.0"
)


class QueryRequest(BaseModel):
    question: str
    company: Optional[Literal["Apple", "Allstate", "Progressive"]] = None
    thread_id: Optional[str] = None  # same ID = same conversation; omit for a one-off question


class SourceModel(BaseModel):
    source: str
    company: str
    page_number: int
    chunk_type: Optional[str] = None
    rerank_score: float


class QueryResponse(BaseModel):
    question: str
    standalone_question: str  # how the agent understood a follow-up
    answer: str
    company_filter: Optional[str]
    route: Optional[str]
    thread_id: Optional[str]
    sources: list[SourceModel]


@app.get("/health")
def health_check():
    return {"status": "healthy"}


@app.post("/query", response_model=QueryResponse)
def query(request: QueryRequest):
    """
    Runs a question through the LangGraph agent and returns a cited answer.

    company: optional filter. Leave it out and the agent works it out.
    thread_id: send the same ID with each question to have a conversation.
    """
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty")

    try:
        result = ask(request.question, company=request.company, thread_id=request.thread_id)
    except Exception:
        # Full details go to the server log, not to the caller
        logger.exception("Pipeline error")
        raise HTTPException(status_code=500, detail="Something went wrong while answering the question")

    return QueryResponse(**result, thread_id=request.thread_id)
