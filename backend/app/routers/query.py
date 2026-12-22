import json
import uuid
from typing import Literal

from fastapi import APIRouter, Depends
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.database import get_db
from app.services.generation import (
    extract_used_citations,
    generate_grounded_answer,
    stream_grounded_answer,
    verify_faithfulness,
)
from app.services.retrieval import retrieve_chunks

router = APIRouter(prefix="/query", tags=["query"])


class QueryRequest(BaseModel):
    question: str = Field(min_length=2)
    top_k: int = Field(default=5, ge=1, le=15)
    mode: Literal["dense", "hybrid", "hybrid_rerank"] = "hybrid_rerank"
    document_ids: list[uuid.UUID] | None = None
    verify: bool = True


class CitationOut(BaseModel):
    citation_number: int
    chunk_id: uuid.UUID
    document_id: uuid.UUID
    filename: str
    page_number: int | None
    section_title: str | None
    snippet: str
    score: float


class QueryResponse(BaseModel):
    answer: str
    mode: str
    retrieval_latency_ms: float
    used_citation_numbers: list[int]
    citations: list[CitationOut]
    faithfulness: dict | None = None


def _format_citations(chunks: list[dict]) -> list[CitationOut]:
    return [
        CitationOut(
            citation_number=idx,
            chunk_id=c["id"],
            document_id=c["document_id"],
            filename=c["filename"],
            page_number=c["page_number"],
            section_title=c["section_title"],
            snippet=c["content"],
            score=round(c["score"], 4),
        )
        for idx, c in enumerate(chunks, start=1)
    ]


@router.post("", response_model=QueryResponse)
def query_documents(payload: QueryRequest, db: Session = Depends(get_db)):
    chunks, latency_ms = retrieve_chunks(
        db=db,
        query=payload.question,
        top_k=payload.top_k,
        mode=payload.mode,
        document_ids=payload.document_ids,
    )
    answer, cited_nums = generate_grounded_answer(payload.question, chunks)
    faithfulness = verify_faithfulness(payload.question, answer, chunks) if payload.verify else None

    return QueryResponse(
        answer=answer,
        mode=payload.mode,
        retrieval_latency_ms=round(latency_ms, 2),
        used_citation_numbers=cited_nums,
        citations=_format_citations(chunks),
        faithfulness=faithfulness,
    )


def _sse_event(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, default=str)}\n\n"


@router.post("/stream")
def stream_query_documents(payload: QueryRequest, db: Session = Depends(get_db)):
    chunks, latency_ms = retrieve_chunks(
        db=db,
        query=payload.question,
        top_k=payload.top_k,
        mode=payload.mode,
        document_ids=payload.document_ids,
    )
    citations = [c.model_dump(mode="json") for c in _format_citations(chunks)]

    def event_generator():
        yield _sse_event(
            "citations",
            {
                "mode": payload.mode,
                "retrieval_latency_ms": round(latency_ms, 2),
                "citations": citations,
            },
        )
        full_answer = []
        for delta in stream_grounded_answer(payload.question, chunks):
            full_answer.append(delta)
            yield _sse_event("token", {"delta": delta})

        answer_text = "".join(full_answer).strip()
        used = extract_used_citations(answer_text, len(chunks))
        faithfulness = verify_faithfulness(payload.question, answer_text, chunks) if payload.verify else None
        yield _sse_event(
            "done",
            {
                "used_citation_numbers": used,
                "faithfulness": faithfulness,
            },
        )

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
