from contextlib import asynccontextmanager
from pathlib import Path
import logging
import time

from app.agents.approval_api import router as approval_router
from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse

from sqlalchemy import text
from sqlalchemy.orm import Session

from botocore.exceptions import BotoCoreError, ClientError

from app.database import get_db, init_db

from app.schemas import (
    TicketCreate,
    TicketResponse,
    TicketStatusUpdate,
    KnowledgeSearchRequest,
    KnowledgeSearchResult,
    RagAskRequest,
    RagAskResponse,
    AgentChatRequest,
    AgentChatResponse,
)

from app.rag.search import semantic_search
from app.llm.bedrock_client import generate_answer

# NEW: Import our LangGraph agent
from app.agents.graph import agent as supportpilot_agent


logger = logging.getLogger(__name__)


# --------------------------------------
# Application lifespan
# --------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    yield


app = FastAPI(
    title="SupportPilot AI",
    description="AI-Powered Customer Support Platform",
    version="1.0.0",
    lifespan=lifespan,
)

app.include_router(approval_router)
BASE_DIR = Path(__file__).resolve().parent

# --------------------------------------
# API Request Monitoring
# --------------------------------------

request_logger = logging.getLogger("uvicorn.error")


@app.middleware("http")
async def monitor_requests(request: Request, call_next):

    start_time = time.perf_counter()
    status_code = 500

    try:
        response = await call_next(request)
        status_code = response.status_code
        return response

    finally:
        duration_ms = (
            time.perf_counter() - start_time
        ) * 1000

        request_logger.info(
            "API_REQUEST method=%s path=%s status=%s duration_ms=%.2f",
            request.method,
            request.url.path,
            status_code,
            duration_ms
        )


# --------------------------------------
# Web dashboard
# --------------------------------------

@app.get("/", include_in_schema=False)
def dashboard():
    return FileResponse(
        BASE_DIR / "static" / "index.html"
    )


# --------------------------------------
# Health check
# --------------------------------------

@app.get("/health")
def health_check(db: Session = Depends(get_db)):
    db.execute(text("SELECT 1"))

    return {
        "status": "healthy",
        "database": "connected"
    }


# --------------------------------------
# Get all tickets
# --------------------------------------

@app.get(
    "/tickets",
    response_model=list[TicketResponse]
)
def get_tickets(
    limit: int = Query(default=100, ge=1, le=500),
    db: Session = Depends(get_db)
):

    query = text("""
        SELECT
            ticket_id,
            customer_reference,
            subject,
            description,
            priority,
            status,
            created_at,
            updated_at
        FROM tickets
        ORDER BY ticket_id DESC
        LIMIT :limit
    """)

    result = db.execute(
        query,
        {"limit": limit}
    )

    return [
        dict(row)
        for row in result.mappings().all()
    ]


# --------------------------------------
# Get one ticket
# --------------------------------------

@app.get(
    "/tickets/{ticket_id}",
    response_model=TicketResponse
)
def get_ticket(
    ticket_id: int,
    db: Session = Depends(get_db)
):

    query = text("""
        SELECT *
        FROM tickets
        WHERE ticket_id = :ticket_id
    """)

    row = db.execute(
        query,
        {"ticket_id": ticket_id}
    ).mappings().one_or_none()

    if row is None:
        raise HTTPException(
            status_code=404,
            detail="Ticket not found"
        )

    return dict(row)


# --------------------------------------
# Create ticket
# --------------------------------------

@app.post(
    "/tickets",
    response_model=TicketResponse,
    status_code=201
)
def create_ticket(
    ticket: TicketCreate,
    db: Session = Depends(get_db)
):

    query = text("""
        INSERT INTO tickets (
            customer_reference,
            subject,
            description,
            priority
        )
        VALUES (
            :customer_reference,
            :subject,
            :description,
            :priority
        )
        RETURNING *
    """)

    result = db.execute(
        query,
        ticket.model_dump()
    )

    new_ticket = dict(
        result.mappings().one()
    )

    db.commit()

    return new_ticket


# --------------------------------------
# Update ticket status
# --------------------------------------

@app.patch(
    "/tickets/{ticket_id}/status",
    response_model=TicketResponse
)
def update_ticket_status(
    ticket_id: int,
    ticket_update: TicketStatusUpdate,
    db: Session = Depends(get_db)
):

    query = text("""
        UPDATE tickets
        SET
            status = :status,
            updated_at = CURRENT_TIMESTAMP
        WHERE ticket_id = :ticket_id
        RETURNING *
    """)

    result = db.execute(
        query,
        {
            "ticket_id": ticket_id,
            "status": ticket_update.status
        }
    )

    updated_ticket = result.mappings().one_or_none()

    if updated_ticket is None:
        db.rollback()

        raise HTTPException(
            status_code=404,
            detail="Ticket not found"
        )

    response = dict(updated_ticket)

    db.commit()

    return response


# --------------------------------------
# Knowledge search using pgvector
# --------------------------------------

@app.post(
    "/knowledge/search",
    response_model=list[KnowledgeSearchResult]
)
def search_knowledge(
    request: KnowledgeSearchRequest
):

    results = semantic_search(
        query=request.query,
        top_k=request.top_k
    )

    return results


# --------------------------------------
# RAG: pgvector + Amazon Bedrock
# --------------------------------------

@app.post(
    "/rag/ask",
    response_model=RagAskResponse
)
def ask_rag(request: RagAskRequest):

    # 1. Search relevant document chunks
    results = semantic_search(
        query=request.question,
        top_k=request.top_k
    )

    # 2. Handle an empty knowledge database
    if not results:
        return {
            "answer": (
                "I couldn't find any company policy "
                "documents to answer this question."
            ),
            "sources": []
        }

    # 3. Prepare retrieved context for Bedrock
    context_parts = []

    for index, result in enumerate(results, start=1):
        context_parts.append(
            f"[S{index}] "
            f"Document: {result['filename']}\n"
            f"Content: {result['content']}"
        )

    context = "\n\n".join(context_parts)

    # 4. Generate answer using Bedrock
    try:
        answer = generate_answer(
            question=request.question,
            context=context
        )

    except (BotoCoreError, ClientError):
        logger.exception("Bedrock invocation failed")

        raise HTTPException(
            status_code=502,
            detail="AI service temporarily unavailable"
        )

    # 5. Return answer and sources
    return {
        "answer": answer,
        "sources": [
            {
                "chunk_id": item["chunk_id"],
                "filename": item["filename"],
                "chunk_index": item["chunk_index"],
                "content": item["content"],
                "similarity": item["similarity"]
            }
            for item in results
        ]
    }


# --------------------------------------
# NEW: LangGraph Agent Chat API
# --------------------------------------

@app.post(
    "/agent/chat",
    response_model=AgentChatResponse
)
def agent_chat(request: AgentChatRequest):

    try:
        result = supportpilot_agent.invoke({
            "question": request.question,
            "action": request.action,
            "ticket_data": (
                request.ticket.model_dump()
                if request.ticket is not None
                else None
            ),
            "confirm_create": request.confirm_create,
        })

    except (BotoCoreError, ClientError):
        logger.exception("Agent Bedrock invocation failed")

        raise HTTPException(
            status_code=502,
            detail="AI service temporarily unavailable"
        )

    return AgentChatResponse(
        question=request.question,
        intent=result["intent"],
        answer=result["answer"],
        needs_human_review=result["needs_human_review"],
        sources=result.get("sources", []),
        created_ticket_id=result.get("created_ticket_id"),
    )