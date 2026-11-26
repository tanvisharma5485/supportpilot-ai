from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field


class TicketCreate(BaseModel):
    customer_reference: str = Field(
        min_length=1,
        max_length=50
    )
    subject: str = Field(
        min_length=1,
        max_length=200
    )
    description: str = Field(min_length=1)
    priority: Literal["low", "medium", "high"] = "medium"


class TicketResponse(BaseModel):
    ticket_id: int
    customer_reference: str
    subject: str
    description: str
    priority: str
    status: str
    created_at: datetime
    updated_at: datetime


class TicketStatusUpdate(BaseModel):
    status: Literal[
        "open",
        "in_progress",
        "resolved"
    ]



class KnowledgeSearchRequest(BaseModel):
    query: str = Field(min_length=3, max_length=1000)
    top_k: int = Field(default=3, ge=1, le=20)


class KnowledgeSearchResult(BaseModel):
    chunk_id: int
    document_id: int
    chunk_index: int
    filename: str
    content: str
    similarity: float



class RagAskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=1000)
    top_k: int = Field(default=2, ge=1, le=10)


class RagSource(BaseModel):
    chunk_id: int
    filename: str
    chunk_index: int
    content: str
    similarity: float


class AgentChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    action: Literal["create_ticket"] | None = None
    ticket: TicketCreate | None = None
    confirm_create: bool = False


class AgentChatResponse(BaseModel):
    question: str
    intent: Literal[
        "knowledge_question",
        "refund_action",
        "ticket_lookup",
        "ticket_create"
    ]
    answer: str
    needs_human_review: bool
    sources: list[RagSource] = Field(default_factory=list)
    created_ticket_id: int | None = None



class RagAskResponse(BaseModel):
    answer: str
    sources: list[RagSource]
