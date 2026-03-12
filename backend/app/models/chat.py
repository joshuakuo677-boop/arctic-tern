from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class ChatTurn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(..., min_length=1, max_length=20000)


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=20000)
    source: Literal["auto", "direct", "document"] = "auto"
    document_id: str | None = None
    history: list[ChatTurn] = Field(default_factory=list)


class ChatResponse(BaseModel):
    reply: str
    mode: Literal["rag", "direct"]
    source_label: str
    document_id: str | None = None
    graph_mode: str | None = None
    evidence_chunk_ids: list[str] = Field(default_factory=list)
    warning: str | None = None

