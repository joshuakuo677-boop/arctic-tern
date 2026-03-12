from __future__ import annotations

from fastapi import APIRouter

from ...models.chat import ChatRequest, ChatResponse
from ...services.chat_service import chat


router = APIRouter(tags=["chat"])


@router.post("/chat", response_model=ChatResponse)
def chat_route(request: ChatRequest) -> ChatResponse:
    return chat(request)
