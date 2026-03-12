from __future__ import annotations

from fastapi import APIRouter

from ...core.config import settings


router = APIRouter(tags=["health"])


@router.get("/health")
def health() -> dict[str, str]:
    return {
        "status": "ok",
        "chat_provider": settings.chat_provider,
        "chat_model": settings.chat_model,
        "workspace": settings.workspace,
    }
