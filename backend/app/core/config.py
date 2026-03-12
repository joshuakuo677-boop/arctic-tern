from __future__ import annotations

import os
from dataclasses import dataclass


def _split_csv(value: str | None) -> list[str]:
    if not value:
        return []
    return [item.strip() for item in value.split(",") if item.strip()]


@dataclass(slots=True)
class Settings:
    app_name: str
    api_prefix: str
    chat_provider: str
    chat_model: str
    embedding_provider: str
    embedding_model: str
    ollama_base_url: str
    workspace: str
    zhipu_api_key: str | None
    neo4j_uri: str | None
    neo4j_username: str | None
    neo4j_password: str | None
    extract_max_concurrency: int
    llm_response_max_tokens: int
    direct_chat_temperature: float
    direct_chat_max_tokens: int
    cors_origins: list[str]


def get_settings() -> Settings:
    return Settings(
        app_name="Arctic Tern API",
        api_prefix="",
        chat_provider=str(os.environ.get("POH_CHAT_PROVIDER", "zhipu")).strip().lower() or "zhipu",
        chat_model=str(os.environ.get("POH_CHAT_MODEL", "glm-5")).strip() or "glm-5",
        embedding_provider=str(os.environ.get("POH_EMBEDDING_PROVIDER", "ollama")).strip().lower()
        or "ollama",
        embedding_model=str(os.environ.get("POH_EMBEDDING_MODEL", "bge-m3")).strip() or "bge-m3",
        ollama_base_url=str(os.environ.get("POH_OLLAMA_BASE_URL", "http://localhost:11434")).strip()
        or "http://localhost:11434",
        workspace=str(os.environ.get("POH_WORKSPACE", "qa_c172s_v1")).strip() or "qa_c172s_v1",
        zhipu_api_key=str(os.environ.get("ZHIPU_API_KEY", "")).strip() or None,
        neo4j_uri=str(os.environ.get("NEO4J_URI", "")).strip() or None,
        neo4j_username=str(os.environ.get("NEO4J_USERNAME", "")).strip() or None,
        neo4j_password=str(os.environ.get("NEO4J_PASSWORD", "")).strip() or None,
        extract_max_concurrency=max(1, int(str(os.environ.get("POH_LLM_MAX_CONCURRENCY", "3")).strip() or "3")),
        llm_response_max_tokens=max(
            1024,
            int(str(os.environ.get("POH_LLM_RESPONSE_MAX_TOKENS", "16384")).strip() or "16384"),
        ),
        direct_chat_temperature=float(
            str(os.environ.get("POH_DIRECT_CHAT_TEMPERATURE", "0.3")).strip() or "0.3"
        ),
        direct_chat_max_tokens=max(
            512,
            int(str(os.environ.get("POH_DIRECT_CHAT_MAX_TOKENS", "2048")).strip() or "2048"),
        ),
        cors_origins=_split_csv(
            str(
                os.environ.get(
                    "BACKEND_CORS_ORIGINS",
                    "http://localhost:3000,http://127.0.0.1:3000",
                )
            ).strip()
        ),
    )


settings = get_settings()
