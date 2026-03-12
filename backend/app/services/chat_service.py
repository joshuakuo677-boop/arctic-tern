from __future__ import annotations

from ..core.config import settings
from ..models.chat import ChatRequest, ChatResponse, ChatTurn
from .document_service import resolve_bundle
from knowledge_generation import UnifiedLLMBackend
from knowledge_retrieval import GraphLocalRetriever


DIRECT_QA_SYSTEM_PROMPT = """你是 Arctic Tern 中的直接问答助手。

当前未启用文档检索增强回答，请直接基于你的通用知识回答用户问题。

要求：
1. 使用中文回答
2. 回答尽量清晰、简洁、专业
3. 如果问题涉及具体手册步骤，而你无法确认某一步骤是否严格对应 C-172S 手册原文，要明确说明这属于未经过手册检索验证的直接回答
4. 不要虚构你没有把握的手册原句
"""


def _display_exception(exc: Exception, *, max_length: int = 220) -> str:
    text = " ".join(str(exc).strip().split())
    if not text:
        text = exc.__class__.__name__
    if len(text) > max_length:
        text = text[: max_length - 1].rstrip() + "…"
    return text


def _history_to_messages(history: list[ChatTurn]) -> list[dict[str, str]]:
    messages: list[dict[str, str]] = [{"role": "system", "content": DIRECT_QA_SYSTEM_PROMPT}]
    for item in history:
        content = str(item.content).strip()
        if not content:
            continue
        messages.append({"role": item.role, "content": content})
    return messages


def _direct_reply(request: ChatRequest, *, warning: str | None = None) -> ChatResponse:
    api_key = settings.zhipu_api_key if settings.chat_provider == "zhipu" else None
    backend = UnifiedLLMBackend(
        api_key=api_key,
        chat_provider=settings.chat_provider,
        chat_model=settings.chat_model,
        embedding_provider=settings.embedding_provider,
        embedding_model=settings.embedding_model,
        ollama_base_url=settings.ollama_base_url,
    )
    messages = _history_to_messages(request.history)
    messages.append({"role": "user", "content": request.message.strip()})
    reply = backend.chat(
        messages,
        temperature=settings.direct_chat_temperature,
        max_tokens=settings.direct_chat_max_tokens,
        thinking={"type": "disabled"},
    )
    return ChatResponse(
        reply=reply.strip() or "未收到有效回答。",
        mode="direct",
        source_label="直接问答",
        warning=warning,
    )


def chat(request: ChatRequest) -> ChatResponse:
    bundle = resolve_bundle(request.source, request.document_id)
    if bundle is None:
        return _direct_reply(request)

    api_key = settings.zhipu_api_key if settings.chat_provider == "zhipu" else None
    retriever = GraphLocalRetriever(
        chunks_path=bundle.chunks_path,
        extracted_path=bundle.extracted_path,
        api_key=api_key,
        workspace=settings.workspace,
        chat_model=settings.chat_model,
        embedding_model=settings.embedding_model,
        chat_provider=settings.chat_provider,
        embedding_provider=settings.embedding_provider,
        ollama_base_url=settings.ollama_base_url,
        faiss_store_dir=bundle.faiss_dir,
        neo4j_uri=settings.neo4j_uri,
        neo4j_username=settings.neo4j_username,
        neo4j_password=settings.neo4j_password,
    )
    try:
        result = retriever.research(request.message.strip())
        return ChatResponse(
            reply=result.answer,
            mode="rag",
            source_label=bundle.label,
            document_id=None if bundle.doc_id == "__automerge__" else bundle.doc_id,
            graph_mode=result.graph_mode,
            evidence_chunk_ids=result.evidence_chunk_ids,
        )
    except Exception as exc:
        warning = f"RAG 检索不可用：{_display_exception(exc)}。已切换为直接问答。"
        return _direct_reply(request, warning=warning)
    finally:
        retriever.close()
