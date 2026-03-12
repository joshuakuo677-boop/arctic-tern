from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import Any

import faiss
import gradio as gr
import numpy as np

from backend.app.core.paths import (
    LEGACY_RUNTIME_DATA_ROOT,
    RUNTIME_DATA_ROOT,
    ensure_runtime_data_root,
)
from knowledge_generation import (
    KnowledgeGenerator,
    UnifiedLLMBackend,
    extracted_entities,
    extracted_relationships,
)
from knowledge_storage import KnowledgeStorageManager, Neo4jPOHBuilder
from knowledge_retrieval import GraphLocalRetriever


CHAT_PROVIDER = str(os.environ.get("POH_CHAT_PROVIDER", "zhipu")).strip().lower() or "zhipu"
CHAT_MODEL = os.environ.get("POH_CHAT_MODEL", "glm-5")
EMBEDDING_PROVIDER = str(os.environ.get("POH_EMBEDDING_PROVIDER", "ollama")).strip().lower() or "ollama"
EMBEDDING_MODEL = os.environ.get("POH_EMBEDDING_MODEL", "bge-m3")
OLLAMA_BASE_URL = str(os.environ.get("POH_OLLAMA_BASE_URL", "http://localhost:11434")).strip()
WORKSPACE = os.environ.get("POH_WORKSPACE", "qa_c172s_v1")
EXTRACT_MAX_CONCURRENCY = 3
PROJECT_ROOT = Path(__file__).resolve().parent
LEGACY_FAISS_ROOT = PROJECT_ROOT / "runtime_faiss"
APP_THEME = gr.themes.Base(
    primary_hue=gr.themes.colors.slate,
    secondary_hue=gr.themes.colors.gray,
    neutral_hue=gr.themes.colors.slate,
)

DIRECT_QA_SYSTEM_PROMPT = """你是 C-172S 飞行操作问答系统中的直接问答助手。

当前未启用文档检索增强回答，请直接基于你的通用知识回答用户问题。

要求：
1. 使用中文回答
2. 回答尽量清晰、简洁、专业
3. 如果问题涉及具体手册步骤，而你无法确认某一步骤是否严格对应 C-172S 手册原文，要明确说明这属于未经过手册检索验证的直接回答
4. 不要虚构你没有把握的手册原句
"""

ensure_runtime_data_root()

APP_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=Playfair+Display:wght@600;700&display=swap');

:root {
  --deep-blue: #00205B;
  --off-white: #FAF9F6;
  --ink: #121212;
}

html,
body {
  min-height: 100%;
  background: var(--off-white);
  color: var(--ink);
  margin: 0;
}

body {
  background: var(--off-white);
}

.gradio-container {
  max-width: none !important;
  width: 100% !important;
  min-height: 100vh !important;
  margin: 0 !important;
  padding: 20px 22px 22px !important;
  box-sizing: border-box !important;
}

.dialog-shell {
  min-height: calc(100vh - 42px);
  background: var(--off-white);
  border: 1px solid rgba(0, 32, 91, 0.12);
  border-radius: 28px;
  box-shadow: 0 4px 30px rgba(0, 32, 91, 0.06);
  overflow: hidden;
  display: flex;
  flex-direction: column;
}

.dialog-header {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 24px;
  padding: 22px 30px 20px;
  background: rgba(250, 249, 246, 0.82);
  border-bottom: 1px solid rgba(0, 32, 91, 0.1);
  backdrop-filter: blur(12px);
}

.dialog-title {
  margin: 0;
  color: var(--deep-blue);
  font: 600 38px/1.08 "Playfair Display", "Cormorant Garamond", "Songti SC", serif;
  letter-spacing: 0.02em;
}

.top-nav {
  display: flex;
  align-items: center;
  gap: 22px;
  color: var(--deep-blue);
  font: 500 13px/1 "Helvetica Neue", "Inter", "PingFang SC", sans-serif;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  white-space: nowrap;
}

.top-nav span {
  position: relative;
  padding-bottom: 10px;
}

.top-nav span:first-child::after {
  content: "";
  position: absolute;
  left: 0;
  right: 0;
  bottom: 0;
  height: 2px;
  border-radius: 999px;
  background: var(--deep-blue);
}

.dialog-stage {
  flex: 1 1 auto;
  display: grid;
  grid-template-rows: 1fr auto;
  gap: 18px;
  padding: 22px;
  min-height: 0;
}

.chat-frame {
  min-height: 0;
  background: var(--off-white);
  border: 1px solid rgba(0, 32, 91, 0.06);
  border-radius: 24px;
  box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.66);
  overflow: hidden;
  display: flex;
}

.wechat-chatbot {
  flex: 1 1 auto;
  background: transparent !important;
  border: none !important;
  padding: 20px 18px !important;
  min-height: 0 !important;
  position: relative;
  z-index: 2;
  font-family: "Helvetica Neue", "Inter", system-ui, -apple-system, "PingFang SC", sans-serif !important;
  line-height: 1.6 !important;
}

.wechat-chatbot .panel,
.wechat-chatbot .message.user,
.wechat-chatbot .message.bot,
.wechat-chatbot [class*="message-buttons"] {
  max-width: min(75%, 920px) !important;
}

.wechat-chatbot .panel {
  width: fit-content !important;
}

.wechat-chatbot .message,
.wechat-chatbot .message p,
.wechat-chatbot .message div,
.wechat-chatbot .message span {
  font-family: "Helvetica Neue", "Inter", system-ui, -apple-system, "PingFang SC", sans-serif !important;
  line-height: 1.6 !important;
}

.wechat-chatbot .message.user {
  background: var(--deep-blue) !important;
  color: #FFFFFF !important;
  border: 1px solid var(--deep-blue) !important;
  border-radius: 16px 16px 4px 16px !important;
  box-shadow: none !important;
  padding: 14px 16px !important;
}

.wechat-chatbot .message.user,
.wechat-chatbot .message.user * {
  color: #FFFFFF !important;
  font-weight: 500 !important;
}

.wechat-chatbot .message.bot {
  background: #FFFFFF !important;
  color: var(--ink) !important;
  border: none !important;
  border-left: 3px solid var(--deep-blue) !important;
  border-radius: 6px 16px 16px 16px !important;
  box-shadow: 0 4px 16px rgba(0, 32, 91, 0.04) !important;
  padding: 14px 18px !important;
}

.wechat-chatbot .message.bot,
.wechat-chatbot .message.bot * {
  color: var(--ink) !important;
  font-weight: 400 !important;
}

.wechat-chatbot [class*="message-buttons"] {
  width: fit-content !important;
  margin-top: 6px !important;
  opacity: 0;
  transform: translateY(-2px);
  pointer-events: none;
  transition: opacity 0.18s ease, transform 0.18s ease !important;
}

.wechat-chatbot .panel:hover + [class*="message-buttons"],
.wechat-chatbot .panel:hover [class*="message-buttons"],
.wechat-chatbot [class*="message-buttons"]:hover,
.wechat-chatbot [class*="message-buttons"]:focus-within {
  opacity: 1;
  transform: translateY(0);
  pointer-events: auto;
}

.wechat-chatbot .icon-button-wrapper,
.wechat-chatbot .extra-feedback-option,
.wechat-chatbot .extra-feedback-options {
  background: transparent !important;
  border: none !important;
  box-shadow: none !important;
}

.wechat-chatbot .icon-button-wrapper {
  padding: 0 !important;
  gap: 4px !important;
}

.wechat-chatbot .icon-button,
.wechat-chatbot .extra-feedback button,
.wechat-chatbot .extra-feedback-option,
.wechat-chatbot [class*="message-buttons"] button {
  color: #888888 !important;
  background: transparent !important;
  border: none !important;
  box-shadow: none !important;
}

.wechat-chatbot .icon-button:hover,
.wechat-chatbot .extra-feedback button:hover,
.wechat-chatbot [class*="message-buttons"] button:hover {
  color: var(--deep-blue) !important;
  background: transparent !important;
}

.composer {
  padding: 16px 18px 18px;
  background: rgba(255, 255, 255, 0.42);
  border: 1px solid rgba(0, 32, 91, 0.08);
  border-radius: 24px;
  box-shadow: 0 4px 30px rgba(0, 32, 91, 0.04);
}

.composer textarea {
  font: 400 15px/1.7 "Helvetica Neue", "Inter", "PingFang SC", sans-serif !important;
  background: #FFFFFF !important;
  color: var(--ink) !important;
}

.composer .gr-textbox,
.composer .gr-button {
  margin-bottom: 0 !important;
}

.composer .gr-textbox,
.composer .gr-textbox textarea,
.composer .gr-textbox div[data-testid="textbox"] {
  background: #FFFFFF !important;
  border-radius: 18px !important;
}

.composer .gr-textbox textarea,
.composer .gr-textbox div[data-testid="textbox"] {
  border: 1px solid rgba(0, 32, 91, 0.12) !important;
  box-shadow: inset 0 1px 6px rgba(0, 32, 91, 0.04) !important;
}

.send-action button {
  border-radius: 16px !important;
  min-height: 52px !important;
  font: 600 14px/1 "Helvetica Neue", "Inter", "PingFang SC", sans-serif !important;
  background: var(--deep-blue) !important;
  color: var(--off-white) !important;
  border: 1px solid var(--deep-blue) !important;
  box-shadow: 0 10px 24px rgba(0, 32, 91, 0.12) !important;
  transition: transform 0.18s ease, box-shadow 0.18s ease, background-color 0.18s ease;
}

.send-action button:hover {
  transform: translateY(-1px);
  box-shadow: 0 14px 28px rgba(0, 32, 91, 0.16) !important;
  background: #001745 !important;
}

@media (max-width: 980px) {
  .gradio-container {
    padding: 14px !important;
  }

  .dialog-shell {
    min-height: calc(100vh - 28px);
    border-radius: 22px;
  }

  .dialog-header {
    flex-direction: column;
    align-items: flex-start;
    padding: 20px 20px 18px;
  }

  .dialog-title {
    font-size: 30px;
  }

  .top-nav {
    gap: 16px;
    font-size: 12px;
  }

  .dialog-stage {
    padding: 16px;
  }

  .wechat-chatbot {
    padding: 16px 14px !important;
  }
}
"""

def _doc_paths(markdown_path: str) -> dict[str, str]:
    source = Path(markdown_path).expanduser().resolve()
    doc_id = source.stem
    doc_root = RUNTIME_DATA_ROOT / doc_id
    return {
        "doc_id": doc_id,
        "doc_root": str(doc_root),
    }


def _default_history():
    return []


def _rag_ready(chunks_path: str, extracted_path: str) -> bool:
    if not chunks_path or not extracted_path:
        return False
    chunks_file = Path(chunks_path).expanduser().resolve()
    extracted_file = Path(extracted_path).expanduser().resolve()
    return chunks_file.exists() and extracted_file.exists()


def _display_exception(exc: Exception, *, max_length: int = 220) -> str:
    text = " ".join(str(exc).strip().split())
    if not text:
        text = exc.__class__.__name__
    if len(text) > max_length:
        text = text[: max_length - 1].rstrip() + "…"
    return text


def _cached_doc_roots() -> list[Path]:
    if not RUNTIME_DATA_ROOT.exists():
        return []
    roots: list[Path] = []
    for child in sorted(RUNTIME_DATA_ROOT.iterdir(), key=lambda item: item.name):
        if not child.is_dir():
            continue
        if child.name.startswith("__automerge__"):
            continue
        if (child / "chunks.json").exists() and (child / "extracted_kg.json").exists():
            roots.append(child)
    return roots


def _extract_payload_list(payload: Any) -> list[dict[str, Any]]:
    if isinstance(payload, list):
        return [item for item in payload if isinstance(item, dict)]
    if isinstance(payload, dict):
        results = payload.get("results", [])
        items: list[dict[str, Any]] = []
        for result in results if isinstance(results, list) else []:
            if not isinstance(result, dict):
                continue
            candidate = result.get("payload", result)
            if isinstance(candidate, dict):
                items.append(candidate)
        return items
    return []


def _merge_entity_faiss_indices(doc_roots: list[Path], merged_root: Path) -> None:
    merged_records: list[dict[str, Any]] = []
    merged_vectors: list[np.ndarray] = []
    seen_keys: set[tuple[str, str]] = set()
    dimension: int | None = None

    for root in doc_roots:
        index_path = root / "faiss.index"
        metadata_path = root / "faiss_metadata.json"
        if not index_path.exists() or not metadata_path.exists():
            continue
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        records = list(metadata.get("records", []))
        if not records:
            continue
        index = faiss.read_index(str(index_path))
        if index.ntotal != len(records):
            continue
        vectors = np.asarray(index.reconstruct_n(0, index.ntotal), dtype="float32")
        if vectors.ndim != 2 or vectors.shape[0] != len(records):
            continue
        if dimension is None:
            dimension = int(vectors.shape[1])
        elif int(vectors.shape[1]) != dimension:
            continue

        for record, vector in zip(records, vectors):
            key = (str(record.get("item_type", "")).strip(), str(record.get("item_id", "")).strip())
            if not key[0] or not key[1] or key in seen_keys:
                continue
            seen_keys.add(key)
            merged_records.append(record)
            merged_vectors.append(vector)

    index_file = merged_root / "faiss.index"
    metadata_file = merged_root / "faiss_metadata.json"
    if not merged_records or dimension is None:
        if index_file.exists():
            index_file.unlink()
        if metadata_file.exists():
            metadata_file.unlink()
        return

    embeddings = np.asarray(merged_vectors, dtype="float32")
    faiss.normalize_L2(embeddings)
    merged_index = faiss.IndexFlatIP(dimension)
    merged_index.add(embeddings)
    faiss.write_index(merged_index, str(index_file))
    metadata_file.write_text(
        json.dumps(
            {
                "model_name": EMBEDDING_MODEL,
                "dimension": int(dimension),
                "count": len(merged_records),
                "records": merged_records,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )


def _build_auto_cache_bundle() -> tuple[str, str, str, str]:
    doc_roots = _cached_doc_roots()
    if not doc_roots:
        return "", "", "", "未发现可用缓存文档，当前将使用直接问答。"

    if len(doc_roots) == 1:
        root = doc_roots[0]
        return (
            str((root / "chunks.json").resolve()),
            str((root / "extracted_kg.json").resolve()),
            str(root.resolve()),
            f"已自动加载缓存文档: {root.name}",
        )

    merged_root = (RUNTIME_DATA_ROOT / "__automerge__").resolve()
    merged_root.mkdir(parents=True, exist_ok=True)
    merged_chunks_path = merged_root / "chunks.json"
    merged_extracted_path = merged_root / "extracted_kg.json"

    merged_chunks: list[dict[str, Any]] = []
    merged_payloads: list[dict[str, Any]] = []
    seen_chunk_ids: set[str] = set()

    for root in doc_roots:
        chunks = json.loads((root / "chunks.json").read_text(encoding="utf-8"))
        extracted = json.loads((root / "extracted_kg.json").read_text(encoding="utf-8"))
        for chunk in chunks if isinstance(chunks, list) else []:
            if not isinstance(chunk, dict):
                continue
            chunk_id = str(chunk.get("chunk_id", "")).strip()
            if not chunk_id or chunk_id in seen_chunk_ids:
                continue
            seen_chunk_ids.add(chunk_id)
            merged_chunks.append(chunk)
        merged_payloads.extend(_extract_payload_list(extracted))

    merged_chunks_path.write_text(
        json.dumps(merged_chunks, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    merged_extracted_path.write_text(
        json.dumps(merged_payloads, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    _merge_entity_faiss_indices(doc_roots, merged_root)
    return (
        str(merged_chunks_path),
        str(merged_extracted_path),
        str(merged_root),
        f"已自动加载 {len(doc_roots)} 份缓存文档并合并为检索视图。",
    )


def _history_to_messages(history: list[dict[str, str]] | None) -> list[dict[str, str]]:
    messages: list[dict[str, str]] = [{"role": "system", "content": DIRECT_QA_SYSTEM_PROMPT}]
    default_items = _default_history()
    default_text = default_items[0]["content"] if default_items else ""
    for item in history or []:
        if not isinstance(item, dict):
            continue
        role = str(item.get("role", "")).strip()
        content = str(item.get("content", "")).strip()
        if role not in {"user", "assistant"} or not content:
            continue
        if default_text and role == "assistant" and content == default_text:
            continue
        messages.append({"role": role, "content": content})
    return messages


def _clear_local_cache_roots() -> list[str]:
    cleared_roots: list[str] = []
    for root in (RUNTIME_DATA_ROOT, LEGACY_FAISS_ROOT):
        if not root.exists():
            continue
        shutil.rmtree(root)
        cleared_roots.append(str(root.relative_to(PROJECT_ROOT)))
    return cleared_roots


def _clear_graph_workspace() -> str:
    neo4j_uri = os.environ.get("NEO4J_URI") or None
    neo4j_username = os.environ.get("NEO4J_USERNAME") or None
    neo4j_password = os.environ.get("NEO4J_PASSWORD") or None
    if not (neo4j_uri and neo4j_username and neo4j_password):
        return "Neo4j: 未配置，已跳过图谱清理"

    builder = Neo4jPOHBuilder(
        uri=neo4j_uri,
        username=neo4j_username,
        password=neo4j_password,
        workspace=WORKSPACE,
    )
    try:
        removed_count = builder.clear_workspace()
    finally:
        builder.close()
    return f"Neo4j: 已清空当前 workspace 图谱，删除 {removed_count} 个节点"


def handle_process(markdown_path: str):
    if not markdown_path:
        raise gr.Error("请先上传 Markdown 文件。")

    api_key = os.environ.get("ZHIPU_API_KEY") if CHAT_PROVIDER == "zhipu" else None
    paths = _doc_paths(markdown_path)
    generator = KnowledgeGenerator(
        api_key=api_key,
        chat_model=CHAT_MODEL,
        chat_provider=CHAT_PROVIDER,
        ollama_base_url=OLLAMA_BASE_URL,
        max_concurrency=EXTRACT_MAX_CONCURRENCY,
    )
    generation = generator.build(
        markdown_path=markdown_path,
        output_dir=paths["doc_root"],
        doc_id=paths["doc_id"],
    )

    storage = KnowledgeStorageManager(
        api_key=api_key,
        chat_model=CHAT_MODEL,
        embedding_model=EMBEDDING_MODEL,
        chat_provider=CHAT_PROVIDER,
        embedding_provider=EMBEDDING_PROVIDER,
        ollama_base_url=OLLAMA_BASE_URL,
        neo4j_uri=os.environ.get("NEO4J_URI") or None,
        neo4j_username=os.environ.get("NEO4J_USERNAME") or None,
        neo4j_password=os.environ.get("NEO4J_PASSWORD") or None,
        workspace=WORKSPACE,
    )
    storage_result = storage.store(
        chunks_path=generation.chunks_path,
        extracted_path=generation.extracted_path,
        output_dir=paths["doc_root"],
    )

    status_lines = [
        f"Chunk: {generation.chunk_count}",
        f"Entity: {generation.entity_count}",
        f"Relation: {generation.relationship_count}",
        f"Entity Vector: {storage_result.entity_count}",
        f"Neo4j: {storage_result.neo4j_status}",
    ]
    if generation.errors:
        status_lines.append(f"抽取警告: {len(generation.errors)} 个 chunk 失败，首个错误：{generation.errors[0]}")

    return (
        generation.chunks_path,
        generation.extracted_path,
        storage_result.entity_faiss_dir,
        "\n".join(status_lines),
        _default_history(),
    )


def handle_autoload_cached():
    chunks_path, extracted_path, faiss_dir, _summary = _build_auto_cache_bundle()
    if not _rag_ready(chunks_path, extracted_path):
        return "", "", "", _default_history()
    return chunks_path, extracted_path, faiss_dir, _default_history()


def handle_question(
    question: str,
    history: list[dict[str, str]] | None,
    chunks_path: str,
    extracted_path: str,
    faiss_dir: str,
):
    user_message = str(question or "").strip()
    if not user_message:
        yield history or _default_history(), ""
        return

    api_key = os.environ.get("ZHIPU_API_KEY") if CHAT_PROVIDER == "zhipu" else None
    chat_history = list(history or _default_history())
    resolved_chunks_path = chunks_path
    resolved_extracted_path = extracted_path
    resolved_faiss_dir = faiss_dir
    if not _rag_ready(resolved_chunks_path, resolved_extracted_path):
        auto_chunks_path, auto_extracted_path, auto_faiss_dir, _ = _build_auto_cache_bundle()
        if _rag_ready(auto_chunks_path, auto_extracted_path):
            resolved_chunks_path = auto_chunks_path
            resolved_extracted_path = auto_extracted_path
            resolved_faiss_dir = auto_faiss_dir

    rag_ready = _rag_ready(resolved_chunks_path, resolved_extracted_path)
    chat_history.append({"role": "user", "content": user_message})
    if rag_ready:
        chat_history.append({"role": "assistant", "content": "正在进行 RAG 检索回答..."})
    else:
        chat_history.append({"role": "assistant", "content": "当前未加载文档，正在直接调用大模型回答..."})
    yield chat_history, ""

    if rag_ready:
        retriever = GraphLocalRetriever(
            chunks_path=resolved_chunks_path,
            extracted_path=resolved_extracted_path,
            api_key=api_key,
            workspace=WORKSPACE,
            chat_model=CHAT_MODEL,
            embedding_model=EMBEDDING_MODEL,
            chat_provider=CHAT_PROVIDER,
            embedding_provider=EMBEDDING_PROVIDER,
            ollama_base_url=OLLAMA_BASE_URL,
            faiss_store_dir=resolved_faiss_dir or None,
            neo4j_uri=os.environ.get("NEO4J_URI") or None,
            neo4j_username=os.environ.get("NEO4J_USERNAME") or None,
            neo4j_password=os.environ.get("NEO4J_PASSWORD") or None,
        )
        try:
            result = retriever.research(user_message)
            chat_history[-1]["content"] = result.answer
            yield chat_history, ""
            return
        except Exception as exc:
            chat_history[-1]["content"] = (
                f"RAG 检索不可用：{_display_exception(exc)}。正在切换为大模型直接回答..."
            )
            yield chat_history, ""
        finally:
            retriever.close()

    try:
        backend = UnifiedLLMBackend(
            api_key=api_key,
            chat_provider=CHAT_PROVIDER,
            chat_model=CHAT_MODEL,
            embedding_provider=EMBEDDING_PROVIDER,
            embedding_model=EMBEDDING_MODEL,
            ollama_base_url=OLLAMA_BASE_URL,
        )
    except Exception as exc:
        raise gr.Error(f"当前未启用文档检索，且直接问答不可用：{exc}") from exc

    messages = _history_to_messages(history)
    messages.append({"role": "user", "content": user_message})
    answer_parts: list[str] = []
    for delta in backend.stream_chat(
        messages,
        temperature=0.3,
        max_tokens=2048,
        thinking={"type": "disabled"},
    ):
        answer_parts.append(delta)
        chat_history[-1]["content"] = "".join(answer_parts).strip() or "正在回答..."
        yield chat_history, ""
    if not answer_parts:
        content = backend.chat(
            messages,
            temperature=0.3,
            max_tokens=2048,
            thinking={"type": "disabled"},
        )
        chat_history[-1]["content"] = content.strip() or "未收到有效回答。"
        yield chat_history, ""


def handle_clear():
    status_lines: list[str] = []
    try:
        cleared_roots = _clear_local_cache_roots()
        if cleared_roots:
            status_lines.append("本地缓存: 已删除 " + "、".join(cleared_roots))
        else:
            status_lines.append("本地缓存: 未发现可清理目录")
    except Exception as exc:
        status_lines.append(f"本地缓存: 清理失败 - {exc}")

    try:
        status_lines.append(_clear_graph_workspace())
    except Exception as exc:
        status_lines.append(f"Neo4j: 清理失败 - {exc}")

    status_lines.append("页面状态: 已重置")
    return None, "", "", "", "\n".join(status_lines), _default_history(), ""


def launch_app():
    with gr.Blocks(title="C-172S 飞行操作问答系统") as demo:
        chunks_state = gr.State("")
        extracted_state = gr.State("")
        faiss_state = gr.State("")
        with gr.Column(elem_classes=["dialog-shell"]):
            gr.HTML(
                """
                <div class="dialog-header">
                  <h1 class="dialog-title">C-172S 飞行操作问答系统</h1>
                  <div class="top-nav">
                    <span>Q&amp;A</span>
                    <span>KNOWLEDGE</span>
                    <span>OPERATIONS</span>
                  </div>
                </div>
                """
            )
            with gr.Column(elem_classes=["dialog-stage"]):
                with gr.Column(elem_classes=["chat-frame"]):
                    chatbot = gr.Chatbot(
                        label="对话记录",
                        value=_default_history(),
                        height=760,
                        show_label=False,
                        layout="bubble",
                        group_consecutive_messages=False,
                        elem_classes=["wechat-chatbot"],
                    )
                with gr.Column(elem_classes=["composer"]):
                    question = gr.Textbox(
                        label="输入问题",
                        placeholder="请输入飞行运行相关问题",
                        lines=3,
                        show_label=False,
                    )
                    send_button = gr.Button("发送", variant="primary", elem_classes=["send-action"])

        send_button.click(
            handle_question,
            inputs=[question, chatbot, chunks_state, extracted_state, faiss_state],
            outputs=[chatbot, question],
        )
        question.submit(
            handle_question,
            inputs=[question, chatbot, chunks_state, extracted_state, faiss_state],
            outputs=[chatbot, question],
        )
        demo.load(
            handle_autoload_cached,
            outputs=[chunks_state, extracted_state, faiss_state, chatbot],
        )

    return demo.queue()


if __name__ == "__main__":
    launch_app().launch(css=APP_CSS, theme=APP_THEME)
