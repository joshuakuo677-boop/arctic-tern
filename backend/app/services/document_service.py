from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import faiss
import numpy as np

from ..core.config import settings
from ..core.paths import AUTOMERGE_DOC_ID, AUTOMERGE_ROOT, RUNTIME_DATA_ROOT, RUNTIME_LIBRARY_NAME
from ..models.document import DocumentSummary, DocumentsResponse, ProcessDocumentResponse
from knowledge_generation import KnowledgeGenerator, extracted_entities, extracted_relationships
from knowledge_storage import KnowledgeStorageManager


@dataclass(slots=True)
class DocumentBundle:
    doc_id: str
    label: str
    chunks_path: str
    extracted_path: str
    faiss_dir: str


def _doc_root_from_markdown(markdown_path: str) -> tuple[str, Path]:
    source = Path(markdown_path).expanduser().resolve()
    doc_id = source.stem
    return doc_id, (RUNTIME_DATA_ROOT / doc_id)


def _cached_doc_roots() -> list[Path]:
    if not RUNTIME_DATA_ROOT.exists():
        return []
    roots: list[Path] = []
    for child in sorted(RUNTIME_DATA_ROOT.iterdir(), key=lambda item: item.name):
        if not child.is_dir():
            continue
        if child.name.startswith(AUTOMERGE_DOC_ID):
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


def _has_faiss_bundle(root: Path) -> bool:
    return (root / "faiss.index").exists() and (root / "faiss_metadata.json").exists()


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
                "model_name": settings.embedding_model,
                "dimension": int(dimension),
                "count": len(merged_records),
                "records": merged_records,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )


def _build_auto_cache_bundle() -> DocumentBundle | None:
    doc_roots = _cached_doc_roots()
    if not doc_roots:
        return None

    if len(doc_roots) == 1:
        root = doc_roots[0]
        return DocumentBundle(
            doc_id=root.name,
            label=RUNTIME_LIBRARY_NAME,
            chunks_path=str((root / "chunks.json").resolve()),
            extracted_path=str((root / "extracted_kg.json").resolve()),
            faiss_dir=str(root.resolve()),
        )

    AUTOMERGE_ROOT.mkdir(parents=True, exist_ok=True)
    merged_chunks_path = AUTOMERGE_ROOT / "chunks.json"
    merged_extracted_path = AUTOMERGE_ROOT / "extracted_kg.json"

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

    merged_chunks_path.write_text(json.dumps(merged_chunks, ensure_ascii=False, indent=2), encoding="utf-8")
    merged_extracted_path.write_text(
        json.dumps(merged_payloads, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    _merge_entity_faiss_indices(doc_roots, AUTOMERGE_ROOT)

    return DocumentBundle(
        doc_id=AUTOMERGE_DOC_ID,
        label=RUNTIME_LIBRARY_NAME,
        chunks_path=str(merged_chunks_path),
        extracted_path=str(merged_extracted_path),
        faiss_dir=str(AUTOMERGE_ROOT),
    )


def list_cached_documents() -> DocumentsResponse:
    documents: list[DocumentSummary] = []
    for root in _cached_doc_roots():
        chunks_path = root / "chunks.json"
        extracted_path = root / "extracted_kg.json"
        try:
            chunks = json.loads(chunks_path.read_text(encoding="utf-8"))
            extracted = json.loads(extracted_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        stat = extracted_path.stat()
        documents.append(
            DocumentSummary(
                doc_id=root.name,
                label=root.name,
                chunk_count=len(chunks) if isinstance(chunks, list) else 0,
                entity_count=len(extracted_entities(extracted)),
                relation_count=len(extracted_relationships(extracted)),
                has_faiss=_has_faiss_bundle(root),
                updated_at=datetime.fromtimestamp(stat.st_mtime).isoformat(timespec="seconds"),
            )
        )

    auto_bundle = _build_auto_cache_bundle()
    return DocumentsResponse(
        documents=documents,
        auto_bundle_available=auto_bundle is not None,
        auto_bundle_doc_count=len(documents),
        auto_bundle_label=RUNTIME_LIBRARY_NAME if auto_bundle else None,
    )


def resolve_bundle(source: str, document_id: str | None) -> DocumentBundle | None:
    selected = str(source or "auto").strip().lower() or "auto"
    if selected == "direct":
        return None
    if selected == "document":
        if not document_id:
            raise FileNotFoundError("未指定 document_id。")
        root = (RUNTIME_DATA_ROOT / document_id).resolve()
        chunks_path = root / "chunks.json"
        extracted_path = root / "extracted_kg.json"
        if not chunks_path.exists() or not extracted_path.exists():
            raise FileNotFoundError(f"未找到文档缓存：{document_id}")
        return DocumentBundle(
            doc_id=document_id,
            label=document_id,
            chunks_path=str(chunks_path),
            extracted_path=str(extracted_path),
            faiss_dir=str(root),
        )
    bundle = _build_auto_cache_bundle()
    if bundle is None:
        return None
    return bundle


def process_markdown(markdown_path: str, *, store: bool = True) -> ProcessDocumentResponse:
    doc_id, output_root = _doc_root_from_markdown(markdown_path)
    api_key = settings.zhipu_api_key if settings.chat_provider == "zhipu" else None

    generator = KnowledgeGenerator(
        api_key=api_key,
        chat_model=settings.chat_model,
        chat_provider=settings.chat_provider,
        ollama_base_url=settings.ollama_base_url,
        max_concurrency=settings.extract_max_concurrency,
    )
    generation = generator.build(
        markdown_path=markdown_path,
        output_dir=str(output_root),
        doc_id=doc_id,
    )

    entity_vector_count: int | None = None
    neo4j_status: str | None = None
    if store:
        storage = KnowledgeStorageManager(
            api_key=api_key,
            chat_model=settings.chat_model,
            embedding_model=settings.embedding_model,
            chat_provider=settings.chat_provider,
            embedding_provider=settings.embedding_provider,
            ollama_base_url=settings.ollama_base_url,
            neo4j_uri=settings.neo4j_uri,
            neo4j_username=settings.neo4j_username,
            neo4j_password=settings.neo4j_password,
            workspace=settings.workspace,
        )
        storage_result = storage.store(
            chunks_path=generation.chunks_path,
            extracted_path=generation.extracted_path,
            output_dir=str(output_root),
        )
        entity_vector_count = storage_result.entity_count
        neo4j_status = storage_result.neo4j_status

    return ProcessDocumentResponse(
        doc_id=doc_id,
        chunks_path=generation.chunks_path,
        extracted_path=generation.extracted_path,
        chunk_count=generation.chunk_count,
        entity_count=generation.entity_count,
        relation_count=generation.relationship_count,
        entity_vector_count=entity_vector_count,
        neo4j_status=neo4j_status,
        warnings=generation.errors,
    )
