from __future__ import annotations

from pydantic import BaseModel, Field


class DocumentSummary(BaseModel):
    doc_id: str
    label: str
    chunk_count: int
    entity_count: int
    relation_count: int
    has_faiss: bool
    updated_at: str


class DocumentsResponse(BaseModel):
    documents: list[DocumentSummary]
    auto_bundle_available: bool
    auto_bundle_doc_count: int
    auto_bundle_label: str | None = None


class ProcessDocumentRequest(BaseModel):
    markdown_path: str = Field(..., min_length=1)
    store: bool = True


class ProcessDocumentResponse(BaseModel):
    doc_id: str
    chunks_path: str
    extracted_path: str
    chunk_count: int
    entity_count: int
    relation_count: int
    entity_vector_count: int | None = None
    neo4j_status: str | None = None
    warnings: list[str] = Field(default_factory=list)

