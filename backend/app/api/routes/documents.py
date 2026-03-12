from __future__ import annotations

from fastapi import APIRouter

from ...models.document import DocumentsResponse, ProcessDocumentRequest, ProcessDocumentResponse
from ...services.document_service import list_cached_documents, process_markdown


router = APIRouter(tags=["documents"])


@router.get("/documents", response_model=DocumentsResponse)
def list_documents_route() -> DocumentsResponse:
    return list_cached_documents()


@router.post("/documents/process", response_model=ProcessDocumentResponse)
def process_document_route(request: ProcessDocumentRequest) -> ProcessDocumentResponse:
    return process_markdown(request.markdown_path, store=request.store)
