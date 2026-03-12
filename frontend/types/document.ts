export interface DocumentSummary {
  doc_id: string;
  label: string;
  chunk_count: number;
  entity_count: number;
  relation_count: number;
  has_faiss: boolean;
  updated_at: string;
}

export interface DocumentsResponse {
  documents: DocumentSummary[];
  auto_bundle_available: boolean;
  auto_bundle_doc_count: number;
  auto_bundle_label?: string | null;
}

export type SourceSelection = "auto" | "direct" | `doc:${string}`;

