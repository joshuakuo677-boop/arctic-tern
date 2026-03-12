export type ChatRole = "user" | "assistant";

export interface ChatMessage {
  id: string;
  role: ChatRole;
  content: string;
  meta?: string;
}

export interface ChatSession {
  id: string;
  title: string;
  updatedAt: string;
  messages: ChatMessage[];
}

export interface ChatTurnPayload {
  role: ChatRole;
  content: string;
}

export type ChatSource = "auto" | "direct" | "document";

export interface ChatRequestPayload {
  message: string;
  source: ChatSource;
  document_id?: string;
  history: ChatTurnPayload[];
}

export interface ChatResponsePayload {
  reply: string;
  mode: "rag" | "direct";
  source_label: string;
  document_id?: string | null;
  graph_mode?: string | null;
  evidence_chunk_ids: string[];
  warning?: string | null;
}
