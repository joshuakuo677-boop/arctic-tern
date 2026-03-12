import type { ChatRequestPayload, ChatResponsePayload } from "@/types/chat";
import type { DocumentsResponse } from "@/types/document";

const API_BASE_URL =
  process.env.NEXT_PUBLIC_API_BASE_URL?.replace(/\/+$/, "") || "http://127.0.0.1:8000";

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${API_BASE_URL}${path}`, {
    ...init,
    headers: {
      "Content-Type": "application/json",
      ...(init?.headers || {}),
    },
    cache: "no-store",
  });

  if (!response.ok) {
    let detail = `${response.status} ${response.statusText}`;
    try {
      const payload = (await response.json()) as { detail?: string };
      if (payload?.detail) {
        detail = payload.detail;
      }
    } catch {
      // ignore JSON parse issues for non-JSON error responses
    }
    throw new Error(detail);
  }

  return (await response.json()) as T;
}

export async function getHealth(): Promise<{ status: string }> {
  return requestJson("/health", { method: "GET" });
}

export async function getDocuments(): Promise<DocumentsResponse> {
  return requestJson("/documents", { method: "GET" });
}

export async function sendChat(payload: ChatRequestPayload): Promise<ChatResponsePayload> {
  return requestJson("/chat", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

