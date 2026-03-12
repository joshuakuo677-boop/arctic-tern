"use client";

import { useEffect, useState } from "react";

import { AppSidebar } from "@/components/AppSidebar";
import { ChatComposer } from "@/components/ChatComposer";
import { EmptyChatState } from "@/components/EmptyChatState";
import { ChatHeaderLogo } from "@/components/ChatHeaderLogo";
import { ChatLayout } from "@/components/ChatLayout";
import { MessageList } from "@/components/MessageList";
import { getDocuments, sendChat } from "@/lib/api";
import type { ChatMessage, ChatSession, ChatSource, ChatTurnPayload } from "@/types/chat";
import type { DocumentSummary, SourceSelection } from "@/types/document";

const CHAT_SESSIONS_STORAGE_KEY = "arctic-tern-chat-sessions";


function createMessage(role: ChatMessage["role"], content: string, meta?: string): ChatMessage {
  return {
    id: crypto.randomUUID(),
    role,
    content,
    meta,
  };
}


function sourceSelectionToPayload(source: SourceSelection): {
  source: ChatSource;
  documentId?: string;
} {
  if (source === "auto") {
    return { source: "auto" };
  }
  return { source: "document", documentId: source.replace(/^doc:/, "") };
}

function buildSessionTitle(content: string) {
  const compact = content.replace(/\s+/g, " ").trim();
  if (!compact) {
    return "New Chat";
  }
  return compact.length > 42 ? `${compact.slice(0, 42)}…` : compact;
}

function sortSessions(sessions: ChatSession[]) {
  return [...sessions].sort((a, b) => Date.parse(b.updatedAt) - Date.parse(a.updatedAt));
}


export default function HomePage() {
  const [sessions, setSessions] = useState<ChatSession[]>([]);
  const [activeSessionId, setActiveSessionId] = useState<string | null>(null);
  const [draft, setDraft] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [documents, setDocuments] = useState<DocumentSummary[]>([]);
  const [autoLabel, setAutoLabel] = useState("Cessna Model 172S NAV III");
  const [source, setSource] = useState<SourceSelection>("auto");
  const [sessionsHydrated, setSessionsHydrated] = useState(false);

  const activeSession = sessions.find((session) => session.id === activeSessionId) ?? null;
  const messages = activeSession?.messages ?? [];

  useEffect(() => {
    let disposed = false;

    async function bootstrap() {
      try {
        const documentState = await getDocuments();
        if (disposed) {
          return;
        }
        setDocuments(documentState.documents);
        if (documentState.auto_bundle_label) {
          setAutoLabel(documentState.auto_bundle_label);
        }
      } catch (caughtError) {
        if (disposed) {
          return;
        }
        const message =
          caughtError instanceof Error ? caughtError.message : "无法连接后端服务";
        setError(`初始化失败：${message}`);
      }
    }

    void bootstrap();
    return () => {
      disposed = true;
    };
  }, []);

  useEffect(() => {
    try {
      const raw = window.localStorage.getItem(CHAT_SESSIONS_STORAGE_KEY);
      if (!raw) {
        return;
      }
      const parsed = JSON.parse(raw) as unknown;
      if (!Array.isArray(parsed)) {
        return;
      }
      const hydrated = parsed.filter((item): item is ChatSession => {
        return (
          typeof item === "object" &&
          item !== null &&
          typeof (item as ChatSession).id === "string" &&
          typeof (item as ChatSession).title === "string" &&
          typeof (item as ChatSession).updatedAt === "string" &&
          Array.isArray((item as ChatSession).messages)
        );
      });
      const nextSessions = sortSessions(hydrated);
      setSessions(nextSessions);
      setActiveSessionId(nextSessions[0]?.id ?? null);
    } catch {
      // ignore invalid local state
    } finally {
      setSessionsHydrated(true);
    }
  }, []);

  useEffect(() => {
    if (!sessionsHydrated) {
      return;
    }
    window.localStorage.setItem(CHAT_SESSIONS_STORAGE_KEY, JSON.stringify(sessions));
  }, [sessions, sessionsHydrated]);

  const upsertSession = (sessionId: string, updater: (session: ChatSession | null) => ChatSession) => {
    setSessions((current) => {
      const existing = current.find((session) => session.id === sessionId) ?? null;
      const nextSession = updater(existing);
      const remaining = current.filter((session) => session.id !== sessionId);
      return sortSessions([nextSession, ...remaining]);
    });
  };

  const handleSend = async () => {
    const content = draft.trim();
    if (!content || loading) {
      return;
    }

    const userMessage = createMessage("user", content);
    setDraft("");
    setLoading(true);
    setError(null);

    const nextSessionId = activeSessionId ?? crypto.randomUUID();
    const historyPayload: ChatTurnPayload[] = [...messages, userMessage].map((item) => ({
      role: item.role,
      content: item.content,
    }));
    const resolvedSource = sourceSelectionToPayload(source);
    const now = new Date().toISOString();

    upsertSession(nextSessionId, (session) => ({
      id: nextSessionId,
      title: session?.messages.length ? session.title : buildSessionTitle(content),
      updatedAt: now,
      messages: [...(session?.messages ?? []), userMessage],
    }));
    setActiveSessionId(nextSessionId);

    try {
      const response = await sendChat({
        message: content,
        source: resolvedSource.source,
        document_id: resolvedSource.documentId,
        history: historyPayload,
      });
      const metaParts = [response.source_label];
      if (response.graph_mode) {
        metaParts.push(response.graph_mode);
      }
      const fullReply = response.warning
        ? `${response.warning}\n\n${response.reply}`
        : response.reply;
      const assistantMessage = createMessage("assistant", fullReply, metaParts.join(" · "));
      upsertSession(nextSessionId, (session) => ({
        id: nextSessionId,
        title: session?.title || buildSessionTitle(content),
        updatedAt: new Date().toISOString(),
        messages: [...(session?.messages ?? []), assistantMessage],
      }));
    } catch (caughtError) {
      const message =
        caughtError instanceof Error ? caughtError.message : "发送消息时发生未知错误";
      setError(`请求失败：${message}`);
    } finally {
      setLoading(false);
    }
  };

  const handleNewChat = () => {
    setActiveSessionId(null);
    setDraft("");
    setError(null);
  };

  const handleSelectSession = (sessionId: string) => {
    setActiveSessionId(sessionId);
    setDraft("");
    setError(null);
  };

  const handleDeleteSession = (sessionId: string) => {
    const remainingSessions = sessions.filter((session) => session.id !== sessionId);
    setSessions(remainingSessions);

    if (activeSessionId === sessionId) {
      setActiveSessionId(remainingSessions[0]?.id ?? null);
      setDraft("");
      setError(null);
    }
  };

  return (
    <main id="chat-root" className="bg-background text-ink">
      <ChatLayout
        sidebar={
          <AppSidebar
            documents={documents}
            sessions={sessions}
            activeSessionId={activeSessionId}
            selectedSource={source}
            autoLabel={autoLabel}
            onSourceChange={setSource}
            onNewChat={handleNewChat}
            onSelectSession={handleSelectSession}
            onDeleteSession={handleDeleteSession}
          />
        }
        header={<ChatHeaderLogo />}
        messages={
          messages.length === 0 ? (
            <EmptyChatState
              draft={draft}
              loading={loading}
              onDraftChange={setDraft}
              onSend={handleSend}
            />
          ) : (
            <MessageList messages={messages} loading={loading} error={error} />
          )
        }
        composer={messages.length > 0 ? (
          <ChatComposer
            value={draft}
            onChange={setDraft}
            onSend={handleSend}
            loading={loading}
          />
        ) : null}
      />
    </main>
  );
}
