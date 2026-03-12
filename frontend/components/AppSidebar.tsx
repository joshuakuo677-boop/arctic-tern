import { Plus, Trash2 } from "lucide-react";

import { DatabaseSelector } from "@/components/DatabaseSelector";
import { Button } from "@/components/ui/button";
import { cn } from "@/lib/utils";
import type { ChatSession } from "@/types/chat";
import type { DocumentSummary, SourceSelection } from "@/types/document";

interface AppSidebarProps {
  documents: DocumentSummary[];
  sessions: ChatSession[];
  activeSessionId: string | null;
  selectedSource: SourceSelection;
  autoLabel?: string;
  onSourceChange: (value: SourceSelection) => void;
  onNewChat: () => void;
  onSelectSession: (sessionId: string) => void;
  onDeleteSession: (sessionId: string) => void;
}

export function AppSidebar({
  documents,
  sessions,
  activeSessionId,
  selectedSource,
  autoLabel,
  onSourceChange,
  onNewChat,
  onSelectSession,
  onDeleteSession,
}: AppSidebarProps) {
  return (
    <aside className="flex h-screen w-full flex-col border-b border-brand/8 bg-[#FDFDF6] lg:w-[272px] lg:flex-none lg:border-b-0 lg:border-r">
      <div className="px-4 pb-4 pt-5">
        <Button
          className="w-full justify-start gap-2 rounded-2xl"
          variant="default"
          size="lg"
          onClick={onNewChat}
        >
          <Plus className="h-4 w-4" />
          New Chat
        </Button>

        <div className="mt-3">
          <DatabaseSelector
            documents={documents}
            selectedSource={selectedSource}
            autoLabel={autoLabel}
            onSourceChange={onSourceChange}
          />
        </div>
      </div>

      <div className="border-t border-brand/8 px-4 py-4">
        <p className="font-body text-xs font-medium tracking-[0.04em] text-muted">
          Recent Chats
        </p>
      </div>

      <div className="flex-1 px-4 pb-5">
        {sessions.length === 0 ? (
          <div className="rounded-[22px] border border-dashed border-brand/10 bg-white/45 p-4">
            <p className="text-sm leading-6 text-muted">
              Your saved conversations will appear here.
            </p>
          </div>
        ) : (
          <div className="flex flex-col gap-2">
            {sessions.map((session) => (
              <div
                key={session.id}
                className={cn(
                  "group relative rounded-2xl border border-transparent transition",
                  "hover:border-brand/10 hover:bg-white/70",
                  activeSessionId === session.id ? "border-brand/12 bg-white" : "bg-transparent",
                )}
              >
                <button
                  type="button"
                  onClick={() => onSelectSession(session.id)}
                  className="w-full rounded-2xl px-3 py-3 pr-11 text-left"
                >
                  <div className="truncate text-sm font-medium text-ink">{session.title}</div>
                  <div className="mt-1 text-xs text-muted">
                    {new Date(session.updatedAt).toLocaleString("zh-CN", {
                      month: "2-digit",
                      day: "2-digit",
                      hour: "2-digit",
                      minute: "2-digit",
                    })}
                  </div>
                </button>
                <button
                  type="button"
                  aria-label={`删除会话 ${session.title}`}
                  onClick={(event) => {
                    event.preventDefault();
                    event.stopPropagation();
                    onDeleteSession(session.id);
                  }}
                  className={cn(
                    "absolute right-2 top-1/2 flex h-8 w-8 -translate-y-1/2 items-center justify-center rounded-full",
                    "text-muted opacity-0 transition hover:bg-brand/[0.06] hover:text-brand focus-visible:opacity-100 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-brand/20",
                    "group-hover:opacity-100",
                  )}
                >
                  <Trash2 className="h-4 w-4" />
                </button>
              </div>
            ))}
          </div>
        )}
      </div>
    </aside>
  );
}
