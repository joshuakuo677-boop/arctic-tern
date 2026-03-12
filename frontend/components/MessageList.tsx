import { useEffect, useRef } from "react";

import type { ChatMessage } from "@/types/chat";

import { MessageBubble } from "./MessageBubble";

interface MessageListProps {
  messages: ChatMessage[];
  loading: boolean;
  error: string | null;
}

export function MessageList({ messages, loading, error }: MessageListProps) {
  const bottomRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth", block: "end" });
  }, [messages, loading]);

  return (
    <div className="chat-scrollbar flex-1 overflow-y-auto px-5 pb-6 pt-2 sm:px-8">
      <div className="mx-auto flex w-full max-w-[960px] flex-col gap-6">
        {messages.map((message) => (
          <MessageBubble key={message.id} message={message} />
        ))}

        {loading ? (
          <div className="flex w-full justify-start">
            <div className="rounded-3xl border border-brand/8 bg-white px-5 py-3.5 text-[15px] text-muted sm:text-[16px]">
              Thinking...
            </div>
          </div>
        ) : null}

        {error ? (
          <div className="rounded-2xl border border-red-200 bg-red-50 px-4 py-3 text-[15px] text-red-700 sm:text-[16px]">
            {error}
          </div>
        ) : null}

        <div ref={bottomRef} />
      </div>
    </div>
  );
}
