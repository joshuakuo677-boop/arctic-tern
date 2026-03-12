import type { ChatMessage } from "@/types/chat";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import { cn } from "@/lib/utils";

interface MessageBubbleProps {
  message: ChatMessage;
}

export function MessageBubble({ message }: MessageBubbleProps) {
  const isUser = message.role === "user";

  return (
    <div className={`flex w-full ${isUser ? "justify-end" : "justify-start"}`}>
      <div className="max-w-[78%]">
        <div
          className={cn(
            "rounded-3xl px-5 py-4 text-[16px] leading-8 sm:px-6 sm:text-[17px]",
            isUser
              ? "rounded-br-xl bg-brand text-white"
              : "bg-white text-ink",
          )}
        >
          <div
            className={cn(
              "markdown-content break-words",
              isUser ? "markdown-content-user" : "markdown-content-assistant",
            )}
          >
            <ReactMarkdown
              remarkPlugins={[remarkGfm]}
              components={{
                a: ({ className, ...props }) => (
                  <a
                    {...props}
                    className={cn("font-medium underline underline-offset-4", className)}
                    rel="noreferrer"
                    target="_blank"
                  />
                ),
              }}
            >
              {message.content}
            </ReactMarkdown>
          </div>
        </div>
      </div>
    </div>
  );
}
