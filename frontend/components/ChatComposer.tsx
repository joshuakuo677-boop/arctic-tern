import type { KeyboardEvent } from "react";
import { ArrowUp } from "lucide-react";

import { Button } from "@/components/ui/button";
import { Textarea } from "@/components/ui/textarea";

interface ChatComposerProps {
  value: string;
  loading: boolean;
  disabled?: boolean;
  mode?: "footer" | "inline";
  onChange: (value: string) => void;
  onSend: () => void;
}

export function ChatComposer({
  value,
  loading,
  disabled = false,
  mode = "footer",
  onChange,
  onSend,
}: ChatComposerProps) {
  const handleKeyDown = (event: KeyboardEvent<HTMLTextAreaElement>) => {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      onSend();
    }
  };

  return (
    <div
      className={
        mode === "footer"
          ? "border-t border-brand/8 bg-white px-5 pb-6 pt-4 sm:px-8"
          : "w-full px-5 py-4 sm:px-8"
      }
    >
      <div className="mx-auto w-full max-w-[960px]">
        <div className="flex items-end gap-3 rounded-[28px] border border-brand/10 bg-white p-3 shadow-[0_8px_24px_rgba(18,18,18,0.04)]">
          <Textarea
            value={value}
            onChange={(event) => onChange(event.target.value)}
            onKeyDown={handleKeyDown}
            placeholder="Message Arctic Tern"
            disabled={disabled}
            className="border-none bg-white shadow-none focus-visible:ring-0"
          />
          <Button
            onClick={onSend}
            disabled={disabled || loading || !value.trim()}
            size="icon"
            className="h-12 w-12 rounded-2xl border border-[#00205B] bg-[#00205B] text-white shadow-[0_10px_24px_rgba(0,32,91,0.14)] hover:bg-[#001745] hover:text-white focus-visible:ring-[#00205B]/20 active:bg-[#001745]"
          >
            <ArrowUp className="h-4.5 w-4.5" />
          </Button>
        </div>
      </div>
    </div>
  );
}
