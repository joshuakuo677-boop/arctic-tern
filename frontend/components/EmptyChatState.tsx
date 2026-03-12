import { ChatComposer } from "@/components/ChatComposer";

interface EmptyChatStateProps {
  draft: string;
  loading: boolean;
  onDraftChange: (value: string) => void;
  onSend: () => void;
}

export function EmptyChatState({
  draft,
  loading,
  onDraftChange,
  onSend,
}: EmptyChatStateProps) {
  return (
    <div className="flex flex-1 items-center justify-center px-5 py-10 sm:px-8">
      <div className="w-full max-w-[960px]">
        <div className="mx-auto max-w-[760px] -translate-y-10 sm:-translate-y-12">
          <p className="mb-8 text-center text-[22px] font-medium leading-9 text-ink sm:text-[26px] sm:leading-10">
            Select a database and start asking questions.
          </p>
          <ChatComposer
            value={draft}
            onChange={onDraftChange}
            onSend={onSend}
            loading={loading}
            mode="inline"
          />
        </div>
      </div>
    </div>
  );
}
