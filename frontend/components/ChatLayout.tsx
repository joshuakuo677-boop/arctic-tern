import type { ReactNode } from "react";

interface ChatLayoutProps {
  sidebar: ReactNode;
  header: ReactNode;
  messages: ReactNode;
  composer?: ReactNode;
}

export function ChatLayout({ sidebar, header, messages, composer }: ChatLayoutProps) {
  return (
    <div className="flex h-screen flex-col overflow-hidden bg-background lg:flex-row">
      {sidebar}
      <section className="flex h-full min-w-0 flex-1 flex-col overflow-hidden bg-white">
        {header}
        {messages}
        {composer}
      </section>
    </div>
  );
}
