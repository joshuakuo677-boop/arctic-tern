import * as React from "react";

import { cn } from "@/lib/utils";

export interface TextareaProps extends React.TextareaHTMLAttributes<HTMLTextAreaElement> {}

export const Textarea = React.forwardRef<HTMLTextAreaElement, TextareaProps>(
  ({ className, ...props }, ref) => {
    return (
      <textarea
        ref={ref}
        className={cn(
          "flex min-h-[96px] w-full rounded-[24px] border border-brand/10 bg-white px-4 py-3",
          "text-[16px] leading-8 text-ink shadow-[inset_0_1px_6px_rgba(0,32,91,0.03)] transition sm:text-[17px]",
          "outline-none placeholder:text-muted focus-visible:border-brand/20 focus-visible:ring-2 focus-visible:ring-brand/8",
          "disabled:cursor-not-allowed disabled:opacity-50",
          className,
        )}
        {...props}
      />
    );
  },
);

Textarea.displayName = "Textarea";
