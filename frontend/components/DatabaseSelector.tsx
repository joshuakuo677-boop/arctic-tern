"use client";

import { useEffect, useRef, useState } from "react";
import { Check, ChevronDown } from "lucide-react";

import { Button } from "@/components/ui/button";
import { cn } from "@/lib/utils";
import type { DocumentSummary, SourceSelection } from "@/types/document";

interface DatabaseSelectorProps {
  documents: DocumentSummary[];
  selectedSource: SourceSelection;
  autoLabel?: string;
  onSourceChange: (value: SourceSelection) => void;
}

function selectionLabel(
  selectedSource: SourceSelection,
  documents: DocumentSummary[],
  autoLabel?: string,
) {
  if (selectedSource === "auto") {
    return autoLabel || "Cessna Model 172S NAV III";
  }
  const docId = selectedSource.replace(/^doc:/, "");
  const matched = documents.find((item) => item.doc_id === docId);
  return matched?.label || autoLabel || "Database Selection";
}

export function DatabaseSelector({
  documents,
  selectedSource,
  autoLabel,
  onSourceChange,
}: DatabaseSelectorProps) {
  const [open, setOpen] = useState(false);
  const containerRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    function handlePointerDown(event: MouseEvent) {
      if (!containerRef.current?.contains(event.target as Node)) {
        setOpen(false);
      }
    }

    function handleEscape(event: KeyboardEvent) {
      if (event.key === "Escape") {
        setOpen(false);
      }
    }

    window.addEventListener("mousedown", handlePointerDown);
    window.addEventListener("keydown", handleEscape);
    return () => {
      window.removeEventListener("mousedown", handlePointerDown);
      window.removeEventListener("keydown", handleEscape);
    };
  }, []);

  return (
    <div ref={containerRef} className="relative">
      <Button
        type="button"
        variant="outline"
        aria-expanded={open}
        onClick={() => setOpen((current) => !current)}
        className="h-auto min-h-[68px] w-full items-start justify-between rounded-2xl px-4 py-3.5 text-left"
      >
        <span className="flex min-w-0 items-start">
          <span className="min-w-0">
            <span className="block text-[11px] font-medium uppercase tracking-[0.08em] text-muted">
              Database Selection
            </span>
            <span className="mt-1 block truncate text-sm font-medium leading-6 text-ink">
              {selectionLabel(selectedSource, documents, autoLabel)}
            </span>
          </span>
        </span>
        <ChevronDown
          className={cn(
            "mt-1 h-4 w-4 shrink-0 text-muted transition-transform duration-200",
            open ? "rotate-180" : "rotate-0",
          )}
        />
      </Button>

      <div
        className={cn(
          "absolute left-0 top-[calc(100%+10px)] z-50 w-full origin-top overflow-hidden rounded-2xl border border-brand/10 bg-white shadow-[0_18px_44px_rgba(18,18,18,0.08)] transition-all duration-200 ease-out",
          open
            ? "max-h-40 translate-y-0 opacity-100"
            : "pointer-events-none max-h-0 -translate-y-1 opacity-0",
        )}
      >
        <div className="p-2">
          <button
            type="button"
            onClick={() => {
              onSourceChange("auto");
              setOpen(false);
            }}
            className={cn(
              "relative flex w-full items-center rounded-xl px-3 py-2.5 pr-9 text-left text-sm text-ink transition",
              selectedSource === "auto" ? "bg-brand/[0.08]" : "hover:bg-brand/[0.04]",
            )}
          >
            <span className="truncate">{autoLabel || "Cessna Model 172S NAV III"}</span>
            {selectedSource === "auto" ? (
              <span className="absolute right-3 flex h-4 w-4 items-center justify-center text-brand">
                <Check className="h-4 w-4" />
              </span>
            ) : null}
          </button>
        </div>
      </div>
    </div>
  );
}
