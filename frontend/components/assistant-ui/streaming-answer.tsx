"use client";

import { useMemo, type FC } from "react";
import { useAuiState } from "@assistant-ui/react";
import { cn } from "@/lib/utils";
import { MarkdownText } from "@/components/assistant-ui/markdown-text";
import { StreamingText, type Segment } from "@/components/assistant-ui/elements/streaming-text";

type Block = { kind: "heading" | "line"; segments: Segment[]; count: number };

const TABLE_RULE = /^\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)*\|?$/;

/**
 * Markdown line -> readable words. StreamingText renders plain words, so the
 * reveal drops markup ("**", "#", table pipes) and the answer settles into
 * full Markdown once the part completes.
 */
const toBlock = (line: string): Block | null => {
  const trimmed = line.trim();
  if (!trimmed || TABLE_RULE.test(trimmed)) return null;
  const heading = /^#{1,6}\s+/.test(trimmed);
  let text = trimmed
    .replace(/^#{1,6}\s+/, "")
    .replace(/^[-*+]\s+/, "• ")
    .replace(/\[([^\]]+)\]\([^)]*\)/g, "$1")
    .replace(/\*\*|__|`/g, "");
  if (text.startsWith("|")) {
    text = text
      .split("|")
      .map((cell) => cell.trim())
      .filter(Boolean)
      .join(" · ");
  }
  const words = text.split(/\s+/).filter(Boolean);
  if (words.length === 0) return null;
  return { kind: heading ? "heading" : "line", segments: [{ text: words.join(" ") }], count: words.length };
};

/**
 * Assistant text part. The runtime reveals CORA's Critic-approved answer a few
 * words at a time; while that part is running it renders as StreamingText,
 * then hands over to the regular Markdown renderer.
 */
export const StreamingAnswer: FC = () => {
  const text = useAuiState((s) => (s.part.type === "text" ? s.part.text : ""));
  const running = useAuiState((s) => s.part.status.type === "running");
  const blocks = useMemo(
    () => (running ? text.split("\n").map(toBlock).filter((b): b is Block => b !== null) : []),
    [running, text],
  );

  if (!running || blocks.length === 0) return <MarkdownText />;
  return (
    <div data-slot="aui_streaming-answer" className="aui-md">
      {blocks.map((block, index) => (
        <StreamingText
          key={index}
          segments={block.segments}
          count={block.count}
          streaming={index === blocks.length - 1}
          className={cn(
            "my-2 min-h-0 max-w-none text-base",
            block.kind === "heading" && "mt-4 font-semibold",
          )}
        />
      ))}
    </div>
  );
};
