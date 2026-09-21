"use client";

import { AssistantRuntimeProvider } from "@assistant-ui/react";
import { generateId } from "@assistant-ui/core";
import {
  useLangGraphRuntime,
  type LangChainMessage,
  type LangGraphMessagesEvent,
} from "@assistant-ui/react-langgraph";
import { useCallback, useMemo, type ReactNode } from "react";

import {
  createBrowserThreadListAdapter,
  type AsyncStorageLike,
} from "@/lib/browser-thread-list-adapter";

type CoraOutcome =
  | "completed"
  | "governance_denied"
  | "insufficient_evidence"
  | "blocked"
  | "human_review";

type CoraApiResponse = {
  message: string;
  trace_id: string;
  outcome: CoraOutcome;
  policy_compliant: boolean;
  policy_source: "repository" | "yaml_bootstrap" | null;
  retrieval_tools: string[];
  retrieved_record_count: number;
  audit_event_count: number;
  citations: Array<{
    citation_id: string;
    document_id: string;
    document_name: string | null;
    clause_type: string;
  }>;
};

const storage: AsyncStorageLike = {
  async getItem(key) {
    return globalThis.localStorage?.getItem(key) ?? null;
  },
  async setItem(key, value) {
    globalThis.localStorage?.setItem(key, value);
  },
  async removeItem(key) {
    globalThis.localStorage?.removeItem(key);
  },
};

const historyKey = (threadId: string) => `cora-ui:langgraph:${threadId}`;

const readHistory = (threadId: string): LangChainMessage[] => {
  const raw = globalThis.localStorage?.getItem(historyKey(threadId));
  if (!raw) return [];
  try {
    const parsed: unknown = JSON.parse(raw);
    return Array.isArray(parsed) ? (parsed as LangChainMessage[]) : [];
  } catch {
    return [];
  }
};

const writeHistory = (threadId: string, messages: LangChainMessage[]) => {
  globalThis.localStorage?.setItem(historyKey(threadId), JSON.stringify(messages));
};

const mergeMessages = (
  current: LangChainMessage[],
  incoming: LangChainMessage[],
): LangChainMessage[] => {
  const merged = new Map<string, LangChainMessage>();
  for (const message of [...current, ...incoming]) {
    const id = message.id ?? `cora-message-${generateId()}-${generateId()}`;
    merged.set(id, message.id ? message : { ...message, id });
  }
  return [...merged.values()];
};

const humanMessageText = (message: LangChainMessage): string => {
  if (message.type !== "human") return "";
  if (typeof message.content === "string") return message.content.trim();
  return message.content
    .filter((part) => part.type === "text" || part.type === "text_delta")
    .map((part) => ("text" in part ? part.text : ""))
    .join("\n")
    .trim();
};

const outcomes: readonly CoraOutcome[] = [
  "completed",
  "governance_denied",
  "insufficient_evidence",
  "blocked",
  "human_review",
];

const assertCoraResponse = (value: unknown): CoraApiResponse => {
  const candidate = value as Partial<CoraApiResponse> | null;
  if (
    candidate === null ||
    typeof candidate !== "object" ||
    typeof candidate.message !== "string" ||
    typeof candidate.trace_id !== "string" ||
    !outcomes.includes(candidate.outcome as CoraOutcome) ||
    typeof candidate.policy_compliant !== "boolean" ||
    !(
      candidate.policy_source === null ||
      candidate.policy_source === "repository" ||
      candidate.policy_source === "yaml_bootstrap"
    ) ||
    !Array.isArray(candidate.retrieval_tools) ||
    !candidate.retrieval_tools.every((tool) => typeof tool === "string") ||
    typeof candidate.retrieved_record_count !== "number" ||
    typeof candidate.audit_event_count !== "number" ||
    !Array.isArray(candidate.citations) ||
    !candidate.citations.every(
      (citation) =>
        citation !== null &&
        typeof citation === "object" &&
        typeof citation.citation_id === "string" &&
        typeof citation.document_id === "string" &&
        (citation.document_name === null ||
          typeof citation.document_name === "string") &&
        typeof citation.clause_type === "string",
    )
  ) {
    throw new Error("CORA returned an invalid response contract.");
  }
  return candidate as CoraApiResponse;
};

const outcomeLabel: Record<CoraOutcome, string> = {
  completed: "Verified response",
  governance_denied: "Governance denied",
  insufficient_evidence: "Insufficient evidence",
  blocked: "Blocked by verification",
  human_review: "Human review required",
};

const formatAssistantMessage = (response: CoraApiResponse): string => {
  const tools = response.retrieval_tools.length
    ? response.retrieval_tools.join(", ")
    : "none";
  const policy = response.policy_compliant ? "compliant" : "not compliant";
  return `${response.message}\n\n---\n**${outcomeLabel[response.outcome]}** · Policy: ${policy} · Retrieved: ${response.retrieved_record_count} · Tools: ${tools} · Audit events: ${response.audit_event_count}\n\nTrace: \`${response.trace_id}\``;
};

export function CoraRuntimeProvider({ children }: { children: ReactNode }) {
  const threadListAdapter = useMemo(
    () =>
      createBrowserThreadListAdapter({
        storage,
        prefix: "cora-ui:",
      }),
    [],
  );

  const stream = useCallback(
    async function* (
      messages: LangChainMessage[],
      config: {
        abortSignal: AbortSignal;
        initialize: () => Promise<{
          remoteId: string;
          externalId: string | undefined;
        }>;
      },
    ): AsyncGenerator<LangGraphMessagesEvent<LangChainMessage>> {
      const latestHuman = [...messages]
        .reverse()
        .find((message) => message.type === "human");
      const query = latestHuman ? humanMessageText(latestHuman) : "";
      if (!query) throw new Error("A non-empty question is required.");

      const { remoteId, externalId } = await config.initialize();
      const threadId = externalId ?? remoteId;
      const apiResponse = await fetch("/api/cora/chat", {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({ message: query, thread_id: threadId }),
        signal: config.abortSignal,
      });
      if (!apiResponse.ok) {
        throw new Error("CORA could not produce a verified response.");
      }

      const response = assertCoraResponse(await apiResponse.json());
      const assistantMessage: LangChainMessage = {
        id: `cora-${response.trace_id}`,
        type: "ai",
        content: formatAssistantMessage(response),
        additional_kwargs: {
          metadata: {
            trace_id: response.trace_id,
            outcome: response.outcome,
            citation_ids: response.citations.map((item) => item.citation_id),
          },
        },
      };
      const history = mergeMessages(readHistory(threadId), [
        ...messages,
        assistantMessage,
      ]);
      writeHistory(threadId, history);

      yield { event: "messages/complete", data: [assistantMessage] };
    },
    [],
  );

  const runtime = useLangGraphRuntime({
    stream,
    unstable_allowCancellation: true,
    unstable_threadListAdapter: threadListAdapter,
    load: async (threadId) => ({ messages: readHistory(threadId) }),
  });

  return (
    <AssistantRuntimeProvider runtime={runtime}>
      {children}
    </AssistantRuntimeProvider>
  );
}
