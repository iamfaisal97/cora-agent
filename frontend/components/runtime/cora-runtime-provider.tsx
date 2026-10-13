"use client";

import { AssistantRuntimeProvider } from "@assistant-ui/react";
import { generateId } from "@assistant-ui/core";
import {
  useLangGraphRuntime,
  type LangChainMessage,
  type LangGraphMessagesEvent,
} from "@assistant-ui/react-langgraph";
import { useCallback, useMemo, useRef, useState, type ReactNode } from "react";

import {
  createBrowserThreadListAdapter,
  type AsyncStorageLike,
} from "@/lib/browser-thread-list-adapter";
import {
  CoraActivityProvider,
  CoraRevealProvider,
  type CoraStage,
} from "@/components/runtime/cora-activity";
import { useCoraAuth } from "@/components/runtime/cora-auth";
import { csrfHeaders } from "@/lib/csrf";
import { PdfAttachmentAdapter } from "@/lib/pdf-attachment-adapter";
import { formatCoraMessage, sourceList } from "@/lib/cora-message-format";
import type { CoraTrail } from "@/components/assistant-ui/cora-chain-of-thought";
import { asVerification, type CoraVerification } from "@/components/assistant-ui/critic-verification";
import { useCoraModel, type CoraModelOption } from "@/components/runtime/cora-model";
import { sessionStore, touchActivity } from "@/lib/chat-session";

type CoraOutcome =
  | "completed"
  | "governance_denied"
  | "insufficient_evidence"
  | "blocked"
  | "human_review";

type CoraMode = "governed";

type CoraApiResponse = {
  message: string;
  trace_id: string;
  mode: CoraMode;
  outcome: CoraOutcome;
  policy_compliant: boolean | null;
  policy_source: "repository" | "yaml_bootstrap" | null;
  retrieval_tools: string[];
  retrieved_record_count: number;
  audit_event_count: number;
  citations: Array<{
    citation_id: string;
    source_kind: "institutional_contract" | "user_upload";
    document_id: string;
    document_name: string | null;
    clause_type: string | null;
    page_number: number | null;
    chunk_ordinal: number | null;
  }>;
  trace_url: string | null;
  verification?: CoraVerification | null;
  model?: CoraModelOption | null;
};

type CoraStreamStatus = {
  schema_version: "cora.chat-stream.v1";
  trace_id: string;
  sequence_number: number;
  event_type: string;
  node_name: string | null;
  status: "started" | "succeeded" | "failed" | "blocked";
  safe_details: Record<string, string | number | boolean | null>;
};

type DocumentUploadResponse = {
  document_id: string;
  sanitized_filename: string;
  status: "ready";
  page_count: number;
  chunk_count: number;
  expires_at: string;
};

type PdfReference = { id: string; filename: string };

type ThreadDocumentContext = {
  documentId: string;
  expiresAt: string;
};

const pdfReferences = (message: LangChainMessage): PdfReference[] => {
  if (message.type !== "human" || typeof message.content === "string") return [];
  return message.content.flatMap((part) => {
    if (
      part.type !== "file" ||
      part.source_type !== "id" ||
      typeof part.id !== "string"
    ) {
      return [];
    }
    return [
      {
        id: part.id,
        filename: part.metadata?.filename ?? "document.pdf",
      },
    ];
  });
};

const assertDocumentUpload = (value: unknown): DocumentUploadResponse => {
  const candidate = value as Partial<DocumentUploadResponse> | null;
  if (
    candidate === null ||
    typeof candidate !== "object" ||
    typeof candidate.document_id !== "string" ||
    typeof candidate.sanitized_filename !== "string" ||
    candidate.status !== "ready" ||
    typeof candidate.page_count !== "number" ||
    typeof candidate.chunk_count !== "number" ||
    typeof candidate.expires_at !== "string"
  ) {
    throw new Error("CORA returned an invalid document receipt.");
  }
  return candidate as DocumentUploadResponse;
};

// Conversations are session-scoped: see lib/chat-session.ts.
const storage: AsyncStorageLike = {
  async getItem(key) {
    return sessionStore.getItem(key);
  },
  async setItem(key, value) {
    sessionStore.setItem(key, value);
  },
  async removeItem(key) {
    sessionStore.removeItem(key);
  },
};

const historyKey = (ownerId: string, threadId: string) =>
  `cora-ui:${ownerId}:langgraph:${threadId}`;

const readHistory = (ownerId: string, threadId: string): LangChainMessage[] => {
  const raw = sessionStore.getItem(historyKey(ownerId, threadId));
  if (!raw) return [];
  try {
    const parsed: unknown = JSON.parse(raw);
    return Array.isArray(parsed) ? (parsed as LangChainMessage[]) : [];
  } catch {
    return [];
  }
};

const writeHistory = (
  ownerId: string,
  threadId: string,
  messages: LangChainMessage[],
) => {
  sessionStore.setItem(historyKey(ownerId, threadId), JSON.stringify(messages));
};

const documentContextKey = (ownerId: string, threadId: string) =>
  `cora-ui:${ownerId}:document:${threadId}`;

const readDocumentContext = (
  ownerId: string,
  threadId: string,
): ThreadDocumentContext | null => {
  const key = documentContextKey(ownerId, threadId);
  const raw = sessionStore.getItem(key);
  if (!raw) return null;
  try {
    const candidate = JSON.parse(raw) as Partial<ThreadDocumentContext>;
    if (
      typeof candidate.documentId !== "string" ||
      typeof candidate.expiresAt !== "string" ||
      !Number.isFinite(Date.parse(candidate.expiresAt)) ||
      Date.parse(candidate.expiresAt) <= Date.now()
    ) {
      sessionStore.removeItem(key);
      return null;
    }
    return candidate as ThreadDocumentContext;
  } catch {
    sessionStore.removeItem(key);
    return null;
  }
};

const writeDocumentContext = (
  ownerId: string,
  threadId: string,
  context: ThreadDocumentContext,
) => {
  sessionStore.setItem(documentContextKey(ownerId, threadId), JSON.stringify(context));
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

type ChatHistoryTurn = {
  role: "user" | "assistant";
  content: string;
  citation_ids: string[];
};

// Earlier turns sent with each question so the backend can resolve
// follow-ups ("which law governs it?"). Bounded to match the API contract.
const HISTORY_TURNS = 6;
const HISTORY_TURN_CHARS = 1_500;

const conversationHistory = (messages: LangChainMessage[]): ChatHistoryTurn[] =>
  messages
    .flatMap((message): ChatHistoryTurn[] => {
      if (message.type === "human") {
        const text = humanMessageText(message);
        return text
          ? [{ role: "user", content: text.slice(0, HISTORY_TURN_CHARS), citation_ids: [] }]
          : [];
      }
      if (message.type !== "ai" || typeof message.content !== "string") return [];
      const metadata = (message.additional_kwargs as { metadata?: { citation_ids?: unknown } })
        ?.metadata;
      const citationIds = Array.isArray(metadata?.citation_ids)
        ? metadata.citation_ids.filter((id): id is string => typeof id === "string").slice(0, 50)
        : [];
      return message.content.trim()
        ? [
            {
              role: "assistant",
              content: message.content.slice(0, HISTORY_TURN_CHARS),
              citation_ids: citationIds,
            },
          ]
        : [];
    })
    .slice(-HISTORY_TURNS);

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
    candidate.mode !== "governed" ||
    !outcomes.includes(candidate.outcome as CoraOutcome) ||
    !(
      candidate.policy_compliant === null ||
      typeof candidate.policy_compliant === "boolean"
    ) ||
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
        (citation.source_kind === "institutional_contract" ||
          citation.source_kind === "user_upload") &&
        typeof citation.document_id === "string" &&
        (citation.document_name === null ||
          typeof citation.document_name === "string") &&
        (citation.clause_type === null || typeof citation.clause_type === "string") &&
        (citation.page_number === null || typeof citation.page_number === "number") &&
        (citation.chunk_ordinal === null || typeof citation.chunk_ordinal === "number"),
    ) &&
    !(candidate.trace_url !== null && typeof candidate.trace_url !== "string") ||
    !(
      candidate.verification === undefined ||
      candidate.verification === null ||
      asVerification(candidate.verification) !== null
    ) ||
    !(
      candidate.model === undefined ||
      candidate.model === null ||
      (typeof candidate.model === "object" &&
        typeof candidate.model.id === "string" &&
        typeof candidate.model.label === "string" &&
        typeof candidate.model.default === "boolean")
    )
  ) {
    throw new Error("CORA returned an invalid response contract.");
  }
  return candidate as CoraApiResponse;
};

const formatAssistantMessage = (response: CoraApiResponse): string =>
  formatCoraMessage(response.message, response.citations);

// The reveal runs only after the Critic has approved the whole answer, so no
// unverified text is ever shown; it is presentation, not token streaming.
const REVEAL_TICK_MS = 40;
const REVEAL_MAX_TICKS = 50; // about two seconds, however long the answer
const REVEAL_MIN_WORDS = 12;

/** Growing prefixes of `content`, a few words at a time, whitespace intact. */
const revealPrefixes = function* (content: string) {
  const tokens = content.split(/(\s+)/); // words at even indices
  const words = Math.ceil(tokens.length / 2);
  const reducedMotion =
    globalThis.matchMedia?.("(prefers-reduced-motion: reduce)").matches ?? false;
  if (words < REVEAL_MIN_WORDS || reducedMotion) return;
  const step = Math.max(2, Math.ceil(words / REVEAL_MAX_TICKS));
  for (let shown = step; shown < words; shown += step) {
    yield tokens.slice(0, shown * 2 - 1).join("");
  }
};

const sleep = (ms: number, signal: AbortSignal) =>
  new Promise<void>((resolve) => {
    const timer = setTimeout(resolve, ms);
    signal.addEventListener("abort", () => {
      clearTimeout(timer);
      resolve();
    }, { once: true });
  });

const parseSse = async function* (response: Response) {
  if (!response.body) throw new Error("CORA returned no response stream.");
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  while (true) {
    const { value, done } = await reader.read();
    buffer += decoder.decode(value, { stream: !done });
    let boundary = buffer.indexOf("\n\n");
    while (boundary >= 0) {
      const block = buffer.slice(0, boundary);
      buffer = buffer.slice(boundary + 2);
      const lines = block.split("\n");
      const event = lines.find((line) => line.startsWith("event: "))?.slice(7);
      const data = lines
        .filter((line) => line.startsWith("data: "))
        .map((line) => line.slice(6))
        .join("\n");
      if (event && data) yield { event, data: JSON.parse(data) as unknown };
      boundary = buffer.indexOf("\n\n");
    }
    if (done) break;
  }
};

export function CoraRuntimeProvider({ children }: { children: ReactNode }) {
  const { user } = useCoraAuth();
  const { selectedId: selectedModelId } = useCoraModel();
  const [stages, setStages] = useState<readonly CoraStage[]>([]);
  // Stop during the reveal skips the animation; the verified answer is kept.
  const skipRevealRef = useRef(false);
  const [revealing, setRevealing] = useState(false);
  const reveal = useMemo(
    () => ({ revealing, skip: () => { skipRevealRef.current = true; } }),
    [revealing],
  );
  const pdfAttachments = useMemo(() => new PdfAttachmentAdapter(), []);
  const threadListAdapter = useMemo(
    () =>
      createBrowserThreadListAdapter({
        storage,
        prefix: `cora-ui:${user.user_id}:`,
      }),
    [user.user_id],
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
      const attachments = latestHuman ? pdfReferences(latestHuman) : [];
      if (attachments.length > 1) {
        throw new Error("Only one PDF can be attached to each message.");
      }
      const query = latestHuman ? humanMessageText(latestHuman) : "";
      const effectiveQuery =
        query ||
        (attachments.length === 1
          ? "Analyze this uploaded contract and summarize its key terms, obligations, renewal, termination, and risk provisions."
          : "");
      if (!effectiveQuery) throw new Error("A non-empty question is required.");

      touchActivity();
      const { remoteId, externalId } = await config.initialize();
      const threadId = externalId ?? remoteId;
      setStages([]);
      // Mirrors `stages` locally so the finished trail can be saved on the answer.
      let trail: CoraStage[] = [];
      const recordStage = (stage: CoraStage) => {
        const previous = trail.find((item) => item.nodeName === stage.nodeName);
        trail = [
          ...trail.filter((item) => item.nodeName !== stage.nodeName),
          { ...stage, details: { ...previous?.details, ...stage.details } },
        ];
        setStages(trail);
      };
      const runStartedAt = Date.now();
      let documentId = readDocumentContext(user.user_id, threadId)?.documentId ?? null;
      const attachment = attachments[0];
      try {
        if (attachment) {
          const file = pdfAttachments.getFile(attachment.id);
          if (!file) throw new Error("The attached PDF is no longer available.");
          recordStage({ sequenceNumber: 0, nodeName: "document_upload", status: "started" });
          const form = new FormData();
          form.set("thread_id", threadId);
          form.set("file", file, attachment.filename);
          const uploadResponse = await fetch("/api/cora/documents", {
            method: "POST",
            headers: await csrfHeaders(),
            body: form,
            credentials: "include",
            signal: config.abortSignal,
          });
          if (!uploadResponse.ok) {
            throw new Error("CORA could not securely process the attached PDF.");
          }
          const receipt = assertDocumentUpload(await uploadResponse.json());
          documentId = receipt.document_id;
          writeDocumentContext(user.user_id, threadId, {
            documentId: receipt.document_id,
            expiresAt: receipt.expires_at,
          });
          recordStage({ sequenceNumber: 0, nodeName: "document_upload", status: "succeeded" });
        }

        const apiResponse = await fetch("/api/cora/chat/stream", {
          method: "POST",
          headers: {
            "content-type": "application/json",
            ...(await csrfHeaders()),
          },
          body: JSON.stringify({
            message: effectiveQuery,
            thread_id: threadId,
            document_id: documentId,
            history: conversationHistory(readHistory(user.user_id, threadId)),
            // The answering model chosen in the composer; the server validates it.
            ...(selectedModelId ? { model_id: selectedModelId } : {}),
          }),
          credentials: "include",
          signal: config.abortSignal,
        });
        if (!apiResponse.ok) {
          throw new Error("CORA could not produce a response.");
        }
        const messageId = `cora-working-${generateId()}`;
        yield {
          event: "messages/partial",
          data: [{ id: messageId, type: "ai", content: "" }],
        };
        let response: CoraApiResponse | null = null;
        for await (const item of parseSse(apiResponse)) {
          touchActivity(); // a running answer is not idle time
          if (item.event === "status") {
            const status = item.data as Partial<CoraStreamStatus>;
            if (
              typeof status.sequence_number === "number" &&
              (status.node_name === null || typeof status.node_name === "string") &&
              ["started", "succeeded", "failed", "blocked"].includes(
                status.status ?? "",
              )
            ) {
              // One row per stage: a stage's later event (e.g. succeeded)
              // replaces its earlier one. Run-level events have no node name.
              if (status.node_name == null) continue;
              recordStage({
                sequenceNumber: status.sequence_number!,
                nodeName: status.node_name,
                status: status.status as CoraStage["status"],
                details: status.safe_details ?? {},
              });
            }
          } else if (item.event === "final") {
            response = assertCoraResponse(item.data);
          } else if (item.event === "error") {
            const error = item.data as { code?: unknown };
            if (error.code === "document_unavailable") {
              sessionStore.removeItem(documentContextKey(user.user_id, threadId));
              throw new Error(
                "The uploaded document has expired or is unavailable. Please upload it again.",
              );
            }
            throw new Error("CORA could not produce a response.");
          }
        }
        if (!response) throw new Error("CORA stream ended without a response.");
        const content = formatAssistantMessage(response);
        const savedTrail: CoraTrail = {
          steps: [...trail].sort((a, b) => a.sequenceNumber - b.sequenceNumber),
          durationMs: Date.now() - runStartedAt,
          sources: sourceList(response.citations),
        };
        const assistantMessage: LangChainMessage = {
          id: messageId,
          type: "ai",
          content,
          additional_kwargs: {
            metadata: {
              trace_id: response.trace_id,
              outcome: response.outcome,
              citation_ids: response.citations.map((item) => item.citation_id),
              // Shown under the answer as the "Critic verification" panel.
              verification: response.verification ?? null,
              model: response.model ?? null,
              trail: savedTrail,
            },
          },
        };
        // Saved before the reveal: an interrupted animation never loses the
        // verified answer, and a reload shows it in full.
        const history = mergeMessages(readHistory(user.user_id, threadId), [
          ...messages,
          assistantMessage,
        ]);
        writeHistory(user.user_id, threadId, history);

        setStages([]);
        skipRevealRef.current = false;
        setRevealing(true);
        for (const prefix of revealPrefixes(content)) {
          if (skipRevealRef.current || config.abortSignal.aborted) break;
          yield {
            event: "messages/partial",
            data: [
              {
                id: messageId,
                type: "ai",
                content: prefix,
                // The trail stays in place above the text while it reveals.
                additional_kwargs: { metadata: { trail: savedTrail } },
              },
            ],
          };
          await sleep(REVEAL_TICK_MS, config.abortSignal);
        }
        setRevealing(false);

        yield { event: "messages/complete", data: [assistantMessage] };
      } finally {
        if (attachment) pdfAttachments.release(attachment.id);
        setStages([]);
        setRevealing(false);
      }
    },
    [pdfAttachments, user.user_id, selectedModelId],
  );

  const runtime = useLangGraphRuntime({
    stream,
    adapters: { attachments: pdfAttachments },
    unstable_allowCancellation: true,
    unstable_threadListAdapter: threadListAdapter,
    load: async (threadId) => ({
      messages: readHistory(user.user_id, threadId),
    }),
  });

  return (
    <AssistantRuntimeProvider runtime={runtime}>
      <CoraRevealProvider value={reveal}>
        <CoraActivityProvider stages={stages}>{children}</CoraActivityProvider>
      </CoraRevealProvider>
    </AssistantRuntimeProvider>
  );
}
