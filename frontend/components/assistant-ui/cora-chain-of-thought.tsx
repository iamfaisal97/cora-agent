"use client";

import { useEffect, useState, type FC } from "react";
import { useAuiState } from "@assistant-ui/react";
import {
  BadgeCheckIcon,
  CheckCheckIcon,
  FileTextIcon,
  LayersIcon,
  MessageSquareTextIcon,
  PenLineIcon,
  RouteIcon,
  SearchIcon,
  ShieldCheckIcon,
  ShieldXIcon,
  UserCheckIcon,
  type LucideIcon,
} from "lucide-react";
import {
  ChainOfThought,
  ChainOfThoughtContent,
  ChainOfThoughtHeader,
  ChainOfThoughtSearchResult,
  ChainOfThoughtSearchResults,
  ChainOfThoughtStep,
} from "@/components/ai-elements/chain-of-thought";
import { mono, ShimmerLabel } from "@/components/assistant-ui/elements/surfaces";
import { asVerification, type CoraVerification } from "@/components/assistant-ui/critic-verification";
import { useCoraActivity, type CoraStage } from "@/components/runtime/cora-activity";
import {
  currentStageLabel,
  DIVERSION_STAGES,
  STAGE_DONE_LABELS,
  STAGE_LABELS,
  STAGE_ORDER,
} from "@/lib/cora-stages";

/** The reasoning trail saved on an answer's metadata. */
export type CoraTrail = {
  steps: CoraStage[];
  durationMs: number;
  sources: string[];
};

const STAGE_ICONS: Record<string, LucideIcon> = {
  document_upload: FileTextIcon,
  contextualizer: MessageSquareTextIcon,
  planner: RouteIcon,
  governance: ShieldCheckIcon,
  governance_rejection: ShieldXIcon,
  retrieval: SearchIcon,
  evidence: LayersIcon,
  writer: PenLineIcon,
  critic: BadgeCheckIcon,
  human_review: UserCheckIcon,
  finalizer: CheckCheckIcon,
};

const MAX_SOURCE_BADGES = 6;

const isStage = (value: unknown): value is CoraStage => {
  const v = value as Partial<CoraStage> | null;
  return (
    !!v &&
    typeof v.sequenceNumber === "number" &&
    (v.nodeName === null || typeof v.nodeName === "string") &&
    ["started", "succeeded", "failed", "blocked"].includes(v.status ?? "")
  );
};

export const asTrail = (value: unknown): CoraTrail | null => {
  const v = value as Partial<CoraTrail> | null;
  if (
    !v ||
    !Array.isArray(v.steps) ||
    !v.steps.every(isStage) ||
    typeof v.durationMs !== "number" ||
    !Array.isArray(v.sources) ||
    !v.sources.every((s) => typeof s === "string")
  ) {
    return null;
  }
  return v as CoraTrail;
};

const formatElapsed = (seconds: number): string =>
  seconds < 60
    ? `${seconds}s`
    : `${Math.floor(seconds / 60)}m ${String(seconds % 60).padStart(2, "0")}s`;

/** Seconds since mount, i.e. since the run started. */
const useElapsed = (): string => {
  const [seconds, setSeconds] = useState(0);
  useEffect(() => {
    const start = Date.now();
    const timer = window.setInterval(
      () => setSeconds(Math.floor((Date.now() - start) / 1000)),
      1000,
    );
    return () => window.clearInterval(timer);
  }, []);
  return formatElapsed(seconds);
};

/** Live header: the current step, shimmering, with elapsed time. */
const LiveTitle: FC<{ stages: readonly CoraStage[] }> = ({ stages }) => {
  const elapsed = useElapsed();
  const label = currentStageLabel(stages);
  return (
    <span className="flex items-center gap-2.5" role="status" aria-live="polite">
      <ShimmerLabel
        key={label}
        className="fade-in slide-in-from-bottom-1 animate-in min-w-0 truncate duration-300"
      >
        {label}
      </ShimmerLabel>
      <span className={`${mono} shrink-0 tabular-nums`}>{elapsed}</span>
    </span>
  );
};

const plural = (n: number, word: string) => `${n} ${word}${n === 1 ? "" : "s"}`;

type DisplayStep = {
  nodeName: string;
  status: "complete" | "active" | "pending";
  stage?: CoraStage;
};

/** Canonical order; unreached stages show as pending only while live. */
const displaySteps = (stages: readonly CoraStage[], live: boolean): DisplayStep[] => {
  const reached = new Map(
    stages.filter((s) => s.nodeName).map((s) => [s.nodeName as string, s]),
  );
  const diverted = [...reached.keys()].some((name) => DIVERSION_STAGES.has(name));
  return STAGE_ORDER.flatMap<DisplayStep>((nodeName) => {
    const stage = reached.get(nodeName);
    if (stage) {
      return [{ nodeName, stage, status: stage.status === "started" ? "active" : "complete" }];
    }
    const showPending =
      live && !diverted && !DIVERSION_STAGES.has(nodeName) && nodeName !== "document_upload";
    return showPending ? [{ nodeName, status: "pending" }] : [];
  });
};

const stepLabel = ({ nodeName, status, stage }: DisplayStep): string => {
  if (nodeName === "governance" && stage?.status === "blocked") {
    return "Access policy did not allow this request";
  }
  if (nodeName === "critic" && stage?.status === "blocked" && stage.details?.route) {
    return "Asked for a revision";
  }
  return (status === "complete" ? STAGE_DONE_LABELS : STAGE_LABELS)[nodeName] ?? nodeName;
};

const stepDescription = (
  { nodeName, stage }: DisplayStep,
  verification: CoraVerification | null,
): string | undefined => {
  const details = stage?.details;
  if (nodeName === "retrieval" && typeof details?.passages === "number") {
    const documents = typeof details.documents === "number" ? details.documents : 0;
    return details.passages === 0
      ? "No matching passages found"
      : `Found ${plural(details.passages, "passage")} in ${plural(documents, "document")}`;
  }
  if (nodeName === "critic" && stage?.status !== "started" && verification?.claims.length) {
    const supported = verification.claims.filter((c) => c.support === "supported").length;
    return `${supported} of ${plural(verification.claims.length, "claim")} supported by the evidence`;
  }
  return undefined;
};

/**
 * CORA's reasoning trail: each workflow step with its status, content-free
 * counts and, once the answer is verified, the sources it cites.
 */
export const CoraReasoningTrail: FC<{
  stages: readonly CoraStage[];
  live: boolean;
  durationMs?: number;
  sources?: readonly string[];
  verification?: CoraVerification | null;
}> = ({ stages, live, durationMs, sources = [], verification = null }) => {
  const steps = displaySteps(stages, live);
  if (steps.length === 0) return null;
  const done = steps.filter((s) => s.status === "complete").length;
  const title = live ? (
    <LiveTitle stages={stages} />
  ) : (
    `How CORA answered · ${plural(done, "step")}${
        durationMs ? ` · ${Math.max(1, Math.round(durationMs / 1000))}s` : ""
      }`
  );

  return (
    <ChainOfThought className="mb-4 max-w-none" data-slot="cora-reasoning-trail">
      <ChainOfThoughtHeader>{title}</ChainOfThoughtHeader>
      <ChainOfThoughtContent>
        {steps.map((step) => (
          <ChainOfThoughtStep
            key={step.nodeName}
            icon={STAGE_ICONS[step.nodeName]}
            status={step.status}
            label={stepLabel(step)}
            description={stepDescription(step, verification)}
          >
            {step.nodeName === "retrieval" && sources.length > 0 && (
              <ChainOfThoughtSearchResults>
                {sources.slice(0, MAX_SOURCE_BADGES).map((source, index) => (
                  <ChainOfThoughtSearchResult key={source} title={source}>
                    [{index + 1}] {source}
                  </ChainOfThoughtSearchResult>
                ))}
                {sources.length > MAX_SOURCE_BADGES && (
                  <ChainOfThoughtSearchResult>
                    +{sources.length - MAX_SOURCE_BADGES} more
                  </ChainOfThoughtSearchResult>
                )}
              </ChainOfThoughtSearchResults>
            )}
          </ChainOfThoughtStep>
        ))}
      </ChainOfThoughtContent>
    </ChainOfThought>
  );
};

/**
 * The one trail above an assistant message: live while CORA works, then the
 * saved trail. A single instance at one position keeps its open state, so it
 * collapses only when the user clicks the header.
 */
export const CoraMessageTrail: FC = () => {
  // A stable reference; deriving inside the selector would loop getSnapshot.
  const custom = useAuiState(
    (s) => s.message.metadata?.custom as { trail?: unknown; verification?: unknown } | undefined,
  );
  const running = useAuiState((s) => s.message.status?.type === "running");
  const liveStages = useCoraActivity();
  const trail = asTrail(custom?.trail);
  if (!trail && !running) return null;
  return (
    <CoraReasoningTrail
      stages={trail ? trail.steps : liveStages}
      live={!trail}
      durationMs={trail?.durationMs}
      sources={trail?.sources}
      verification={asVerification(custom?.verification)}
    />
  );
};
