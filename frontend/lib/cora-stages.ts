import type { CoraStage } from "@/components/runtime/cora-activity";

/** CORA's workflow in the order a request moves through it. */
export const STAGE_ORDER = [
  "document_upload",
  "contextualizer",
  "planner",
  "governance",
  "governance_rejection",
  "retrieval",
  "evidence",
  "writer",
  "critic",
  "human_review",
  "finalizer",
] as const;

/** Stages reached only when a request is diverted; never shown as pending. */
export const DIVERSION_STAGES = new Set(["governance_rejection", "human_review"]);

/** Present tense, for the live status line and the active step. */
export const STAGE_LABELS: Record<string, string> = {
  document_upload: "Reading your PDF",
  contextualizer: "Understanding your question",
  planner: "Planning the search",
  governance: "Checking access policy",
  governance_rejection: "Applying access policy",
  retrieval: "Searching contracts",
  evidence: "Assembling evidence",
  writer: "Writing the answer",
  critic: "Verifying claims",
  human_review: "Escalating for human review",
  finalizer: "Finalizing",
};

/** Past tense, for completed steps in the reasoning trail. */
export const STAGE_DONE_LABELS: Record<string, string> = {
  document_upload: "Read your PDF",
  contextualizer: "Understood your question",
  planner: "Planned the search",
  governance: "Checked access policy",
  governance_rejection: "Access policy declined the request",
  retrieval: "Searched contracts",
  evidence: "Assembled evidence",
  writer: "Wrote the answer",
  critic: "Verified claims",
  human_review: "Escalated for human review",
  finalizer: "Finalized the answer",
};

/** The stage the run is on now: the most recent event's stage. */
export const currentStageLabel = (stages: readonly CoraStage[]): string => {
  const latest = stages.reduce<CoraStage | undefined>(
    (current, stage) =>
      stage.nodeName && (!current || stage.sequenceNumber >= current.sequenceNumber)
        ? stage
        : current,
    undefined,
  );
  return (latest?.nodeName && STAGE_LABELS[latest.nodeName]) || "Thinking";
};
