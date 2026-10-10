"use client";

import { useState, type FC } from "react";
import { useAuiState } from "@assistant-ui/react";
import { ChevronDownIcon, ShieldCheckIcon, ShieldAlertIcon } from "lucide-react";
import { Badge } from "@/components/assistant-ui/badge";
import {
  Collapsible,
  CollapsibleContent,
  CollapsibleTrigger,
} from "@/components/ui/collapsible";
import { cn } from "@/lib/utils";

export type CoraClaimVerdict = {
  index: number;
  text: string;
  support:
    | "supported"
    | "partially_supported"
    | "unsupported"
    | "contradicted"
    | "unverifiable";
  reason: string;
};

export type CoraVerification = {
  decision: "approve" | "revise" | "retrieve_more" | "block" | "escalate";
  verification_source: "deterministic" | "claim_verifier" | "llm_gateway";
  grounding_ok: boolean;
  citations_ok: boolean;
  policy_ok: boolean;
  leakage_ok: boolean;
  risk_level: "Low" | "Medium" | "High" | "Critical" | null;
  revision_count: number;
  evidence_document_count: number;
  claims: CoraClaimVerdict[];
};

const SUPPORTS = new Set([
  "supported",
  "partially_supported",
  "unsupported",
  "contradicted",
  "unverifiable",
]);

/** Accept only a well-formed verification object; anything else renders nothing. */
export const asVerification = (value: unknown): CoraVerification | null => {
  const v = value as Partial<CoraVerification> | null | undefined;
  if (
    !v ||
    typeof v !== "object" ||
    !["approve", "revise", "retrieve_more", "block", "escalate"].includes(v.decision ?? "") ||
    !["deterministic", "claim_verifier", "llm_gateway"].includes(v.verification_source ?? "") ||
    typeof v.grounding_ok !== "boolean" ||
    typeof v.citations_ok !== "boolean" ||
    typeof v.policy_ok !== "boolean" ||
    typeof v.leakage_ok !== "boolean" ||
    typeof v.revision_count !== "number" ||
    typeof v.evidence_document_count !== "number" ||
    !Array.isArray(v.claims) ||
    !v.claims.every(
      (c) =>
        c &&
        typeof c.index === "number" &&
        typeof c.text === "string" &&
        SUPPORTS.has(c.support) &&
        typeof c.reason === "string",
    )
  ) {
    return null;
  }
  return v as CoraVerification;
};

const SOURCE_LABEL: Record<CoraVerification["verification_source"], string> = {
  claim_verifier: "each claim checked against its cited clause",
  llm_gateway: "whole answer checked against the evidence",
  deterministic: "structural checks only",
};

const DECISION_LABEL: Record<CoraVerification["decision"], string> = {
  approve: "Approved",
  revise: "Sent back for revision",
  retrieve_more: "More evidence requested",
  block: "Blocked",
  escalate: "Escalated",
};

const SUPPORT_STYLE: Record<CoraClaimVerdict["support"], string> = {
  supported: "success",
  partially_supported: "warning",
  unverifiable: "warning",
  unsupported: "destructive",
  contradicted: "destructive",
};

const Check: FC<{ ok: boolean; label: string }> = ({ ok, label }) => (
  <Badge variant={ok ? "success" : "destructive"} size="sm">
    {label} {ok ? "✓" : "✗"}
  </Badge>
);

export const CriticVerification: FC = () => {
  // Select the stored metadata object itself (a stable reference) and derive
  // from it during render: a selector that builds a fresh object each call
  // makes the store hook re-render forever ("Maximum update depth exceeded").
  const custom = useAuiState(
    (s) => s.message.metadata?.custom as { verification?: unknown; model?: unknown } | undefined,
  );
  const verification = asVerification(custom?.verification);
  const rawModel = custom?.model as { label?: unknown; default?: unknown } | null | undefined;
  const model =
    rawModel && typeof rawModel.label === "string"
      ? { label: rawModel.label, isDefault: rawModel.default === true }
      : null;
  const [open, setOpen] = useState(false);
  if (!verification) return null;

  const approved = verification.decision === "approve";
  const supported = verification.claims.filter((c) => c.support === "supported").length;
  const Icon = approved ? ShieldCheckIcon : ShieldAlertIcon;

  return (
    <Collapsible
      open={open}
      onOpenChange={setOpen}
      data-slot="cora_critic-verification"
      className={cn(
        "mt-3 w-full rounded-lg border px-3 py-2 text-sm",
        approved ? "border-emerald-500/30" : "border-red-500/40",
      )}
    >
      <CollapsibleTrigger className="flex w-full items-center gap-2 text-left">
        <Icon className={cn("size-4 shrink-0", approved ? "text-emerald-500" : "text-red-500")} />
        <span className="font-medium">Critic verification</span>
        <span className="text-muted-foreground">
          {DECISION_LABEL[verification.decision]}
          {verification.claims.length > 0 &&
            ` · ${supported}/${verification.claims.length} claims supported`}
          {verification.revision_count > 0 &&
            ` · corrected ${verification.revision_count}× before approval`}
          {model && ` · ${model.label}`}
        </span>
        <ChevronDownIcon
          className={cn("text-muted-foreground ml-auto size-4 transition-transform", open && "rotate-180")}
        />
      </CollapsibleTrigger>
      <CollapsibleContent className="mt-2 space-y-2">
        <div className="flex flex-wrap gap-1.5">
          <Check ok={verification.grounding_ok} label="Grounding" />
          <Check ok={verification.citations_ok} label="Citations" />
          <Check ok={verification.policy_ok} label="Policy" />
          <Check ok={verification.leakage_ok} label="No leakage" />
          {verification.risk_level && (
            <Badge variant="muted" size="sm">Risk: {verification.risk_level}</Badge>
          )}
          <Badge variant="muted" size="sm">
            {verification.evidence_document_count} source document
            {verification.evidence_document_count === 1 ? "" : "s"}
          </Badge>
        </div>
        <p className="text-muted-foreground text-xs">
          Method: {SOURCE_LABEL[verification.verification_source]}.
          {model && (
            <>
              {" "}
              Answered by {model.label}
              {model.isDefault ? "" : "; verified by the default model"}.
            </>
          )}
        </p>
        {verification.claims.length > 0 && (
          <ol className="space-y-1.5">
            {verification.claims.map((claim) => (
              <li key={claim.index} className="flex gap-2">
                <Badge variant={SUPPORT_STYLE[claim.support] as never} size="sm" className="mt-0.5 shrink-0">
                  {claim.support.replace("_", " ")}
                </Badge>
                <span>
                  <span className="text-foreground/90">{claim.text}</span>
                  {claim.reason && claim.support !== "supported" && (
                    <span className="text-muted-foreground"> — {claim.reason}</span>
                  )}
                </span>
              </li>
            ))}
          </ol>
        )}
      </CollapsibleContent>
    </Collapsible>
  );
};
