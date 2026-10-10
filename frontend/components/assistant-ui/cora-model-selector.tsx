"use client";

import { type FC } from "react";
import {
  ModelSelectorRoot,
  ModelSelectorTrigger,
  ModelSelectorContent,
} from "@/components/assistant-ui/elements/model-selector";
import { useCoraModel } from "@/components/runtime/cora-model";
import { ClaudeLogo, GoogleLogo, OpenAILogo, QwenLogo } from "@/components/assistant-ui/logos";

/** Vendor mark for the picker; vendors without a shipped logo get a monogram. */
const providerIcon = (provider: string | null | undefined, label: string) => {
  switch (provider) {
    case "openai":
      return <OpenAILogo className="size-4" />;
    case "google":
      return <GoogleLogo className="size-4" />;
    case "anthropic":
      return <ClaudeLogo className="size-4" />;
    case "alibaba":
    case "qwen":
      return <QwenLogo className="size-4" />;
    default:
      return (
        <span
          aria-hidden="true"
          className="bg-muted text-muted-foreground flex size-4 items-center justify-center rounded-full text-[10px] font-semibold"
        >
          {label.charAt(0).toUpperCase()}
        </span>
      );
  }
};

/** The composer's model picker; fed by the server's catalogue, default first. */
export const CoraModelSelector: FC = () => {
  const { models, selectedId, setSelectedId } = useCoraModel();
  // A single model needs no picker; the default is simply used.
  if (models.length < 2 || !selectedId) return null;
  const options = models.map((m) => ({
    id: m.id,
    name: m.label,
    icon: providerIcon(m.provider, m.label),
    description: m.default ? "Default · also used by the Critic" : undefined,
  }));
  return (
    <ModelSelectorRoot models={options} value={selectedId} onValueChange={setSelectedId}>
      <ModelSelectorTrigger variant="ghost" size="sm" aria-label="Choose the answering model" />
      <ModelSelectorContent />
    </ModelSelectorRoot>
  );
};
