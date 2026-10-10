"use client";

import { createContext, useContext, type ReactNode } from "react";

export type CoraStage = {
  sequenceNumber: number;
  nodeName: string | null;
  status: "started" | "succeeded" | "failed" | "blocked";
  // Content-free counts and routes from the backend (e.g. passages, route).
  details?: Readonly<Record<string, string | number | boolean | null>>;
};

const CoraActivityContext = createContext<readonly CoraStage[]>([]);

export function CoraActivityProvider({
  stages,
  children,
}: {
  stages: readonly CoraStage[];
  children: ReactNode;
}) {
  return (
    <CoraActivityContext.Provider value={stages}>
      {children}
    </CoraActivityContext.Provider>
  );
}

export const useCoraActivity = () => useContext(CoraActivityContext);

/** The verified answer's word-by-word reveal; `skip` shows it all at once. */
export type CoraReveal = { revealing: boolean; skip: () => void };

const CoraRevealContext = createContext<CoraReveal>({
  revealing: false,
  skip: () => {},
});

export function CoraRevealProvider({
  value,
  children,
}: {
  value: CoraReveal;
  children: ReactNode;
}) {
  return <CoraRevealContext.Provider value={value}>{children}</CoraRevealContext.Provider>;
}

export const useCoraReveal = () => useContext(CoraRevealContext);
