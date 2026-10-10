"use client";

import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useState,
  type ReactNode,
} from "react";

export type CoraModelOption = {
  id: string;
  label: string;
  provider?: string | null;
  default: boolean;
};

type ModelContextValue = {
  models: readonly CoraModelOption[];
  selectedId: string | null; // null until the list has loaded
  setSelectedId: (id: string) => void;
};

const STORAGE_KEY = "cora-ui:model";

const CoraModelContext = createContext<ModelContextValue>({
  models: [],
  selectedId: null,
  setSelectedId: () => {},
});

const isOption = (value: unknown): value is CoraModelOption => {
  const v = value as Partial<CoraModelOption> | null;
  return (
    !!v &&
    typeof v === "object" &&
    typeof v.id === "string" &&
    typeof v.label === "string" &&
    typeof v.default === "boolean" &&
    (v.provider === undefined || v.provider === null || typeof v.provider === "string")
  );
};

/** Loads the server's model list and keeps the user's choice in this browser. */
export function CoraModelProvider({ children }: { children: ReactNode }) {
  const [models, setModels] = useState<readonly CoraModelOption[]>([]);
  const [selectedId, setSelected] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    void fetch("/api/cora/models", { credentials: "include", cache: "no-store" })
      .then(async (response) => (response.ok ? response.json() : []))
      .then((list: unknown) => {
        if (!active || !Array.isArray(list)) return;
        const options = list.filter(isOption);
        if (options.length === 0) return;
        setModels(options);
        const remembered = globalThis.localStorage?.getItem(STORAGE_KEY);
        const fallback = options.find((m) => m.default) ?? options[0]!;
        setSelected(options.some((m) => m.id === remembered) ? remembered! : fallback.id);
      })
      .catch(() => {});
    return () => {
      active = false;
    };
  }, []);

  const setSelectedId = useCallback(
    (id: string) => {
      if (!models.some((m) => m.id === id)) return;
      setSelected(id);
      try {
        globalThis.localStorage?.setItem(STORAGE_KEY, id);
      } catch {
        /* per-browser convenience only */
      }
    },
    [models],
  );

  const value = useMemo(
    () => ({ models, selectedId, setSelectedId }),
    [models, selectedId, setSelectedId],
  );
  return <CoraModelContext.Provider value={value}>{children}</CoraModelContext.Provider>;
}

export const useCoraModel = () => useContext(CoraModelContext);
