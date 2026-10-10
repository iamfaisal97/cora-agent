"use client";

import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useState,
  type FormEvent,
  type ReactNode,
} from "react";

import { csrfHeaders } from "@/lib/csrf";

export type CoraSessionUser = {
  user_id: string;
  username: string;
  display_name: string;
};

// The server-defined shared account used when sign-in is switched off
// (GUEST_ACCESS_ENABLED). It has no session to sign out of.
export const GUEST_USERNAME = "guest@cora.local";
export const isGuestUser = (user: CoraSessionUser): boolean =>
  user.username === GUEST_USERNAME;

type AuthContextValue = {
  user: CoraSessionUser;
  isGuest: boolean;
  logout: () => Promise<void>;
};

const AuthContext = createContext<AuthContextValue | null>(null);

export const useCoraAuth = (): AuthContextValue => {
  const value = useContext(AuthContext);
  if (!value) throw new Error("CORA authentication context is unavailable.");
  return value;
};

const readUser = async (response: Response): Promise<CoraSessionUser> => {
  if (!response.ok) throw new Error("Authentication failed.");
  const value = (await response.json()) as Partial<CoraSessionUser>;
  if (
    typeof value.user_id !== "string" ||
    typeof value.username !== "string" ||
    typeof value.display_name !== "string"
  ) {
    throw new Error("Authentication returned an invalid user.");
  }
  return value as CoraSessionUser;
};

export function CoraAuthBoundary({ children }: { children: ReactNode }) {
  const [user, setUser] = useState<CoraSessionUser | null>(null);
  const [loading, setLoading] = useState(true);
  const [mode, setMode] = useState<"login" | "register">("login");
  const [error, setError] = useState<string | null>(null);
  const [submitting, setSubmitting] = useState(false);

  useEffect(() => {
    let active = true;
    void fetch("/api/cora/auth/me", { credentials: "include", cache: "no-store" })
      .then(async (response) => {
        if (response.status === 401) return null;
        return readUser(response);
      })
      .then((current) => {
        if (active) setUser(current);
      })
      .catch(() => {
        if (active) setError("CORA authentication is temporarily unavailable.");
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, []);

  const submit = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    setSubmitting(true);
    setError(null);
    const data = new FormData(event.currentTarget);
    const payload: Record<string, string> = {
      username: String(data.get("username") ?? ""),
      password: String(data.get("password") ?? ""),
    };
    if (mode === "register") {
      payload.invite_token = String(data.get("invite_token") ?? "");
      const displayName = String(data.get("display_name") ?? "").trim();
      if (displayName) payload.display_name = displayName;
    }
    try {
      const response = await fetch(`/api/cora/auth/${mode}`, {
        method: "POST",
        credentials: "include",
        headers: {
          "content-type": "application/json",
          ...(await csrfHeaders()),
        },
        body: JSON.stringify(payload),
      });
      setUser(await readUser(response));
    } catch {
      setError(
        mode === "login"
          ? "The username or password was not accepted."
          : "Registration could not be completed with that invitation.",
      );
    } finally {
      setSubmitting(false);
    }
  };

  const logout = useCallback(async () => {
    const response = await fetch("/api/cora/auth/logout", {
      method: "POST",
      credentials: "include",
      headers: await csrfHeaders(),
    });
    if (!response.ok) throw new Error("Logout failed.");
    setUser(null);
  }, []);

  if (loading) {
    return (
      <main className="bg-background text-foreground flex h-dvh items-center justify-center">
        <p className="text-muted-foreground text-sm">Opening CORA…</p>
      </main>
    );
  }

  if (!user) {
    return (
      <main className="bg-background text-foreground flex min-h-dvh items-center justify-center p-6">
        <section className="border-border bg-card w-full max-w-sm rounded-2xl border p-7 shadow-2xl">
          <p className="text-primary text-xs font-semibold tracking-[0.2em]">CORA</p>
          <h1 className="mt-3 text-2xl font-semibold">
            {mode === "login" ? "Sign in" : "Redeem invitation"}
          </h1>
          <p className="text-muted-foreground mt-2 text-sm">
            Access governed, evidence-grounded contract intelligence.
          </p>
          <form className="mt-6 grid gap-4" onSubmit={submit}>
            {mode === "register" && (
              <>
                <label className="grid gap-1.5 text-sm">
                  Invitation token
                  <input className="border-input bg-background rounded-lg border px-3 py-2" name="invite_token" required minLength={32} autoComplete="off" />
                </label>
                <label className="grid gap-1.5 text-sm">
                  Display name
                  <input className="border-input bg-background rounded-lg border px-3 py-2" name="display_name" maxLength={200} autoComplete="name" />
                </label>
              </>
            )}
            <label className="grid gap-1.5 text-sm">
              Username or email
              <input className="border-input bg-background rounded-lg border px-3 py-2" name="username" required minLength={3} maxLength={254} autoComplete="username" />
            </label>
            <label className="grid gap-1.5 text-sm">
              Password
              <input className="border-input bg-background rounded-lg border px-3 py-2" name="password" type="password" required minLength={mode === "register" ? 12 : 1} autoComplete={mode === "login" ? "current-password" : "new-password"} />
            </label>
            {error && <p role="alert" className="text-destructive text-sm">{error}</p>}
            <button className="bg-primary text-primary-foreground rounded-lg px-4 py-2.5 text-sm font-medium disabled:opacity-50" disabled={submitting}>
              {submitting ? "Please wait…" : mode === "login" ? "Sign in" : "Create account"}
            </button>
          </form>
          <button
            type="button"
            className="text-muted-foreground hover:text-foreground mt-5 w-full text-sm"
            onClick={() => {
              setMode(mode === "login" ? "register" : "login");
              setError(null);
            }}
          >
            {mode === "login" ? "Have an invitation? Create an account" : "Already registered? Sign in"}
          </button>
        </section>
      </main>
    );
  }

  return (
    <AuthContext.Provider value={{ user, isGuest: isGuestUser(user), logout }}>
      {children}
    </AuthContext.Provider>
  );
}
