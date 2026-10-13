"use client";

import { useEffect, useSyncExternalStore, type ReactNode } from "react";
import {
  clearChatSession,
  ensureFreshSession,
  isSessionExpired,
  touchActivity,
} from "@/lib/chat-session";

const CHECK_INTERVAL_MS = 15_000;
const TOUCH_THROTTLE_MS = 5_000;

// The expiry check runs once per page load; children wait for it so a stale
// chat never flashes before being wiped.
let checked = false;
const listeners = new Set<() => void>();
const subscribe = (listener: () => void) => {
  listeners.add(listener);
  return () => listeners.delete(listener);
};
const getSnapshot = () => checked;
const getServerSnapshot = () => false;

/**
 * Keeps conversations only while the visitor is active: starts each visit
 * from a clean session, records activity, and after five idle minutes wipes
 * the stored chats and reloads so the app comes back empty.
 */
export function CoraSessionProvider({ children }: { children: ReactNode }) {
  const ready = useSyncExternalStore(subscribe, getSnapshot, getServerSnapshot);

  useEffect(() => {
    if (!checked) {
      ensureFreshSession();
      checked = true;
      listeners.forEach((listener) => listener());
    }

    let lastTouch = 0;
    const onActivity = () => {
      const now = Date.now();
      if (now - lastTouch < TOUCH_THROTTLE_MS) return;
      lastTouch = now;
      touchActivity();
    };
    const expireIfIdle = () => {
      if (!isSessionExpired()) return;
      clearChatSession();
      globalThis.location.reload();
    };
    const onVisibility = () => {
      // A tab that was hidden (or a laptop that slept) may have missed ticks.
      if (document.visibilityState === "visible") expireIfIdle();
    };

    const events: (keyof WindowEventMap)[] = ["pointerdown", "keydown", "touchstart"];
    events.forEach((name) => window.addEventListener(name, onActivity, { passive: true }));
    document.addEventListener("visibilitychange", onVisibility);
    const timer = window.setInterval(expireIfIdle, CHECK_INTERVAL_MS);

    return () => {
      events.forEach((name) => window.removeEventListener(name, onActivity));
      document.removeEventListener("visibilitychange", onVisibility);
      window.clearInterval(timer);
    };
  }, []);

  if (!ready) return null;
  return <>{children}</>;
}
