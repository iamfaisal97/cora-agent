/**
 * Ephemeral chat session.
 *
 * Conversations live in sessionStorage (gone when the tab or browser closes)
 * and expire after IDLE_TIMEOUT_MS without user activity. Nothing about a
 * conversation is kept across visits; the server keeps only its encrypted
 * audit ledger, which is never shown in the UI.
 */

export const SESSION_PREFIX = "cora-ui:";
export const IDLE_TIMEOUT_MS = 5 * 60 * 1000;
const ACTIVITY_KEY = `${SESSION_PREFIX}last-activity`;

const session = (): Storage | null => {
  try {
    return globalThis.sessionStorage ?? null;
  } catch {
    return null; // storage blocked (private mode, disabled site data)
  }
};

/** Synchronous accessors; every call is tolerant of blocked storage. */
export const sessionStore = {
  getItem(key: string): string | null {
    try {
      return session()?.getItem(key) ?? null;
    } catch {
      return null;
    }
  },
  setItem(key: string, value: string): void {
    try {
      session()?.setItem(key, value);
    } catch {
      /* quota or blocked storage: the chat simply is not remembered */
    }
  },
  removeItem(key: string): void {
    try {
      session()?.removeItem(key);
    } catch {
      /* nothing to remove */
    }
  },
};

export const touchActivity = (): void => {
  sessionStore.setItem(ACTIVITY_KEY, String(Date.now()));
};

export const lastActivity = (): number | null => {
  const raw = sessionStore.getItem(ACTIVITY_KEY);
  const value = raw === null ? NaN : Number(raw);
  return Number.isFinite(value) ? value : null;
};

export const isSessionExpired = (now = Date.now()): boolean => {
  const last = lastActivity();
  return last === null || now - last > IDLE_TIMEOUT_MS;
};

const removeByPrefix = (storage: Storage | null, keep: (key: string) => boolean) => {
  if (!storage) return;
  try {
    const keys: string[] = [];
    for (let i = 0; i < storage.length; i += 1) {
      const key = storage.key(i);
      if (key && key.startsWith(SESSION_PREFIX) && !keep(key)) keys.push(key);
    }
    keys.forEach((key) => storage.removeItem(key));
  } catch {
    /* blocked storage */
  }
};

/** Forget every conversation, upload reference and the model choice. */
export const clearChatSession = (): void => {
  removeByPrefix(session(), () => false);
  // Chats saved by earlier versions in localStorage must not resurface.
  try {
    removeByPrefix(globalThis.localStorage ?? null, () => false);
  } catch {
    /* blocked storage */
  }
};

/**
 * Run once at start-up: wipe anything left from an expired session and start
 * the activity clock for this one. Returns true when a wipe happened.
 */
export const ensureFreshSession = (): boolean => {
  const expired = isSessionExpired();
  if (expired) clearChatSession();
  touchActivity();
  return expired;
};
