export const csrfToken = async (): Promise<string> => {
  const response = await fetch("/api/cora/auth/csrf", {
    credentials: "include",
    cache: "no-store",
  });
  if (!response.ok) throw new Error("Authentication is unavailable.");
  const payload = (await response.json()) as { csrf_token?: unknown };
  if (typeof payload.csrf_token !== "string") {
    throw new Error("Authentication returned an invalid CSRF token.");
  }
  return payload.csrf_token;
};

export const csrfHeaders = async (): Promise<HeadersInit> => ({
  "x-csrf-token": await csrfToken(),
});
