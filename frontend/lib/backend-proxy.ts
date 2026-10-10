import { NextRequest, NextResponse } from "next/server";

const backendBaseUrl = () =>
  (process.env.CORA_API_URL ?? "http://127.0.0.1:8000").replace(/\/$/, "");

export const forwardedAuthHeaders = (
  request: NextRequest,
  contentType?: string,
): Headers => {
  const headers = new Headers();
  const cookie = request.headers.get("cookie");
  const authorization = request.headers.get("authorization");
  const csrf = request.headers.get("x-csrf-token");
  if (cookie) headers.set("cookie", cookie);
  if (authorization) headers.set("authorization", authorization);
  if (csrf) headers.set("x-csrf-token", csrf);
  if (contentType) headers.set("content-type", contentType);
  return headers;
};

export const backendUrl = (path: string) => `${backendBaseUrl()}${path}`;

export const proxyResponse = (
  response: Response,
  fallbackContentType = "application/json",
): NextResponse => {
  const headers = new Headers({
    "cache-control": response.headers.get("cache-control") ?? "no-store",
    "content-type": response.headers.get("content-type") ?? fallbackContentType,
  });
  for (const cookie of response.headers.getSetCookie()) {
    headers.append("set-cookie", cookie);
  }
  return new NextResponse(response.body, { status: response.status, headers });
};

export const unavailable = (detail = "CORA API is unavailable.") =>
  NextResponse.json({ detail }, { status: 502 });
