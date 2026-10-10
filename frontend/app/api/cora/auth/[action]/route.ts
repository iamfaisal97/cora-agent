import { NextRequest, NextResponse } from "next/server";

import {
  backendUrl,
  forwardedAuthHeaders,
  proxyResponse,
  unavailable,
} from "@/lib/backend-proxy";

export const runtime = "nodejs";

const actions = new Set(["csrf", "login", "register", "me", "logout"]);

const actionFrom = async (context: {
  params: Promise<{ action: string }>;
}) => (await context.params).action;

export async function GET(
  request: NextRequest,
  context: { params: Promise<{ action: string }> },
) {
  const action = await actionFrom(context);
  if (!actions.has(action) || !["csrf", "me"].includes(action)) {
    return NextResponse.json({ detail: "Not found." }, { status: 404 });
  }
  try {
    const response = await fetch(backendUrl(`/api/v1/auth/${action}`), {
      method: "GET",
      headers: forwardedAuthHeaders(request),
      cache: "no-store",
      signal: request.signal,
    });
    return proxyResponse(response);
  } catch {
    return unavailable("CORA authentication is unavailable.");
  }
}

export async function POST(
  request: NextRequest,
  context: { params: Promise<{ action: string }> },
) {
  const action = await actionFrom(context);
  if (!actions.has(action) || !["login", "register", "logout"].includes(action)) {
    return NextResponse.json({ detail: "Not found." }, { status: 404 });
  }
  try {
    const response = await fetch(backendUrl(`/api/v1/auth/${action}`), {
      method: "POST",
      headers: forwardedAuthHeaders(request, "application/json"),
      body: action === "logout" ? undefined : await request.text(),
      cache: "no-store",
      signal: request.signal,
    });
    return proxyResponse(response);
  } catch {
    return unavailable("CORA authentication is unavailable.");
  }
}
