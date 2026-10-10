import { NextRequest } from "next/server";

import {
  backendUrl,
  forwardedAuthHeaders,
  proxyResponse,
  unavailable,
} from "@/lib/backend-proxy";

export const runtime = "nodejs";

// The selectable chat models (ids and labels only; keys stay on the backend).
export async function GET(request: NextRequest) {
  try {
    const response = await fetch(backendUrl("/api/v1/models"), {
      method: "GET",
      headers: forwardedAuthHeaders(request),
      cache: "no-store",
      signal: request.signal,
    });
    return proxyResponse(response);
  } catch {
    return unavailable("CORA model list is unavailable.");
  }
}
