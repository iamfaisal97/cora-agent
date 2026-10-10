import { NextRequest } from "next/server";
import {
  backendUrl,
  forwardedAuthHeaders,
  proxyResponse,
  unavailable,
} from "@/lib/backend-proxy";

export const runtime = "nodejs";
// Vercel function limit. A governed answer takes 7-30 s (more with model retries).
export const maxDuration = 60;

export async function POST(request: NextRequest) {
  try {
    const body = await request.text();
    const response = await fetch(backendUrl("/api/v1/chat"), {
      method: "POST",
      headers: forwardedAuthHeaders(request, "application/json"),
      body,
      cache: "no-store",
      signal: request.signal,
    });
    return proxyResponse(response);
  } catch {
    return unavailable("CORA presentation API is unavailable.");
  }
}
