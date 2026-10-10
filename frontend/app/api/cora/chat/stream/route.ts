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
    const response = await fetch(
      backendUrl("/api/v1/chat/stream"),
      {
        method: "POST",
        headers: forwardedAuthHeaders(request, "application/json"),
        body: await request.text(),
        cache: "no-store",
        signal: request.signal,
      },
    );
    return proxyResponse(response, "text/event-stream");
  } catch {
    return unavailable("CORA presentation API is unavailable.");
  }
}
