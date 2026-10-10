import { NextRequest } from "next/server";
import {
  backendUrl,
  forwardedAuthHeaders,
  proxyResponse,
  unavailable,
} from "@/lib/backend-proxy";

export const runtime = "nodejs";
// Vercel function limit. Uploads are parsed, chunked and embedded before responding.
export const maxDuration = 60;

export async function POST(request: NextRequest) {
  try {
    const response = await fetch(
      backendUrl("/api/v1/documents"),
      {
        method: "POST",
        headers: forwardedAuthHeaders(request),
        body: await request.formData(),
        cache: "no-store",
        signal: request.signal,
      },
    );
    return proxyResponse(response);
  } catch {
    return unavailable("CORA document service is unavailable.");
  }
}
