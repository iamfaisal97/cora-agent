import { NextRequest, NextResponse } from "next/server";

export const runtime = "nodejs";

export async function POST(request: NextRequest) {
  const backendUrl = process.env.CORA_API_URL ?? "http://127.0.0.1:8000";
  const authorization = request.headers.get("authorization");
  if (!authorization?.toLowerCase().startsWith("bearer ")) {
    return NextResponse.json(
      { detail: "Institutional authentication is required." },
      { status: 401 },
    );
  }

  try {
    const body = await request.text();
    const response = await fetch(`${backendUrl.replace(/\/$/, "")}/api/v1/chat`, {
      method: "POST",
      headers: {
        "content-type": "application/json",
        authorization,
      },
      body,
      cache: "no-store",
      signal: request.signal,
    });
    return new NextResponse(response.body, {
      status: response.status,
      headers: { "content-type": response.headers.get("content-type") ?? "application/json" },
    });
  } catch {
    return NextResponse.json(
      { detail: "CORA presentation API is unavailable." },
      { status: 502 },
    );
  }
}
