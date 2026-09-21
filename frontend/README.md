# CORA presentation UI

This Next.js client uses `@assistant-ui/react` primitives and the
`@assistant-ui/react-langgraph` runtime adapter. It calls only the narrow
same-origin `/api/cora/chat` proxy. The proxy forwards an OIDC Bearer token but never constructs roles,
department, tenant, authorization state, or effective retrieval scope.

The browser cannot submit roles, authorization status, department scope, or
audit identity. Local thread history is display-only and is never supplied to
Governance, Retrieval, Evidence, Writer, or Critic as factual evidence.

All visible controls map to supported behavior: thread creation, selection,
search, archive/restore/delete, message send/cancel/edit/retry/copy/export,
sidebar and mobile navigation, session/profile information, and fullscreen.
File attachments, voice input, and client-side model switching are intentionally
not exposed because the presentation API accepts text only and fixes trusted
runtime configuration on the server.

## Local development

1. Copy `.env.local.example` to `.env.local`.
2. Configure the backend's institutional `OIDC_*` settings.
3. Start FastAPI with `uv run cora-agent`.
4. Install dependencies with `npm install` and start the UI with `npm run dev`.

The browser sign-in/session adapter still requires the institution's OIDC
issuer, client ID, redirect URI, and claim mapping. Until that adapter is wired,
the chat proxy correctly returns `401` when no Bearer token is supplied.
