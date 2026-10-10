# CORA presentation UI

This Next.js client uses `@assistant-ui/react` primitives and the
`@assistant-ui/react-langgraph` runtime adapter. It calls only the narrow
same-origin `/api/cora/auth/*`, `/api/cora/documents`, and
`/api/cora/chat/stream` proxies. The proxies forward an opaque session cookie,
signed CSRF proof, or optional OIDC Bearer token, but never construct roles,
department, tenant, authorization state, or effective retrieval scope.

The browser cannot submit roles, authorization status, department scope, or
audit identity. Local thread history is display-only and is never supplied to
Governance, Retrieval, Evidence, Writer, or Critic as factual evidence.

All visible controls map to supported behavior: thread creation, selection,
search, archive/restore/delete, message send/cancel/edit/retry/copy/export,
sidebar and mobile navigation, session/profile information, and fullscreen.
Every message uses the contract question-answer workflow. A single PDF can be
attached to a thread; it is uploaded, indexed, and retained as that thread's
bounded document context until it expires or becomes unavailable. Plain
questions search the institutional contract database, while questions in a
thread with an active upload can use both the upload and governed contract
records. The UI does not expose a mode selector, raw evidence, retrieval
statistics, trace identifiers, or Langfuse links in chat messages.
Operational traces are still sent privately to Langfuse for the operator.
Voice input and client-side model switching remain intentionally unavailable.

## Local development

1. Copy `.env.local.example` to `.env.local`.
2. Configure the backend's `APP_DATABASE_*` and `SESSION_*` settings.
3. Create an invite with `uv run python scripts/create_app_invite.py --display-name "Your Name" --department Legal --tenant institution --governance-role legal`.
4. Start FastAPI with `uv run cora-agent`.
5. Install dependencies with `npm install` and start the UI with `npm run dev`.

Validation commands are `npm run lint`, `npm run typecheck`, and
`npm run build`.

Account creation is invite-only. Session cookies are opaque, HttpOnly, host-only,
and protected by signed double-submit CSRF tokens. Governance roles, department,
and tenant are loaded only from the server-side application user record.
