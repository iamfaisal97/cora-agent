# CORA — Contract Retrieval Agent

**A governance-first, multi-agent assistant that answers questions about an institutional contract database, and shows its work.**

CORA gives people read-only, conversational access to contracts. Every answer is grounded only in retrieved contract text, cited back to its source, checked claim by claim by an independent Critic agent, and recorded in a tamper-evident audit trail before it is shown. If CORA cannot support an answer with evidence, it says so instead of guessing.

**Live demo: <https://cora-agent-omega.vercel.app>** (guest access, no sign-in needed)

![CORA chat interface: the welcome screen with the model picker open, showing GPT OSS 120B (default, also used by the Critic), Qwen3.8 27B and Gemma4 31B](docs/images/cora-chat.png)

CORA is the M1 work package of a master's thesis at the University of Oulu (supervisor: Prof. Lauri Lovén), within the FCG research programme. It contributes to the programme's objectives on **secure institutional access** (O2) and **checkable intent and evidence** (O3). The demonstration corpus is the public [CUAD](https://www.atticusprojectai.org/cuad) contract dataset.

---

## Contents

- [Features](#features)
- [How it works](#how-it-works)
- [Design guarantees](#design-guarantees)
- [Tech stack](#tech-stack)
- [Repository layout](#repository-layout)
- [Getting started](#getting-started)
- [Configuration](#configuration)
- [Choosing models](#choosing-models)
- [Testing](#testing)
- [Deployment](#deployment)
- [Observability and audit](#observability-and-audit)
- [Security notes](#security-notes)
- [Data and acknowledgements](#data-and-acknowledgements)

---

## Features

**Answering**
- Natural-language questions over **510 contracts**: 6,556 labelled clauses (41 CUAD clause categories) plus 29,787 full-text passages.
- **Hybrid retrieval**: exact structured SQL for known clause categories, semantic search with pgvector, PostgreSQL full-text ranking, and Reciprocal Rank Fusion to combine them.
- **Follow-up questions** that refer to earlier turns ("which of those requires written notice?"), resolved by a contextualizer before planning.
- **PDF upload**: attach a contract and ask about it. The PDF is parsed, chunked and embedded for that conversation only, then expires.
- **Model choice**: pick the answering model in the composer. The Critic always uses the fixed default model, so a weaker answering model never grades itself.

**Trust**
- **Numbered citations** in every answer, linked to a Sources list naming the contract and clause type, or the uploaded file and page.
- **Claim-level verification**: the Critic checks each claim against the cited evidence. A verification panel under every answer shows the decision, how many claims were supported, and which model answered.
- **Reasoning trail**: a collapsible chain-of-thought panel shows each pipeline step (planning, access-policy check, search, evidence, writing, verification) with live status, retrieval counts and the cited sources.
- **Fail-closed**: anything unsupported, unverifiable or blocked by policy gets a fixed, safe response, never a guess.

**Interface**
- Built with [assistant-ui](https://www.assistant-ui.com/): streaming status, the verified answer revealed word by word, provider logos in the model picker, conversations kept only for the current visit: they are cleared after 5 minutes of inactivity or when the tab closes, and nothing is stored between visits.
- Guest mode for public demos, or invite-only accounts with secure sessions, or institutional OIDC sign-in.

---

## How it works

Every question, whatever the selected model, goes through the same LangGraph workflow. There is no "ungoverned" chat mode.

```mermaid
flowchart LR
    Q([Question]) --> C[Contextualizer<br/><sub>resolves follow-ups</sub>]
    C --> P[Planner<br/><sub>intent, strategy,<br/>never touches data</sub>]
    P --> G{Governance<br/><sub>authorization +<br/>policy-as-code</sub>}
    G -- denied --> GR[Governance rejection<br/><sub>fixed, data-free</sub>]
    G -- allowed --> R[Retrieval<br/><sub>SQL · vector · full-text</sub>]
    R --> E[Evidence assembly<br/><sub>strict package</sub>]
    E --> W[Writer<br/><sub>typed facts +<br/>citation IDs</sub>]
    W --> K{Critic<br/><sub>claim-by-claim</sub>}
    K -- approve --> F[Finalizer<br/><sub>verifies sealed<br/>approval</sub>]
    K -- revise --> W
    K -- retrieve more --> P
    K -- escalate --> H[Human review]
    F --> A([Verified answer])
```

| Step | What it does |
|---|---|
| **Contextualizer** | Rewrites follow-up questions into self-contained ones using the browser-sent conversation history. |
| **Planner** | Classifies intent and chooses a retrieval strategy from a fixed tool registry. It never sees contract data. |
| **Governance** | Verifies authorization and derives the access scope from policy-as-code. Nothing is retrieved before this step approves the request. |
| **Retrieval** | Runs the chosen read-only tools under the governed scope: structured SQL, pgvector similarity, full-text ranking, or a fusion of them. |
| **Evidence assembly** | Packs retrieved clauses and passages into one size-capped, deduplicated evidence package. It is the *only* data the Writer may see. |
| **Writer** | Produces typed facts, each tied to exact citation IDs from the package. Application code, not the model, renders them as Markdown. |
| **Critic** | Checks authorization, policy, citations and grounding, then verifies each claim against its cited evidence. Approvals are sealed with an HMAC over everything it reviewed. |
| **Finalizer** | Re-checks the sealed approval in constant time and publishes only an unmodified, approved draft. |

The Critic can send a draft back for revision or request more retrieval, at most twice in total. Anything still unresolved is escalated to human review rather than published.

The browser receives only safe progress events (step started or finished, retrieval counts) and one final response. Prompts, drafts, raw clause text, SQL and credentials never leave the server.

---

## Design guarantees

These are architectural rules, enforced in code and covered by tests:

- **Read-only boundary.** The contract database is reached through a dedicated `SELECT`-only role, and the runtime refuses to start unless the session is genuinely read-only.
- **Governance first.** No retrieval happens before Governance has authorized the request and resolved its scope.
- **Strict evidence grounding.** The Writer sees only the assembled evidence package; claims without valid citations are rejected before the Critic sees them.
- **Every answer is verified.** Evidence-bearing or model-generated output cannot be published without a sealed Critic approval that the Finalizer re-verifies.
- **Separation of duties.** The model the user selects answers; the fixed default model verifies.
- **Auditability.** Every node records its actions and policy decisions. With durable auditing on, an answer that cannot be recorded is not given.
- **Data minimization.** Progress events carry identifiers and counts only; tracing is content-redacted by default.

---

## Tech stack

| Layer | Technology |
|---|---|
| Backend | Python 3.12+, FastAPI, Pydantic v2, asyncpg |
| Orchestration | LangGraph (`TypedDict` state, Pydantic payloads) |
| Data | PostgreSQL 16 with pgvector (1024-dimensional embeddings), full-text search |
| Models | [ConfidentialMind](https://docs.confidentialmind.com/) OpenAI-compatible gateway (chat models + embedding model) |
| Frontend | Next.js 16, React 19, assistant-ui, Tailwind CSS |
| Observability | Langfuse (OpenTelemetry), plus an authoritative encrypted audit ledger in PostgreSQL |
| Tooling | [uv](https://docs.astral.sh/uv/) for Python, npm for the frontend, pytest, Playwright for browser tests |
| Deployment | Docker Compose + Caddy on a CSC cPouta VM (backend), Vercel (frontend) |

---

## Repository layout

```
cora-agent/
├── app/
│   ├── api/              # FastAPI app and routes: chat, chat/stream (SSE), documents, models, auth
│   ├── auth/             # Guest mode, invite-only sessions with CSRF, OIDC verification
│   ├── graph/            # LangGraph workflow, state, and the agent nodes
│   │   └── nodes/        #   contextualizer, planner, governance, writer, critic, finalizer, ...
│   ├── governance/       # Policy-as-code (policies.yaml), policy engine, risk classifier
│   ├── retrieval/        # Structured SQL, semantic, full-text passages, hybrid fusion
│   ├── evidence/         # Evidence package assembly
│   ├── documents/        # PDF parsing, chunking, embedding and upload-scoped retrieval
│   ├── application/      # Application store (users, sessions, uploads, runs) + SQL migrations
│   ├── policies/         # Policy control plane (versioned, signed policy activation) + migrations
│   ├── observability/    # Langfuse tracing and the durable audit ledger (+ migrations)
│   └── core/             # Settings, LLM client, database pools, integrity (HMAC) helpers
├── frontend/             # Next.js + assistant-ui chat client (deployed to Vercel)
├── deploy/               # Dockerfile, docker-compose.yml, Caddyfile, runbook for CSC cPouta
├── scripts/              # Data loading (full texts), backfills, invite creation
├── tests/                # pytest suites, incl. safeguard tests and opt-in integration suites
│   └── e2e/              # Playwright browser checks and test reports
├── ingest.py             # Loads CUAD clause annotations and embeddings into PostgreSQL
├── main.py               # Backend entry point
└── AGENTS.md             # Detailed architecture notes, rules and implementation status
```

---

## Getting started

### Prerequisites

- **Python 3.12+** and [**uv**](https://docs.astral.sh/uv/getting-started/installation/)
- **Node.js 20+** and npm
- **PostgreSQL 16** with the **pgvector** extension
- Access to an **OpenAI-compatible model gateway** with a chat model and a 1024-dimension embedding model (CORA is developed against ConfidentialMind)
- The CUAD dataset's `master_clauses.csv` and full contract texts (see [Data](#data-and-acknowledgements))

### 1. Clone and install

```bash
git clone https://github.com/iamfaisal97/cora-agent.git
cd cora-agent
uv sync                              # backend dependencies into .venv
cd frontend && npm install && cd ..  # frontend dependencies
```

### 2. Configure

```bash
cp .env.example .env
cp frontend/.env.local.example frontend/.env.local
```

Fill in `.env`: the gateway URL and keys, database URLs, and generated secrets for the HMAC and encryption keys. `.env.example` documents every setting. The [Configuration](#configuration) section lists the ones you will touch first.

### 3. Create the databases

CORA uses separate databases and least-privilege roles, so that the agent's contract access is provably read-only:

| Database | Purpose | Runtime role |
|---|---|---|
| `cora_db` | Contracts (clauses, passages, embeddings), policy store | `cora_readonly` (SELECT only) |
| `cora_app` | Users, sessions, uploads, workflow runs | `cora_app_runtime` |
| `cora_audit` | Append-only, encrypted audit ledger | `cora_audit_writer` |

Create the roles and databases, then apply the schema migrations with a privileged account, for example:

```bash
psql -d cora_app   -f app/application/migrations/001_create_application_store.sql
psql -d cora_app   -f app/application/migrations/002_single_message_document_claims.sql
psql -d cora_app   -f app/application/migrations/003_email_style_usernames.sql
psql -d cora_audit -f app/observability/audit/migrations/001_create_audit_ledger.sql
psql -d cora_audit -f app/observability/audit/migrations/002_complete_layer9_storage.sql
psql -d cora_db    -f app/policies/migrations/001_create_policy_store.sql
```

The migrations grant table privileges to the roles named above, so create those roles first.

### 4. Load the contract data

Ingestion needs a database credential **with write access** (set `DATABASE_READONLY=false` for the run only); the running application then uses the read-only role.

```bash
uv run python ingest.py --dry-run                  # validate the CSV without writing
uv run python ingest.py --csv master_clauses.csv   # clauses + embeddings
uv run python scripts/ingest_full_text.py          # full-text passages
```

### 5. Run

```bash
uv run cora-agent            # backend on http://127.0.0.1:8000
cd frontend && npm run dev   # frontend on http://localhost:3000
```

Open <http://localhost:3000>. With `GUEST_ACCESS_ENABLED=true` you go straight to the chat. Otherwise create a one-time invite and register with it:

```bash
uv run python scripts/create_app_invite.py \
  --display-name "Jane Doe" --tenant oulu --governance-role legal
```

Try a suggestion chip, or ask: *"Give me examples of Change of Control clauses."*

---

## Configuration

All settings live in `.env` and are validated at startup; unknown keys are rejected. The most important ones:

| Setting | Purpose |
|---|---|
| `ENVIRONMENT` | `development`, `staging` or `production`. Production enforces strict rules (read-only DB, real keys, tracing, no guest mode). |
| `LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL` | The default chat model. It answers by default and is always the Critic's verifier. |
| `LLM_MODEL_LABEL`, `LLM_MODEL_PROVIDER` | How the default model appears in the picker (name and logo). |
| `LLM_MODEL_CATALOG` | JSON list of additional selectable models (see [Choosing models](#choosing-models)). |
| `LLM_TIMEOUT_SECONDS`, `LLM_CONNECT_TIMEOUT_SECONDS` | Reply budget and a short connect limit, so an unreachable gateway fails fast. |
| `EMBEDDING_BASE_URL`, `EMBEDDING_API_KEY`, `EMBEDDING_MODEL`, `EMBEDDING_DIMENSIONS` | Embedding model (1024 dimensions). |
| `DATABASE_URL`, `DATABASE_READONLY` | Contract database, read-only role. |
| `APP_DATABASE_URL`, `AUDIT_DATABASE_URL`, `POLICY_DATABASE_READ_URL` | Application, audit and policy stores. |
| `GUEST_ACCESS_ENABLED` | Skip sign-in; every visitor uses one shared Guest account. Refused in production. |
| `SESSION_AUTH_ENABLED`, `OIDC_ENABLED` | Invite-only accounts, or institutional OIDC tokens. |
| `AUDIT_PERSISTENCE_REQUIRED` | When `true`, an answer that cannot be durably audited is not returned. |
| `CRITIC_MAX_REVISIONS`, `CRITIC_ESCALATE_TO_HUMAN_REVIEW` | Correction-loop limit and escalation behaviour. |
| `LANGFUSE_TRACING_ENABLED`, `LANGFUSE_CONTENT_CAPTURE` | Tracing on/off and how much content traces contain: `full` (questions, evidence, answers; used by the demo deployment) or `redacted` (content-free; required in production mode). |
| `APP_UPLOAD_MAX_BYTES` | PDF size limit (4 MiB by default, to fit Vercel's request limit). |

The frontend needs one setting: `CORA_API_URL`, the backend's base URL.

---

## Choosing models

The default model comes from `LLM_MODEL`. Additional models are listed in `LLM_MODEL_CATALOG`. ConfidentialMind issues one API key per model, so each entry carries its own key:

```bash
LLM_MODEL_CATALOG='[
  {"id": "Qwen3.8-27B", "label": "Qwen3.8 27B", "provider": "alibaba", "api_key": "cm_api_..."},
  {"id": "gemma-model-id", "label": "Gemma4 31B", "provider": "google", "api_key": "cm_api_...",
   "structured_output": "json_object"}
]'
```

- `provider` selects the logo in the picker (`openai`, `google`, `alibaba`/`qwen`, `anthropic`; others show a monogram).
- `structured_output: "json_object"` is for models that loop under strict JSON-schema enforcement; CORA then describes the schema in the prompt and validates the reply itself.
- `extra_body` passes per-model request options, for example disabling a thinking model's hidden reasoning.

`GET /api/v1/models` lists the selectable models (labels and providers only, never keys). Requests naming an unknown model are rejected with `422`. Whatever model answers, the **Critic always uses the default model**.

---

## Testing

```bash
uv run pytest -q                                  # backend: 762 passed, 11 skipped
cd frontend && npm run typecheck && npm run lint  # frontend static checks
cd frontend && npm run build                      # production build
```

The 11 skipped tests are **opt-in integration suites** that need live services. Enable them with environment flags:

| Flag | Suite |
|---|---|
| `RUN_POSTGRES_INTEGRATION=1` | Live contract database: read-only role, pgvector, governed retrieval |
| `RUN_APPLICATION_POSTGRES_INTEGRATION=1` | Application store migrations and privileges |
| `RUN_AUDIT_POSTGRES_INTEGRATION=1` | Audit ledger constraints and triggers |
| `RUN_POLICY_POSTGRES_INTEGRATION=1` | Policy store |
| `RUN_EMBEDDING_HYBRID_INTEGRATION=1` | Live embeddings + hybrid retrieval |
| `RUN_DOCUMENT_RETRIEVAL_INTEGRATION=1` | Uploaded-PDF retrieval |
| `RUN_LLM_INTEGRATION=1` | Live model gateway (Writer, Critic) |
| `RUN_LANGFUSE_INTEGRATION=1` | Live Langfuse project |

Safeguard tests, which check that unauthorized or malformed requests are rejected and that nothing unverified is published, are part of the default suite.

**Browser end-to-end checks** live in [`tests/e2e/`](tests/e2e/README.md). They drive the real stack in headless Chromium and cover model selection, streaming, the reasoning trail, PDF upload and cancellation. Each run makes real model calls, so they are not collected by pytest:

```bash
uv run --with playwright,reportlab python tests/e2e/e2e_all.py
```

---

## Deployment

The reference deployment splits the system in two:

```
Browser ──HTTPS──▶ Vercel (Next.js frontend + /api/cora/* proxy)
                        │  CORA_API_URL
                        ▼
              CSC cPouta VM ──▶ Caddy (HTTPS) ─▶ FastAPI backend ─▶ PostgreSQL + pgvector
                                                        │
                                                        ▼
                                              Model gateway (ConfidentialMind)
```

- **Backend**: Docker Compose on a CSC cPouta VM. Caddy provides automatic HTTPS; PostgreSQL with pgvector runs alongside.
- **Frontend**: Vercel, with `frontend/` as the root directory and `CORA_API_URL` pointing at the backend. Pushes to `main` redeploy automatically.

[`deploy/README.md`](deploy/README.md) is the step-by-step runbook: creating the VM, dumping and restoring databases, generating server-side keys, and day-to-day operations.

**Note for University of Oulu deployments:** the lehmus-ai ConfidentialMind gateway accepts connections only from university networks. A VM outside it (for example on CSC cPouta) needs its public IP allow-listed by the gateway administrators before CORA can answer.

---

## Observability and audit

CORA keeps two complementary records:

- **Langfuse traces** (operational): one trace per question, with spans for each node, model call and retrieval, plus quality scores (grounding, citation validity, policy compliance). The demo deployment records full content (`LANGFUSE_CONTENT_CAPTURE=full`) so each step can be inspected; `redacted` keeps traces content-free and is enforced in production mode. Traces are for operators and are never shown in the chat.
- **Audit ledger** (authoritative): an append-only PostgreSQL ledger. Each event is HMAC-chained to the previous one; sensitive artefacts (evidence, drafts, verdicts) are encrypted with AES-256-GCM; signed chain-head anchors are written outside the database, so modified, missing, reordered or deleted events are detectable. Human-review requests and decisions are recorded in the same ledger.

---

## Security notes

- Secrets live only in `.env`, `deploy/backend.env` and `deploy/.env`, all of which are git-ignored. Never commit them.
- Production mode refuses insecure configurations: guest access, writable database sessions, default keys, missing tracing.
- **Guest mode is public.** Anyone with the URL can ask questions using your gateway quota and upload PDFs. Use it for demos only, and switch it off (`GUEST_ACCESS_ENABLED=false`) to require sign-in.
- The backend's API URL is reachable directly, including the interactive docs at `/docs`.
- Uploaded PDFs are parsed into text chunks; the original bytes are not stored, and uploads expire.

---

## Data and acknowledgements

- **Contract data**: [CUAD — Contract Understanding Atticus Dataset](https://www.atticusprojectai.org/cuad) (Hendrycks et al., 2021), 510 commercial contracts with expert clause annotations, released under CC BY 4.0. The dataset files are not included in this repository; download them from the Atticus Project.
- **Models**: served through the University of Oulu's ConfidentialMind (lehmus-ai) platform.
- **UI components**: [assistant-ui](https://www.assistant-ui.com/) and Vercel's [AI Elements](https://ai-sdk.dev/elements).
- **Compute**: [CSC — IT Center for Science](https://www.csc.fi/), cPouta cloud.

**Author:** Faisal Khan, University of Oulu · **Supervisor:** Prof. Lauri Lovén

For detailed architecture notes, rules and implementation status, see [`AGENTS.md`](AGENTS.md) and [`docs/architecture.md`](docs/architecture.md).

## License

CORA is released under the [MIT License](LICENSE). The CUAD dataset it is demonstrated on keeps its own CC BY 4.0 licence.
