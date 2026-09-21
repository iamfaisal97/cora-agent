# AGENTS.md - CORA Agent (Contract DB Agent - M1)

## Overview
A secure, governance-aware multi-agent platform providing agentic, read-only access to institutional contract databases via a conversational interface.

## Tech Stack
- Backend Framework: Python 3.12+, FastAPI
- Environment & Package Manager: uv
- Orchestration: LangGraph (Multi-agent workflow routing)
- Database & Search: PostgreSQL with pgvector (Structured + Semantic hybrid retrieval)
- Memory: Mem0 (planned session continuity layer)
- Observability: Langfuse over OpenTelemetry plus a durable authoritative audit ledger
- Data Validation: Pydantic

## Project Structure
- `app/api/` - Presentation API boundary (typed FastAPI chat endpoint and server-minted development principal)
- `frontend/` - Layer 1 Next.js presentation client (`@assistant-ui/react` + `@assistant-ui/react-langgraph`)
- `app/auth/` - Authentication & Access Layer (OIDC discovery/JWKS validation and trusted-principal construction)
- `app/graph/` - Multi-agent workflows (Planner through Critic, terminal routing, and bounded correction loops implemented)
- `app/governance/` - Governance Enforcement Layer (Policy-as-code, risk classification)
- `app/retrieval/` - Retrieval & Tool Layer (Structured SQL, semantic search, read-only tools)
- `app/evidence/` - Evidence Assembly Layer (Grounding packaging)
- `app/observability/` - Audit & Observability Layer (Langfuse tracing plus authoritative durable audit services)
- `app/memory/` - Planned Memory Layer (conversational context; not implemented yet)
- `app/core/` - Application core (configuration, DB pooling, domain types, evidence policy, LLM client, and deterministic artifact integrity)
- `tests/` - Unit, integration, and safeguard evaluation tests

## Commands
- Setup Env: `uv venv`
- Activate Env: `source .venv/bin/activate`
- Install Dependencies: `uv pip install -r requirements.txt`
- Run API: `uv run python main.py` (requires configured institutional OIDC for protected routes)
- Run UI: `cd frontend && npm install && npm run dev`
- Run Tests: `uv run pytest`
- Format/Lint: `uv run black app/ && uv run flake8 app/`

## Architecture Rules
- **Read-Only Boundary:** The agent must NEVER perform write operations (INSERT/UPDATE/DELETE) on institutional data.
- **Governance First:** No retrieval occurs before the Governance Layer verifies RBAC and policy-as-code constraints.
- **Strict Evidence Grounding:** The Writer Agent can ONLY generate responses based on the strict data package provided by the Evidence Assembly Layer.
- **Output Verification Boundary:** Every evidence-bearing or LLM-generated response must pass through the Critic. A fixed Governance denial may terminate directly only when it contains no institutional data or model-generated content and records the rejection in the audit trace.
- **State Management:** Use the Hybrid State Model (`TypedDict` for the LangGraph state container, `Pydantic` for data payloads).
- **Auditability:** Every node must append actions and policy decisions to the `audit_trace` array in the LangGraph state.

## Current Implementation Status (14 September 2026)

**Current checkpoint:** Layers 1 and 3–9 are implemented and safeguard-tested. The static demo principal and deterministic Writer presentation fallback have been removed. Layer 2's provider-neutral backend trust boundary is now implemented: strict OIDC discovery/JWKS verification creates a minimized tenant-bound identity only after issuer, audience, asymmetric signature, time, MFA, role, and department checks pass. Provider-specific browser login/session handling and protected administrative endpoints remain before Layer 2 is complete. The architecture's policy-PDF control-plane bridge is implemented, and Layer 9 combines privacy-preserving Langfuse telemetry with a separate authoritative audit system of record. Layer 10 remains deferred.

### Completed and Verified
- **Layer 1 presentation UI:** `frontend/` provides a polished neutral-dark CORA chat shell based on assistant-ui, with a framed two-pane layout, searchable thread sidebar, reversible archive/restore controls, profile and governed-session information panels, rotating welcome titles, immediately visible contract prompt suggestions, responsive sidebar navigation, fullscreen support, a governed single-model status indicator, and browser-local presentation history. Empty or malformed local thread storage resolves to a deterministic empty state rather than persistent loading placeholders. Every visible control maps to a supported action; unsupported text-API capabilities such as attachments, voice input, quote forwarding, slash commands, and client-side model switching are not exposed. The custom `useLangGraphRuntime` adapter sends only the latest user query to the same-origin Next.js proxy and renders only the publication-safe terminal response returned by CORA; it does not expose graph drafts, evidence text, access scope, credentials, or direct backend URLs. Development access through the documented LAN address is explicitly allowed by Next.js so React hydrates correctly; runtime scopes use the current assistant-ui property API, and standards-compliant browser thread UUIDs are generated with `crypto.getRandomValues()` so local HTTP demos satisfy the FastAPI contract.
- **Layer 1 API boundary:** `app/api/` provides strict Pydantic request/response contracts and a minimal `/api/v1/chat` endpoint that invokes only canonical `invoke_workflow()`. The browser cannot supply authorization, roles, departments, tenant, access scope, or audit principals. The static presentation token and server-configured demo user have been removed; the route now depends exclusively on Layer 2 identity verification. Responses are minimized to the approved final message, pseudonymous trace correlation, policy/retrieval outcomes, counts, and citation references without clause text; denied, blocked, insufficient-evidence, and human-review outcomes suppress all citation metadata and retrieved-record counts.
- **Layer 2 backend trust boundary:** `app/auth/` implements strict provider-neutral OIDC Bearer-token verification using discovery and bounded JWKS caching. It rejects untrusted algorithms, missing or ambiguous keys, issuer/audience/time failures, unauthorized `azp`, wrong tenants, malformed role/department claims, and tokens without configured MFA assurance. Only a verified immutable `AuthenticatedPrincipal` may produce `UserContext(is_authorized=True, access_scope=None)`; Governance remains the sole effective-scope authority. Identity-provider outages return a generic fail-closed `503`, while invalid credentials return a generic `401` without token or claim disclosure.
- **Core integrity boundary:** `app/core/integrity.py` keeps ordinary SHA-256 content digests separate from versioned HMAC-SHA-256 review seals. Critic review MACs bind the exact governed inputs, evidence, Writer metadata, draft, and key identifier; Finalizer rejects stale state, untrusted key IDs, wrong-key MACs, and legacy/unsealed approvals using constant-time comparison.
- **Core database boundary:** `app/core/database.py` provides a lazy asyncpg pool, disables writable sessions, verifies `default_transaction_read_only` and `transaction_read_only`, rejects roles holding any table mutation privilege, and then registers pgvector and JSONB codecs. Runtime retrieval requires both `DATABASE_READONLY=true` and a genuinely SELECT-only PostgreSQL role.
- **Shared gateway resilience:** `app/core/gateway.py` applies one bounded exponential-backoff policy to Planner, Writer, Critic, and embedding calls. Only connection failures, timeouts, rate limits, and HTTP 5xx responses retry; ordinary 4xx, validation errors, malformed responses, and cancellation do not. OpenAI SDK retries are disabled so configured attempt limits are authoritative.
- **Layer 9 Phase 1 — Langfuse tracing:** `app/observability/tracing.py` creates one deterministic root agent trace per canonical workflow invocation and nests LangGraph nodes, routes, chat generations, query embeddings, governed tools, retrievers, evidence assembly, Writer validation, Critic evaluation, publication integrity checks, and human-review events beneath it. `app/observability/models.py` strictly allowlists exported fields, while `app/retrieval/telemetry.py` records governed filter flags, counts, and HMAC-protected record correlations. Trace correlation uses domain-separated HMAC application, user, session, record, query, and artifact identifiers; export-time OpenTelemetry masking removes raw graph state, identities, contract data, prompts, completions, vectors, SQL, HTTP bodies/headers, credentials, exception text, and tool payloads. Only operational outcomes, model/token/cost/latency data, retry outcomes, counts, policy flags, routing decisions, and keyed identifiers are exported.
- **Layer 9 quality telemetry:** Langfuse receives deterministic trace-level scores for Governance compliance, citation validity, grounding, policy compliance, leakage protection, evidence coverage, and publication approval. Production requires `LANGFUSE_SAMPLE_RATE=1.0`; tracing setup, update, flush, shutdown, or export failure cannot change graph state or terminal publication behavior, and direct node calls do not create disconnected orphan traces.
- **Layer 9 authoritative audit:** `app/observability/audit/` defines frozen, versioned event, artifact, anchor, review, checkpoint, and export contracts. Per-trace events use domain-separated HMAC-SHA-256 linkage, serialized sequence allocation, logical-delivery idempotency, and pseudonymous actor/record references. Sensitive evidence, drafts, verdicts, responses, review decisions, bundles, and checkpoints are stored as AES-256-GCM ciphertext with authenticated metadata and content digests.
- **Layer 9 workflow and integrity boundary:** When `AUDIT_PERSISTENCE_REQUIRED=true`, canonical workflow execution durably records each node delta and route before continuation, records and anchors terminal or interrupted outcomes, and never returns a response after a persistence or anchor failure. Signed chain-head manifests are written to an independently managed mount; audit query, export, and recovery require the external anchor to authenticate and exactly match its database copy, detecting modified, missing, reordered, or tail-deleted events.
- **Layer 9 storage and operations:** The two SQL migrations create the append-only ledger plus encrypted artifacts, anchors, review queue, checkpoint leases, and export records. Triggers prevent historical mutation and constrain review/checkpoint transitions. Production requires a separate TLS-protected database identity, distinct production keys and key IDs, independent anchor/archive locations, and indefinite no-delete retention. Authorized services implement verified reads, encrypted bundle export outside retrieval, encrypted archival, and restored-trace/artifact verification.
- **Layer 9 durable review and resumption:** Human-review requests, assignments, and encrypted reviewer decisions are durable and audited. Approval only authorizes a fresh rerun. Resumption revalidates the user, discards old effective scope/evidence/output, obtains an exclusive expiring lease, returns through Planner and Governance, releases known failed attempts, supports expired-lease crash recovery, and consumes the checkpoint only after the replacement workflow succeeds.
- **Canonical trace boundary:** External callers must use `app.graph.workflow.invoke_workflow()` rather than calling `compiled_graph.ainvoke()` directly. Tracing is non-authoritative and never changes graph state, Governance decisions, evidence, Critic approval, or terminal publication behavior; a tracing outage cannot widen access or publish a response.
- **Layer 3 — Planner:** `app/graph/nodes/planner.py` validates raw query, user, Critic-feedback, and risk payloads before use; parses intent; selects retrieval strategy through the immutable registry; proposes business constraints; and always emits immutable `PlanningMetadata` plus an audit record. Failed or malformed planning clears stale downstream artifacts and routes directly to deterministic rejection without entering Governance or Retrieval. It never accesses institutional data.
- **Layer 4 — Governance:** `app/governance/policy_engine.py` derives effective access scope from roles and policy only for authorized requests. Unauthorized requests short-circuit before policy resolution, clear forged/pre-populated scopes and effective departments, and emit a non-compliant audited result. Authorized requests ignore caller-populated access scopes, narrow departments, apply sensitivity ceilings, and fail closed for critical out-of-scope requests.
- **Explicit unrestricted-scope handoff:** Governance preserves explicit department filters for unrestricted roles and mints `departments=["*"]` when no department was requested. Retrieval therefore receives a valid, explicit governed scope instead of rejecting authorized unrestricted-role requests during pre-dispatch validation.
- **Deterministic retrieval precision:** Planner aliases map common wording to exact CUAD clause categories and route recognized categories through governed structured SQL, avoiding an unnecessary embedding-gateway dependency; genuinely semantic questions retain semantic retrieval and mixed date/text questions retain hybrid retrieval. Retrieval supplies at most ten ranked clauses and Writer is instructed to produce a concise answer from no more than five relevant evidence items, with a 2,400-token structured-output ceiling. Critic verification has a concise 1,600-token structured-output ceiling compatible with the configured gateway.
- **Strict Writer failure boundary:** Uncited or malformed model output is rejected before Critic approval. Gateway, timeout, parsing, or validation failure produces only the fixed fail-closed response; no presentation-only evidence renderer can convert a failed generation into a publishable answer.
- **Policy control plane:** `app/policies/` implements role-isolated PostgreSQL persistence in the `cora_policy` schema, AES-256-GCM source/reviewer-artifact protection, deterministic PDF parsing and page-aware chunking, 1024-dimensional policy embeddings, strict structured candidate extraction, identity-catalog validation, source-chunk attribution, conflict detection, HMAC-SHA-256 candidate integrity, three-actor creation/review/activation separation, local append-only lifecycle records, authoritative audit events, and serial activation. The policy writer cannot mutate contract rows; the runtime identity is read-only and cannot read source documents or chunks.
- **Active-policy runtime binding:** Governance now loads an immutable effective policy before deriving scope. Repository mode accepts only an approved, conflict-free candidate with a valid current-key MAC. Governance records the policy source, activation ID, digest, and key ID; the existing Critic/Finalizer review MAC therefore detects any active-policy substitution. YAML remains an explicit development/recovery fallback and production requires it disabled.
- **Policy observability:** Langfuse policy traces use stable agent/embedding observation types and allowlisted counts, stages, outcomes, retry information, and error types. Uploaded policy text, chunks, candidate prompts, reviewer reasons, filenames, identities, and gateway payloads are excluded or export-masked. Authoritative policy lifecycle decisions are persisted separately from Langfuse.
- **Structural Governance routing:** The graph continues to Retrieval only when the user is authorized, Governance has resolved an access scope, and the request is compliant. Every other outcome routes to a deterministic audited rejection node, so Retrieval, Evidence, and Writer are never entered on the rejected branch.
- **Deterministic-denial exception:** Architecture now explicitly permits the Governance rejection branch to write a terminal response without Critic review because the response is fixed, data-free, non-LLM-generated, and audited. This exception does not apply to Writer drafts or any evidence-bearing response.
- **Layer 5 — Retrieval:** Structured SQL, semantic pgvector search, PostgreSQL full-text lexical ranking, and hybrid Reciprocal Rank Fusion are implemented and tested. PostgreSQL lexical search uses `search_vector`, `websearch_to_tsquery`, and `ts_rank`; the project does not use or claim BM25.
- **Reconciled retrieval tool contract:** One immutable registry now defines exactly `search_contracts`, `semantic_clause_search`, and `hybrid_clause_search`; Planner strategy mappings, LangChain wrappers, and Retrieval dispatch all self-check against it. Document-specific lookup uses the governed `document_ids` filter on `search_contracts`, so no separate `get_contract_details` tool is exposed. Retrieval contains no obligation extraction, and audit-bundle export is an authorized Layer 9 administrative service outside this registry.
- **Governed retrieval contracts:** Agent-visible tool inputs contain only business filters. Department and sensitivity constraints are hidden from LangChain tool schemas and combined into immutable `GovernedRetrievalRequest` objects only after Governance resolves scope.
- **Retrieval safeguards:** Department, sensitivity, vendor, and expiration filters are applied with parameterized SQL. Empty governed department scopes and mixed wildcard/named scopes are rejected; unrestricted scope must be exactly `["*"]`. Empty or unknown tool dispatch, malformed state, and all ordinary database/gateway/validation/runtime failures return no records and produce audit entries.
- **Node reliability boundary:** Planner, Governance, and Evidence validate raw graph payloads before attribute access and convert every unexpected ordinary exception into an audited fail-closed delta. `asyncio.CancelledError` remains unswallowed. Governance failures are non-compliant and clear effective scope; Evidence failures overwrite stale packages with an empty list.
- **Runtime configuration contract:** Planner heuristic behavior is explicitly controlled by `PLANNER_HEURISTIC_MODE`; legacy `MOCK_DB` is accepted only as a temporary input alias, and no mock-retrieval path is claimed. Unknown settings are rejected. Production requires heuristic mode off, read-only database mode, non-default HMAC material and key ID, complete HTTPS LLM/embedding/Langfuse configuration, enabled tracing at a 1.0 sample rate, named deployments, bounded timeouts, and 1024-dimensional embeddings.
- **Layer 6 — Evidence Assembly:** `app/evidence/assembler.py` deterministically converts canonical `ContractClauseRecord` objects into frozen `EvidencePackage` objects. Citations and citation collections are immutable, duplicate records are removed, conflicting records fail closed, and raw metadata is excluded from Writer context.
- **Layer 7 — Writer:** `app/graph/nodes/writer.py` implements authorization and governance gates, one-package evidence validation, context-size enforcement, prompt-injection-resistant evidence-only prompting, bounded gateway retries, strict-JSON fallback only when the gateway explicitly rejects JSON Schema format, deterministic citation validation, safe blocked/insufficient/failure responses, and one audit record on every path. It writes `draft_response` plus immutable `WriterMetadata` and never writes `final_response`.
- **Deterministic Writer format contracts:** In addition to citation validation, Writer now validates response shape before a draft can reach Critic: comparisons must be Markdown tables with cited data rows, obligations must be cited Markdown bullets, and reports must contain non-empty `## Summary` and `## Findings` sections with citations on every substantive line. A mismatched `response_type` and body is discarded as an audited generation failure.
- **Layer 8 — Critic:** `app/graph/nodes/critic.py` performs deterministic authorization, governance, evidence, citation, and risk-threshold checks before an evidence-only structured LLM review of grounding, policy compliance, legal-advice risk, and leakage. Evidence thresholds count distinct source documents rather than clause citations. Gateway, validation, and unexpected failures escalate without exposing the draft. Exact deterministic Writer fallback messages are approved without another model call.
- **Sealed Critic approval:** The LLM returns an unsealed `CriticAssessment`; application code alone creates a `CriticVerdict`. Every approval contains a versioned HMAC-SHA-256 review MAC and key identifier over the exact trace, query, risk, authorization scope, governed constraints, governance result, evidence package, Writer metadata, and draft reviewed by Critic.
- **Fail-closed publication:** Finalizer revalidates authorization and Governance immediately before publication and uses constant-time comparison against a freshly computed HMAC. Missing approval, revoked scope, malformed state, wrong or untrusted keys, legacy seals, or any mutation to reviewed content clears the draft and returns the fixed blocked response.
- **Node and routing hardening:** Writer and Critic have outer audited exception boundaries for unexpected ordinary exceptions. Conditional routers validate Pydantic state and send missing, malformed, unsealed, or unsupported Critic state to human review. Async graph routing adapters avoid executor-backed event-loop teardown leaks.
- **Critic contracts and correction limits:** `CriticVerdict` is frozen, forbids extra fields, validates each decision's required checks and guidance, and controls routing. Revision and additional-retrieval attempts share a maximum of two corrective cycles; exhaustion or an invalid counter escalates to human review.
- **Corrective feedback flow:** Writer revisions receive Critic issues only as non-evidentiary correction guidance. Additional retrieval carries a focused `active_retrieval_query` through Planner, Governance, Retrieval, Evidence, Writer, and Critic again; the original user query remains the Writer's answer target.
- **Terminal response ownership:** Only the deterministic Governance rejection, finalizer, and human-review nodes write `final_response`. Finalizer publishes only authorization-valid, Governance-compliant, MAC-authenticated drafts and replaces every other output; human review clears drafts before returning a generic escalation response.
- **Human-review handoff:** Escalation creates an immutable `HumanReviewRequest` with a deterministic review ID, pending status, issues, trace ID, reviewed-content digest, and timestamp. Layer 9 persists the request and encrypted decision, enforces reviewer assignment, and supports fresh authorization-revalidated reruns. Future API/Auth work must expose these services without weakening their typed-principal boundary.
- **Audit artifact integrity:** Writer, Critic, Finalizer, and human-review records store validated SHA-256 artifact digests instead of duplicating sensitive generated or contract text in `audit_trace`.
- **Canonical graph payload:** `GraphState.retrieved_clauses` uses `ContractClauseRecord`; the former duplicate retrieval-row model has been removed. Shared risk and sensitivity types live in `app/core/types.py`.
- **Current workflow:** `START -> planner`; failed planning terminates through `governance_rejection`, while ready plans proceed to Governance. Governance-rejected requests use the same deterministic terminal branch. Approved requests continue through `retrieval -> evidence -> writer -> critic`. Critic routes approve/block to `finalizer`, revise back to Writer, retrieve-more back to Planner and Governance, and escalation to `human_review`.
- **Database verification suite:** The PostgreSQL-only opt-in test now checks SELECT-only privileges, session read-only state, required columns, pgvector installation and `vector(1024)`, the `search_vector` GIN index and update trigger, and governed structured/lexical results. A separate `gateway_integration` test exercises live embeddings plus semantic/hybrid retrieval and re-checks returned-row governance metadata.

### Test Baseline
- Normal suite: `472 passed, 8 skipped` (`.venv/bin/python -m pytest -q`, 14 September 2026). The skipped tests are explicitly opt-in contract PostgreSQL, policy PostgreSQL, embedding/hybrid gateway, Writer/Critic gateway, Langfuse, and authoritative-audit PostgreSQL checks.
- Layer 1–2 checks cover disabled-auth rejection, missing/invalid bearer rejection before workflow invocation, discovery issuer binding, asymmetric algorithm allowlisting, JWKS caching, issuer/audience/expiry/tenant/MFA/role/department validation, trusted principal construction without effective scope, identity-provider outage handling, rejection of browser-supplied user context, and minimized publication-safe responses. Frontend strict TypeScript validation and the optimized Next.js build both pass.
- Safeguard coverage includes deterministic retry counts/backoff and trace outcomes, transient recovery, non-retryable 4xx and validation failures, Writer/Critic safe exhaustion, Planner analysis-source audit, read-only connection initialization, HMAC sealing, post-Critic mutation rejection, Governance/retrieval scope enforcement, audited node failures, cancellation propagation, planning-failure isolation, stale-evidence clearing, strict production configuration and full trace sampling, bounded correction loops, immutable human-review requests, strict telemetry schemas, domain-separated telemetry HMACs, export masking, deterministic quality scores, and telemetry-outage isolation.
- **Live PostgreSQL verification:** the strengthened PostgreSQL-only check passed on 3 September 2026 (`1 passed, 278 deselected`), confirming the SELECT-only runtime role, read-only session, required schema, pgvector `vector(1024)`, full-text index/trigger, governed metadata, and real structured/lexical retrieval.
- **Live embedding/hybrid verification:** the embedding-gateway check passed on 3 September 2026 (`1 passed, 278 deselected`), confirming 1024-dimensional query embeddings, semantic pgvector retrieval, hybrid RRF, and returned-row department/sensitivity enforcement.
- **Live Langfuse verification:** both synthetic checks passed on 8 September 2026 (`2 passed, 319 deselected`). The authorized full-workflow check verifies governed tool/retriever/evidence/Writer/Critic/Finalizer nesting, observation types, deterministic scores, pseudonymous user/session correlation, and absence of raw query, clause, document, identity, and response values from the complete fetched trace payload.
- **Live authoritative-audit verification:** the complete dedicated audit PostgreSQL check passed on 10 September 2026 (`1 passed, 407 deselected`). It verifies both migrations, isolated credentials, append-only runtime privileges, sequence allocation, HMAC linkage, idempotent event and artifact delivery, encrypted artifact round-trip, external chain anchoring, authenticated bundle export, guarded review/checkpoint schema contracts, and mutation rejection.
- Live Writer gateway suite: implemented as a synthetic-data-only opt-in test. The latest run from the Codex execution environment reached no HTTP response and ended in `openai.APITimeoutError`; this is an external connectivity verification still to run from the user's terminal with `RUN_LLM_INTEGRATION=1 uv run pytest -m llm_integration -v`.
- Live Critic gateway coverage is included in the same synthetic-data-only `llm_integration` suite and uses no institutional records.
- Preserve this baseline when adding later layers; new tests must pass in addition to all existing tests.

### Next Architectural Work
- P2 Layer 5–8 capability consistency is complete; preserve the synchronized tool registry and deterministic Writer format boundary when extending the system.
- Provision production TLS/encrypted storage and independently controlled anchor/archive mounts, inject production key material, and perform the documented backup/recovery drill.
- Select the institutional OIDC provider/client settings and implement Authorization Code + PKCE browser login with an HttpOnly server session; the Next.js proxy already refuses requests without a Bearer credential and no longer contains a static token.
- Provision `cora_policy_writer` and `cora_policy_runtime`, apply `app/policies/migrations/001_create_policy_store.sql` to `cora_db`, configure policy-specific keys/TLS URLs, run `RUN_POLICY_POSTGRES_INTEGRATION=1 uv run pytest -m policy_integration -v`, and activate the first independently reviewed policy before setting `POLICY_REPOSITORY_REQUIRED=true`.
- Add Layer 2 role-gated policy administration, audit export, review queue, and checkpoint-resumption endpoints, constructing `AuditPrincipal` only from the same verified OIDC principal.
- Keep Layer 10 memory non-authoritative: it may support continuity but must never become contract evidence or alter Governance-derived scope.
- Extend institutional records with a tenant discriminator and include it in governed SQL before operating as a true multi-tenant deployment; the current required-tenant check securely supports one configured institutional tenant.

### Not Implemented Yet
- **Layer 1 production exposure:** The presentation UI and authenticated API boundary are complete, but browser login/session establishment remains blocked on institutional OIDC client configuration.
- **Layer 2 remaining:** Backend token verification and chat protection are complete. Provider-specific Authorization Code + PKCE, secure browser sessions/logout, verified `AuditPrincipal` mapping, role-gated administrative endpoints, and live IdP integration tests remain.
- **Layer 9 production prerequisites:** Code, migrations, and live database verification are complete. Production TLS/keys, independent storage, and an institutional recovery drill remain operational prerequisites rather than missing application modules.
- **Layer 10 — Memory:** Deferred. Memory must remain non-authoritative and must never become evidence.

### Layer 7 Boundary
- The Writer may send only `user_query` and the current approved `EvidencePackage.formatted_context` to the LLM.
- It must not read the database, invoke retrieval tools, inspect raw `retrieved_clauses`, recalculate governance, or use memory as factual evidence.
- Every factual contract claim must use an exact citation ID from the immutable evidence package.
- Empty, invalid, conflicting, or oversized evidence must produce a safe non-factual response without an LLM call where possible.
- Fabricated or unknown citations must fail closed.
- The Writer appends an `AuditRecord`, writes `draft_response` and typed Writer metadata, and leaves `final_response` unset for the Critic.

### Layer 8 Boundary
- The Critic may inspect only the original query, risk level, Writer draft and metadata, and current approved `EvidencePackage`; it never accesses the database, retrieval tools, user identity details, or memory.
- Deterministic checks run before semantic review. Structurally invalid or under-supported drafts are blocked, revised, or sent through governed additional retrieval without reaching the Critic LLM unnecessarily.
- All corrective routes are bounded by `CRITIC_MAX_REVISIONS`. `retrieve_more` must always return through Planner and Governance; no Critic route may call Retrieval directly.
- A Writer draft becomes `final_response` only after a sealed approve verdict whose HMAC-SHA-256 review MAC and trusted key identifier match the current governed state. Blocked, escalated, malformed, mutated, legacy-sealed, or unverifiable drafts are cleared before a terminal response is returned.

## Code Conventions

### Naming
- Files & Modules: `snake_case.py`
- Classes & Models: `PascalCase` (e.g., `EvidencePackage`, `GraphState`)
- Functions & Variables: `snake_case`
- Agent Node Modules: `[role].py` (e.g., `planner.py`, `writer.py`)
- Agent Node Callables: `[role]_node` (e.g., `planner_node`, `writer_node`)

### Patterns We Use
- `Pydantic` models for all data validation and LLM structured outputs.
- `TypedDict` combined with `Annotated` for LangGraph state routing.
- Dependency Injection in FastAPI for auth and database connections.
- Asynchronous programming (`async def`, `await`) for all I/O bound operations.
- Explicit type hints on all function signatures.

### Patterns We DON'T Use (Never Suggest)
- Write/Mutation endpoints for the Contract DB.
- Direct database access from LLM prompts (agents must use predefined tools).
- Hallucinating or interpolating legal advice outside of retrieved clauses.
- Global mutable state (pass everything through LangGraph's state object).

## Security & Validation
- Validation is handled via Pydantic schema constraints.
- Data minimization: Drop unnecessary database columns before passing data into the graph state.
- The Critic Agent evaluates every output for risk leakage before returning it to the user.

## Testing
- Unit tests: Agent node logic, Pydantic validation, and governance rules.
- Integration tests: LangGraph workflow completion and database retrieval mapping.
- Focus heavily on "Safeguard Testing" (e.g., ensuring unauthorized queries are rejected by the Governance Layer).

## Git Workflow
- Branch naming: `feature/`, `bugfix/`, `experiment/`
- Commit format: `type: description` (feat, fix, refactor, docs)
- Ensure all tests pass before submitting PRs.

## Domain Terms
- **Agentic RAG:** Using autonomous agents to mediate retrieval-augmented generation processes.
- **Evidence Package:** The strict, validated JSON payload containing the only data the Writer Agent is allowed to see.
- **Planner Agent:** Identifies intent and constraints but never touches data.
- **Critic Agent:** The final verification checkpoint before a user sees a response.
