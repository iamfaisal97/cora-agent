# CLAUDE.md - CORA Agent (Contract DB Agent - M1)

## Overview
A secure, governance-aware multi-agent platform providing agentic, read-only access to institutional contract databases via a conversational interface.

## Tech Stack
- Backend Framework: Python 3.12+, FastAPI
- Environment & Package Manager: uv
- Orchestration: LangGraph (Multi-agent workflow routing)
- Database & Search: PostgreSQL with pgvector (Structured + Semantic hybrid retrieval)
- Memory: Mem0 (Session continuity)
- Observability: OpenTelemetry / ConfidentialMind AI Traces
- Data Validation: Pydantic

## Project Structure
- `app/api/` - User Interface Layer (FastAPI endpoints, dependency injection)
- `app/auth/` - Authentication & Access Layer (SSO, RBAC)
- `app/graph/` - Multi-agent workflows (Planner, Writer, Critic nodes, and State definition)
- `app/governance/` - Governance Enforcement Layer (Policy-as-code, risk classification)
- `app/retrieval/` - Retrieval & Tool Layer (Structured SQL, semantic search, read-only tools)
- `app/evidence/` - Evidence Assembly Layer (Grounding packaging)
- `app/observability/` - Audit & Observability Layer (Execution tracing)
- `app/memory/` - Memory Layer (Conversational context)
- `app/core/` - Application core (Config, DB pooling, exceptions)
- `tests/` - Unit, integration, and safeguard evaluation tests

## Commands
- Setup Env: `uv venv`
- Activate Env: `source .venv/bin/activate`
- Install Dependencies: `uv pip install -r requirements.txt`
- Run API: `uv run uvicorn app.main:app --reload`
- Run Tests: `uv run pytest`
- Format/Lint: `uv run black app/ && uv run flake8 app/`

## Architecture Rules
- **Read-Only Boundary:** The agent must NEVER perform write operations (INSERT/UPDATE/DELETE) on institutional data.
- **Governance First:** No retrieval occurs before the Governance Layer verifies RBAC and policy-as-code constraints.
- **Strict Evidence Grounding:** The Writer Agent can ONLY generate responses based on the strict data package provided by the Evidence Assembly Layer.
- **State Management:** Use the Hybrid State Model (`TypedDict` for the LangGraph state container, `Pydantic` for data payloads).
- **Auditability:** Every node must push actions and policy decisions to the `audit_log` array in the LangGraph state.

## Code Conventions

### Naming
- Files & Modules: `snake_case.py`
- Classes & Models: `PascalCase` (e.g., `EvidencePackage`, `GraphState`)
- Functions & Variables: `snake_case`
- Agent Nodes: `[role]_node.py` (e.g., `planner_node.py`)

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