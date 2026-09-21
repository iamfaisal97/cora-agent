```
### 1. User Interface Layer
```

```
This layer provides secure conversational access to contract data.
```

```
- **Implementation:** `app/api/routes/chat.py` and `app/main.py`.
```

```
- **Tools Used:** **FastAPI** is the primary tool here. It serves the HTTP
endpoints that receive natural language interactions, exploration requests, and
follow-up conversational workflows. The interface displays evidence references
and policy status notifications returned by the system.
```

```
### 2. Authentication and Access Control
```

```
Since the platform operates over sensitive institutional systems, authentication
is a foundational requirement.
```

```
- **Implementation:** `app/api/dependencies.py`, `app/auth/sso.py`, and
`app/auth/rbac.py`.
```

```
- **Tools Used:** Standard Python middleware and FastAPI dependency injection.
This intercepts requests before they hit the agent logic to enforce Single Sign-
On (SSO), department-level authorization, and row-level retrieval restrictions.
No retrieval occurs before this validation completes.
```

```
### 3. Planner Agent
```

```
The Planner Agent interprets user intent and generates an execution strategy.
```

```
- **Implementation:** `app/graph/nodes/planner.py`.
```

```
- **Tools Used:** **LangGraph** node logic and an LLM. The agent parses queries,
detects constraints, identifies risk levels, and selects retrieval tools without
directly accessing institutional data. It writes its execution plan directly
into the LangGraph `GraphState`.
```

```
### 4. Governance Enforcement Layer
```

```
The central innovation of the system, ensuring all retrieval and reasoning
operations remain policy-compliant.
```

```
- **Implementation:** `app/governance/policy_engine.py` and
`app/governance/risk_classifier.py`.
```

```
- **Tools Used:** Pure Python logic (Policy-as-Code) utilizing Pydantic models
for strict validation. It translates institutional policies into machine-
checkable rules (e.g., blocking unauthorized access to HR clauses) and
categorizes requests into Low, Medium, High, or Critical risk levels.
```

```
### 5. Retrieval & Tool Layer
```

```
This layer handles the physical extraction of data using hybrid retrieval
strategies.
```

```
- **Implementation:** `app/retrieval/structured.py`,
```

```
`app/retrieval/semantic.py`, and `app/retrieval/tools.py`.
```

```
- **Tools Used:** * **PostgreSQL:** For structured retrieval (exact filtering,
metadata search, contract lookup).
```

```
    - **pgvector:** For semantic retrieval (clause similarity, obligation
extraction).
```

```
    - **PostgreSQL full-text lexical ranking:** `tsvector`,
`websearch_to_tsquery`, and `ts_rank` are combined with vector search for the
hybrid retrieval strategy.
```

```
    - These tools return data only and do not perform reasoning.
```

```
### 6. Evidence Assembly Layer
```

```
Ensures that generated responses remain grounded in retrieved institutional
evidence.
```

```
- **Implementation:** `app/evidence/assembler.py`.
```

```
- **Tools Used:** Python data structures (specifically nested inside the
LangGraph state). It collects retrieved documents, attaches references, and
enforces source traceability by creating a strict JSON evidence package
containing the claim and the exact retrieved clause.
```

```
### 7. Writer Agent
```

```
Generates human-readable responses using only the approved evidence package.
```

```
- **Implementation:** `app/graph/nodes/writer.py`.
```

```
- **Tools Used:** **LangGraph** node logic and an LLM. It summarizes contracts
and extracts obligations. It is strictly constrained to reference the data
provided by the Evidence Assembly Layer to avoid hallucinated legal advice.
```

```
### 8. Critic / Verifier Agent
```

```
Validates outputs before they are shown to the user.
```

```
- **Implementation:** `app/graph/nodes/critic.py`.
```

```
- **Tools Used:** **LangGraph** conditional edges and an LLM evaluator. It
checks for factual consistency, missing citations, and sensitive information
leakage. Depending on the check, it instructs LangGraph to either approve the
response, request a revision, or block the output entirely.
```

```
### 9. Audit and Observability Layer
```

```
Maintains full execution traceability for compliance and incident investigation.
```

```
- **Implementation:** `app/observability/logger.py` and
```

```
`app/observability/traces.py`.
```

```
- **Tools Used:** LangGraph's native state tracing (the `Annotated[List[str],
operator.add]` pattern), integrated with **ConfidentialMind AI traces**. It logs
user identity, executed tools, policy decisions, and generated outputs.
```

```
### 10. Memory Layer
```

```
Stores conversational context and session continuity.
```

```
- **Implementation:** `app/memory/session.py`.
```

```
- **Tools Used:** **Mem0**. It tracks ongoing investigations and follow-up
```

```
interactions. However, it is explicitly isolated so that it never replaces
authoritative institutional databases or audit records.
```
