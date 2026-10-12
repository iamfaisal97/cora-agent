## **Secure Multi-Agent Contract Intelligence System** 

## **Overview** 

This proposed system extends the earlier Publication DB agent work by introducing a secure and governance-aware multi-agent platform for institutional contract intelligence. While the Publication DB project focused primarily on conversational access to academic publications and evidence-grounded research retrieval, this project focuses on institutional governance, safeguard enforcement, auditability, and secure AI interaction with sensitive university systems. 

The system is designed as a secure agentic interface to the University Contract Database on the ConfidentialMind platform. It enables authorized users to interact with contracts and institutional agreements through conversational AI while ensuring that all retrieval, generation, and reasoning processes remain policy-compliant, auditable, and evidence-grounded. 

The architecture follows a governance-first Agentic RAG design, where every operation is mediated through policy enforcement, access scoping, evidence verification, and audit logging. 

The system contributes directly to the broader institutional AI research program focused on trustworthy multi-agent infrastructures and secure AI service ecosystems. 

## **Motivation** 

Institutional systems contain highly sensitive information that cannot be exposed through uncontrolled AI systems. 

Examples include: 

- Vendor contracts 

- Procurement agreements 

- Research collaboration contracts 

- HR-related clauses 

- Financial commitments 

- Data-processing agreements 

- Legal obligations 

Traditional LLM-based assistants introduce several risks in these environments: 

- hallucinated interpretations, 

- unsupported legal conclusions, 

- unauthorized data exposure, 

- missing traceability, 

- and weak governance enforcement. 

The goal of this project is to design a secure institutional AI architecture where agents can retrieve and summarize contract information while remaining fully governed by institutional access rules and evidence constraints. 

The project also serves as an important step toward the long-term university AI service economy vision, where institutional agents coordinate securely across multiple systems under governance constraints. 

## **Relationship to Previous Work** 

This work builds directly upon the Publication DB Agent (M0), where conversational retrieval and evidence-grounded academic search were introduced. 

The earlier system established: 

- conversational chat interaction, 

- Retrieval-Augmented Generation pipelines, 

- evidence-grounded answers, 

- citation-aware outputs, 

- and multi-agent research workflows. 

A future enhancement of that work evolved into the AIRA Scholar platform, which introduced: 

- agent presets, 

- knowledge graph exploration, 

- trends analysis, 

- bibliography management, 

- and structured research agents. 

This project extends the same architectural philosophy into governance-sensitive institutional systems. 

Unlike publication databases, contract databases require: 

- strict access control, 

- role-based retrieval, 

- audit logging, 

- policy-as-code enforcement, 

- and sensitive data protection. 

The project therefore shifts the architectural focus from research assistance toward trustworthy institutional AI governance. 

**Core Objectives** 

The system is designed around five primary goals: 

## **1. Secure Institutional Access** 

Provide controlled conversational access to contract data while enforcing institutional authorization rules. 

## **2. Governance-Aware AI Retrieval** 

Ensure all retrieval operations comply with policies, permissions, and access scopes. 

## **3. Evidence-Grounded Responses** 

Prevent hallucinated outputs by restricting generation to retrieved evidence only. 

## **4. Full Auditability** 

Maintain complete execution traces for all user actions, retrieval steps, policy decisions, and generated outputs. 

## **5. Multi-Agent Extensibility** 

Support future integration with other institutional agents and service orchestration systems. 

## **System Architecture** 

The system follows a layered multi-agent architecture composed of: 

1. User Interface Layer 

2. Authentication & Access Layer 

3. Planner Agent 

4. Governance Enforcement Layer 

5. Retrieval & Tool Layer 

6. Evidence Assembly Layer 

7. Writer Agent 

8. Critic / Verifier Agent 

9. Audit & Observability Layer 

10. Memory Layer 

Each layer has a clearly separated responsibility to improve modularity, explainability, and governance enforcement. 

A lightweight implementation pipeline: 

Policy PDF → Parser → Vector DB + Policy Engine → Governance Layer → Agent Response 

|**Step**|**How It Works**|**ConfdentalMind Component**|**Optonal Lightweight**<br>**OSS Add-on**|
|---|---|---|---|
|1. Upload Policy<br>Docs|Admin uploads<br>PDF/DOCX policies|ConfdentalMind UI / MCP<br>Endpoint|React + FastAPI|
|2. Parse<br>Documents|Extract policy text|ConfdentalMind<br>Document/RAG ingeston|Apache Tika (if needed)|
|3. Chunk & Index|Split into searchable<br>chunks|ConfdentalMind RAG Endpoint|—|
|4. Store Policies|Store embeddings +<br>metadata|ConfdentalMind Vector Store<br>(pgvector-based)|PostgreSQL + pgvector|
|5. Policy Engine|Convert policies into<br>enforceable rules|ConfdentalMind Governance /<br>Policy Layer|OPA (optonal)|
|6. Runtme<br>Enforcement|Validate queries against<br>policies|ConfdentalMind Agent + RBAC<br>layer|Custom Python<br>middleware|
|7. Audit Logging|Log policy decisions and<br>traces|ConfdentalMind AI Traces /<br>Observability|OpenTelemetry|

### **Implemented Policy Control Plane Boundary**

The lightweight policy pipeline is an administrative control plane, not an
agent retrieval tool. Its first supported source format is a text-native PDF;
image-only PDFs fail closed with an OCR-required status, while OCR and DOCX are
deferred. Source PDFs, extracted pages, chunks, and reviewer reasons are stored
encrypted in the `cora_policy` schema. Policy embeddings use the same
1024-dimensional embedding deployment but a policy-specific table and database
roles.

An LLM may extract only a strict candidate representation of the existing RBAC
scope schema. Application code validates canonical roles, departments,
sensitivity levels, source-chunk references, and conflicts, then authenticates
the immutable candidate with HMAC-SHA-256. Candidate generation never changes
runtime authorization. Activation requires an independent human reviewer and a
separate authorized policy administrator, is append-only and serially ordered,
and is recorded by the authoritative audit layer.

At runtime, Governance loads only the latest approved, conflict-free,
integrity-verified activation through a read-only policy identity. The policy
activation identifier, digest, source, and key identifier are included in
Governance metadata and therefore in the Critic/Finalizer review seal. Production
fails closed when no valid active policy is available. The YAML policy remains
available only as an explicitly enabled development or recovery bootstrap and
is disabled in production.



## **User Interface Layer** 

Users interact with the system through a secure conversational interface built on ConfidentialMind. 

The interface supports: 

- natural language interaction, 

- contract exploration, 

- evidence-backed summaries, 

- policy-aware responses, 

- and follow-up conversational workflows. 

Example user queries include: 

- “Show contracts related to AI infrastructure procurement.” 

- “Which vendor agreements expire this year?” 

- “Summarize cloud service obligations.” 

- “Compare data retention clauses across agreements.” 

The interface also displays: 

- evidence references, 

- audit indicators, 

- retrieval transparency, 

- and policy status notifications. 

## **Authentication and Access Control** 

Since the platform operates over sensitive institutional systems, authentication is a foundational requirement. 

## The architecture supports: 

- Single Sign-On (SSO), 

- role-based access control, 

- department-level authorization, 

- multi-tenant separation, 

- and row-level retrieval restrictions. 

## Examples: 

- Procurement staff can access vendor agreements. 

- Faculty may only view contracts related to their unit. 

- Research administrators may access broader institutional summaries. 

No retrieval occurs before access validation completes successfully. 

## **Planner Agent** 

The Planner Agent is responsible for interpreting user intent and generating an execution strategy. Responsibilities include: 

- parsing the user query, 

- detecting constraints, 

- identifying risk level, 

- selecting retrieval tools, 

- defining evidence requirements, 

- and planning the execution pipeline. 

Example execution plan: 

Step 1: Validate authorization Step 2: Filter contracts by department Step 3: Retrieve relevant clauses Step 4: Build evidence package Step 5: Generate structured summary Step 6: Verify governance compliance Step 7: Return audited response 

The Planner Agent never directly accesses institutional data. 

## **Governance Enforcement Layer** 

The Governance Layer is the central innovation of the system. 

This layer ensures that all retrieval and reasoning operations remain policy-compliant. 

Requests that fail authorization or Governance validation terminate before Retrieval. The system may return a fixed, data-free policy denial directly from this branch, provided that the response is deterministic, contains no institutional data or model-generated content, and the rejection is fully audited. 

The Governance Layer enforces: 

- least-privilege retrieval, 

- policy-as-code, 

- risk-aware execution, 

- sensitive information protection, 

- and audit obligations. 

## **Policy-as-Code** 

Institutional governance policies are represented as machine-checkable rules. 

Examples include: 

- preventing export of confidential agreements, 

- blocking unauthorized access to HR-related clauses, 

- restricting sensitive procurement details, 

- requiring justification for high-risk operations, 

- and preventing external sharing of institutional data. 

This enables governance enforcement to become systematic rather than manual. 

## **Risk Classification** 

Requests are categorized into risk levels: 

|**Risk Level**|**Example**|
|---|---|
|Low|General statstcs|
|Medium|Department summaries|
|High|Sensitve clause retrieval|
|Critcal|Bulk export of agreements|



Higher-risk operations trigger stricter evidence requirements and additional verification steps. 

## **Retrieval Layer** 

The system supports hybrid retrieval strategies. 

## **Structured Retrieval** 

Used for: 

- exact filtering, 

- metadata search, 

- contract lookup, 

- and deterministic operations. 

Example: 

- contract expiration filtering, 

- vendor matching, 

- department constraints. 

## **Semantic Retrieval** 

Semantic retrieval supports: 

- clause similarity, 

- obligation extraction, 

- legal concept matching, 

- and contextual discovery. 

Embeddings may include: 

- contract clauses, 

- summaries, 

- appendices, 

- policy documents, 

- and negotiation records. 

## **Hybrid Retrieval** 

Hybrid retrieval combines: 

- SQL filtering, 

- metadata constraints, 

- PostgreSQL full-text lexical ranking (`tsvector` / `ts_rank`), 

- and vector similarity search. 

This improves both precision and semantic flexibility. 

## **Tool Layer** 

The tool layer contains deterministic functions callable by agents. 

The near-term governed retrieval contract contains exactly: 

- search_contracts(filters), including document-specific lookup through the `document_ids` filter 

- semantic_clause_search(query) 

- hybrid_clause_search(query) 

`get_contract_details` is not a separate public tool because governed document-specific retrieval is already covered by `search_contracts`. Obligation extraction is interpretive and therefore remains a Writer Agent capability, not a retrieval tool. Audit-bundle export is implemented as an authorized Layer 9 administrative service and is intentionally excluded from the retrieval tool registry. 

A key architectural principle is: 

Tools return data only. 

They do not perform reasoning or interpretation. 

This separation reduces hallucination risk and improves explainability. 

## **Evidence Assembly Layer** 

The Evidence Layer ensures that generated responses remain grounded in retrieved institutional evidence. 

Responsibilities include: 

- collecting retrieved documents, 

- attaching references, 

- enforcing source traceability, 

- and restricting unsupported claims. 

Example evidence package: 

{ “claim”: “Contract renews automatically”, 

“evidence”: [ 

{ “contract_id”: “CTR-1032”, “clause”: “The agreement renews automatically unless terminated.” } ] } 

Only evidence inside this package may be used downstream. 

## **Writer Agent** 

The Writer Agent generates human-readable responses using only the approved evidence package. The Writer Agent: 

- summarizes contracts, 

- compares clauses, 

- extracts obligations, 

- and produces structured reports. 

Constraints: 

- must not hallucinate, 

- must reference evidence, 

- must avoid unsupported legal advice, 

- and must comply with governance rules. 

## Example output: 

“The agreement contains an automatic renewal condition requiring 60 days notice before termination.” 

## **Critic / Verifier Agent** 

The Critic Agent validates every evidence-bearing or model-generated output before it is shown to the user. Fixed, data-free Governance rejection messages are exempt because they contain no retrieved evidence, institutional claims, or LLM-generated content; these messages must remain deterministic and audited. 

Checks include: 

- factual consistency, 

- evidence grounding, 

- missing citations, 

- unsupported claims, 

- policy violations, 

- and sensitive information leakage. 

Possible actions: 

- approve response, 

- request revision, 

- trigger additional retrieval, 

- block unsafe output, 

- or escalate for human review. 

This layer significantly improves institutional trustworthiness. 

### **Implemented Critic Design**

The Critic is a layered claim-level verifier rather than a single free-form
judgement. The Writer's structured output is already segmented into facts, each
with the citations shown beside it, and the Writer hands these claims to the
Critic. Verification then proceeds in three layers:

1. **Deterministic screens (no model call):** authorization and Governance
   prerequisites, exact citation integrity, the risk-based independent-document
   threshold, legal-advice phrasing, internal prompt or governance vocabulary,
   and identifiers (e-mail or account numbers) not present in the cited
   evidence. A numeric-consistency pass lists values in a claim that do not
   occur verbatim in its cited excerpts; this is a hint to the verifier, not a
   verdict, because the same date or amount may legitimately appear in another
   format.
2. **Claim verifier (one batched model call, structured output):** each claim
   is judged only against the excerpts it cites and receives one of
   `supported`, `partially_supported`, `unsupported`, `contradicted` or
   `unverifiable`, with a one-sentence reason. Claims the model skips are
   treated as unverifiable. The same call flags legal advice and leakage of
   details absent from the evidence.
3. **Decision policy (application code):** the findings and the request's risk
   level are mapped onto the actions above. All claims supported → approve and
   seal; contradicted, partially supported or unsupported claims → request
   revision with claim-specific instructions; nothing supported and nothing
   contradicted → trigger additional retrieval; unverifiable claims at High or
   Critical risk → escalate; legal advice or leakage → block. The model never
   chooses the action. Corrective loops remain bounded, and where no reviewer
   works the human-review queue an escalation is answered as a safe block.

Per-claim verdicts are carried inside the sealed Critic verdict, stored with the
audit artifact and exported as typed telemetry counts, so a reviewer can see
which claim was judged how and the evaluation chapter can report grounding and
hallucination rates per claim rather than per answer. Legacy prose drafts
receive the earlier whole-draft review.

## **Audit and Observability** 

The platform maintains full execution traceability. 

Logged information includes: 

- user identity, 

- executed tools, 

- retrieval operations, 

- accessed records, 

- policy decisions, 

- generated outputs, 

- and timestamps. 

The audit layer enables: 

- compliance monitoring, 

- incident investigation, 

- governance analysis, 

- and reproducibility. 

This aligns closely with ConfidentialMind’s observability and AI tracing capabilities. 

### **Operational Tracing and Authoritative Audit Boundary**

Langfuse over OpenTelemetry is the operational tracing sink. Each canonical workflow invocation creates one root agent trace containing nested LangGraph node observations, routing decisions, governed tool calls, SQL/vector/full-text retrieval observations, evidence assembly, Writer validation, Critic evaluation, publication integrity checks, and human-review escalation events. OpenAI-compatible chat and embedding observations additionally capture model, token, cost, latency, error, and bounded-retry telemetry when supplied by the gateway.

Trace metadata is a strict allowlist. User, session, record, query, and generated-artifact correlation values are represented only by domain-separated HMAC identifiers; authorization, scope, filter presence, result counts, citation coverage, policy outcomes, and terminal decisions are represented as typed fields. Raw graph state, identity values, contract text, record identifiers, SQL statements, prompts, completions, vectors, HTTP bodies, credentials, cookies, and exception details are removed before export. Production sampling is fixed at 100 percent so operational trace coverage cannot be partial.

Langfuse is non-authoritative and must never affect Governance, routing, evidence, or publication when unavailable. The separate PostgreSQL audit ledger is the compliance system of record. Canonical workflow execution persists validated `AuditRecord` deltas before routing and withholds terminal responses until completion and external chain-head anchoring are durable. Events use versioned HMAC-SHA-256 linkage; sensitive evidence, drafts, verdicts, responses, decisions, bundles, and checkpoints use AES-256-GCM protected artifact storage. Signed chain-head manifests are stored independently and must match their database copies during query, export, and recovery, detecting modified, missing, or reordered records including tail deletion.

Layer 9 also provides role-scoped audit reads, authenticated encrypted bundle export outside the retrieval registry, indefinite no-delete retention, encrypted archival, recovery verification, durable human-review assignment and decisions, and authorization-revalidated checkpoint resumption. Reviewer approval authorizes only a fresh Planner and Governance rerun under an exclusive expiring lease; it can never directly publish previously reviewed content. Audit-store or anchor failure is fail-closed and prevents publication. Production operation additionally requires dedicated credentials, TLS, encrypted backups, independently controlled anchor/archive storage, retained historical keys, and institutionally approved retention and recovery procedures.

## **Memory Layer** 

The memory layer stores conversational context and session continuity. 

Examples: 

- ongoing investigations, 

- user preferences, 

- active workflows, 

- and follow-up interactions. 

However, memory is not authoritative storage. 

It must never replace: 

- institutional databases, 

- evidence repositories, 

- or audit records. 

## **Example Query Flow** 

Example query: 

“Which AI-related vendor contracts expire within the next 6 months?” Execution flow: 

1. User submits query 

2. Authentication layer validates access 

3. Planner extracts constraints 

4. Governance layer verifies permissions 

5. Retrieval layer filters accessible contracts 

6. Semantic search identifies AI-related agreements 

7. Evidence package is assembled 

8. Writer generates grounded response 

9. Critic validates output 

10. Audit trace is stored 

11. Final response returned 

## **Cross-System Integration** 

The Contract DB Agent is designed as part of a larger institutional multi-agent ecosystem. Future integrations include: 

|**System**|**Integraton Purpose**|
|---|---|
|Publicaton DB Agent|Research-contract analysis|
|Evaluaton Harness|Platorm benchmarking|
|CRM Governance Toolkit|Escalaton workfows|
|ERP/SAP Agents|Procurement coordinaton|
|Evidence-as-a-Service|Machine-verifable compliance|



Example future query: 

“Find researchers with active AI publications whose contracts expire this year.” 

This would require coordinated retrieval across multiple institutional agents. 

## **Evaluation Areas** 

The project supports evaluation across several dimensions. 

## **Retrieval Quality** 

- Precision 

- Recall 

- Latency 

- Hybrid vs RAG comparison 

## **Governance Metrics** 

- Policy compliance 

- Unauthorized retrieval prevention 

- Audit completeness 

- Evidence coverage 

## **AI Quality Metrics** 

- Hallucination rate 

- Citation accuracy 

- Trustworthiness 

- Evidence grounding 

## **Platform Comparison** 

The architecture also supports comparison between: 

- ConfidentialMind 

- Microsoft Copilot/Azure 

- hybrid institutional deployments 

## **Technology Stack** 

Suggested implementation technologies include: 

|**Layer**|**Technology**|
|---|---|
|Platorm|ConfdentalMind|
|Agent Framework|AutoGen / Microsof Agent Framework|
|Database|PostgreSQL|
|Vector Store|pgvector|
|Retrieval|PostgreSQL full-text lexical ranking + semantic search|
|Backend|Python / FastAPI|
|Memory|Mem0|
|Observability|ConfdentalMind AI traces|



## **Future Extensions** 

Potential future enhancements include: 

- autonomous approval workflows, 

- policy simulation agents, 

- distributed governance agents, 

- cross-agent orchestration, 

- compliance proof generation, 

- service-dependency DAG integration, 

- federated institutional retrieval, 

- and AI service marketplace integration. 

The architecture is intentionally modular to support future thesis integrations. 

## **Conclusion** 

This proposed system introduces a governance-first multi-agent architecture for secure institutional AI access. 

The architecture combines: 

- conversational AI, 

- hybrid retrieval, 

- policy-aware governance, 

- evidence-grounded reasoning, 

- auditability, 

- and multi-agent coordination. 

The project extends the earlier Publication DB work into governance-sensitive institutional environments and serves as a foundational component of the future institutional AI service ecosystem. 

Together with the Publication DB Agent and future AIRA Scholar enhancements, the Contract DB Agent demonstrates how agentic systems can safely operate over real-world institutional infrastructure while remaining scalable, explainable, and trustworthy. 
