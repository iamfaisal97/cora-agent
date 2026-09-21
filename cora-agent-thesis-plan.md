## M1 — Agentic Access to the Contract Database 

## **Contents** 

|**M1**|**— Agentic Access to the**|**Contract Database**|**1**|
|---|---|---|---|
||Context . . . . . . . . . .|. . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .|1|
||Theoretical grounding . . .|. . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .|1|
||Thesis statement (working)|. . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .|2|
||Scope and constraints<br>. .|. . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .|2|
||Phase plan<br>. . . . . . . .|. . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .|2|
||Key risks and mitigations .|. . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .|4|
||Contribution summary<br>. .|. . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .|4|
||Key references<br>. . . . . .|. . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .|5|



## **M1 — Agentic Access to the Contract Database** 

**Research assistant:** Faisal Khan (start: 16 March 2026, 0.5 FTE) 

## **Context** 

M1 anchors on the university Contract DB as a real institutional system with sensitive data, access control requirements, and diverse information needs across the organization. The thesis begins where immediate value lies: **making contract information accessible, searchable, and useful through agentic interfaces** , while maintaining security, auditability, and governance. The work uses the **ConfidentialMind platform** as the primary agentic infrastructure and explores how Contract DB agents integrate with the broader ecosystem of agentic services emerging across the university. 

## **Theoretical grounding** 

M1 is situated within the Real-Time AI Service Economy framework (Lovén, IEEE TSC trilogy). The Contract DB agent constitutes a **service node in an institutional service-dependency DAG** : upstream agents (e.g., M0/Publication DB) and downstream consumers (e.g., research services, legal workflows) create dependency chains whose topology determines allocation stability (Paper 1, Proposition P1). M1’s governance patterns (access-scoped retrieval, audit logging, policy-ascode) empirically demonstrate how **governance constraints reshape feasible allocations** within such DAGs. Its cross-system integration patterns with M0 and M2 demonstrate **integrator encapsulation** in practice, where the Contract DB agent exposes a single service interface that abstracts internal retrieval complexity. 

1 

The FCG research program is organized around six objectives: O1 (evaluation backbone), O2 (secure institutional access), O3 (checkable intent and evidence), O4 (memory management), O5 (multi-agent coordination), and O6 (real-time AI service economy). M1 contributes primarily to **O2** and **O3** , with integration patterns feeding into **O5** . The two research pillars are _agentic software development_ (governance, assurance, autonomy tiering) and _agentic computing_ (agent architectures, memory, interfaces, mechanism design). M1 sits at the intersection: it builds production-grade agentic software (pillar 1) while exercising agent-computer interfaces and retrieval strategies (pillar 2). 

## **Thesis statement (working)** 

**An agentic read-only interface to an institutional contract database — built on the dentialMind platform — can provide secure, auditable, and contextually rich data retrieval that outperforms traditional search, while demonstrating viable integration patterns for a university-wide agentic service ecosystem.** 

## **Scope and constraints** 

- 0.5 FTE over ~10 months (≈650 hours) 

- **Timeline:** March 2026 – December 2026 

- **System:** Contract DB (read-only access) 

- **Platform:** ConfidentialMind as primary; integration points to other university agentic platforms 

- **Boundary:** No write operations. The agent retrieves, summarizes, cross-references, and explains. 

## **Phase plan** 

## **Phase 1: Domain mapping & platform onboarding (Mar – Apr 2026)** 

**Goal:** Understand the contract data landscape and establish a working agent on ConfidentialMind. 

**Tasks:** - Map the Contract DB: schema, data types, existing query interfaces, access control model, and data sensitivity classifications - Identify real user needs through stakeholder interviews (research services, legal, finance, faculty) — what do people struggle to find or understand? - Catalogue 15–20 representative retrieval tasks: simple lookups (“when does contract X expire?”), complex searches (“all EU-funded contracts with data processing clauses expiring in 2026”), crossreferencing (“which active contracts involve partner Y across multiple faculties?”), summarization (“summarize the IP terms across our industry partnerships”) - Set up ConfidentialMind environment: connector model, RAG capabilities, access control, policy enforcement - Implement a baseline Contract DB connector with read-only credentials and scoped access - Establish a sandboxed test environment with anonymized or synthetic contract data 

**Deliverables:** - Contract DB system map with sensitivity annotations - User needs analysis and task catalogue with difficulty/sensitivity ratings - Working baseline connector on ConfidentialMind - 

2 

Literature review: agentic data retrieval, RAG for structured databases, data minimization, agentic platform architectures 

## **Phase 2: Retrieval strategies & data safeguards (May – Jul 2026)** 

**Goal:** Build and compare retrieval approaches, with data minimization and access control as firstclass concerns. 

## **Tasks:** 

_Retrieval architecture (May–Jun):_ - Implement multiple retrieval strategies on ConfidentialMind: - **Direct structured query:** agent translates natural language to database queries (SQL/API) - **RAG over contract documents:** agent retrieves relevant contract text chunks, synthesizes answers - **Hybrid:** structured query for metadata + RAG for contract content/clauses - Handle complex searches: multi-hop queries requiring joins, temporal reasoning (expiration, renewal), aggregation (“how many contracts with budget over €100k?”) - Implement summarization: digest contract terms, compare clauses across contracts, generate overviews 

_Data safeguards (Jun–Jul):_ - Access-scoped retrieval: agent respects user roles (faculty sees own contracts, research services sees broader scope, legal sees everything) - Data minimization strategies: narrow queries, staged retrieval (summary first, detail on request), summarization guards - Audit logging: every query, what data was retrieved, what was surfaced, under what access scope - Policy-as-code: encode access rules and data handling policies as machine-checkable constraints 

**Deliverables:** - Working retrieval agent with multiple strategies - Access control and data minimization implementation - Audit logging pipeline - Technical documentation of design decisions 

## **Phase 3: Integration & platform comparison (Aug – Sep 2026)** 

**Goal:** Connect the Contract DB agent to the emerging university agentic ecosystem and benchmark against alternatives. 

## **Tasks:** 

_Cross-system integration (Aug):_ - Identify integration points with other university agentic services - (M0/Publication DB, and others as available) - Implement integration patterns: **Agent-to-agent queries:** another agent requests contract information through a defined interface - **Federated retrieval:** cross-cutting questions (“all projects where Prof. X has both publications and active contracts”) requiring coordination across agents - Define a service interface for the Contract DB agent that other agents can consume - Address cross-system governance: whose access policies apply when agents share data? 

_Platform comparison (Sep):_ - Benchmark ConfidentialMind against at least one alternative approach (e.g., direct API agent with custom connectors, or another available platform) - Compare on: retrieval accuracy, latency, safeguard effectiveness, integration ease, auditability - Coordinate with M2 if the harness is available; contribute Contract DB scenarios 

3 

**Deliverables:** - Cross-system integration prototype (at minimum with M0/Publication DB) - Service interface specification - Platform comparison results - Contributed scenarios to M2 harness 

## **Phase 4: Evaluation & thesis (Oct – Dec 2026)** 

**Goal:** Systematic evaluation and thesis completion. 

## **Tasks:** 

- _Evaluation (Oct):_ - Evaluate across the task catalogue: **Accuracy:** correctness and completeness of answers - **Retrieval strategy comparison:** which approach works best for which task types? - **Data safeguards:** do access controls hold? Does minimization reduce exposure without degrading utility? - **Auditability:** can a reviewer reconstruct what was accessed and why? - **User feedback:** qualitative assessment from stakeholders - Evaluate integration patterns: correctness, consistency, governance overhead, robustness - Analyze platform comparison 

_Thesis writing (Nov–Dec):_ - Ch 1: Introduction and motivation - Ch 2: Background (agentic retrieval, RAG, data governance, agentic platforms, multi-agent integration) - Ch 3: Design — architecture, retrieval strategies, safeguards, integration patterns - Ch 4: Implementation on ConfidentialMind, connector design, integration prototypes - Ch 5: Evaluation and results - Ch 6: Discussion — lessons for university-wide agentic ecosystem, limitations, future work - Package open-source artifacts 

**Deliverables:** - Complete master’s thesis - Open-source artifacts (connector, policy configs, interface spec, evaluation scenarios) - Workshop paper draft 

## **Key risks and mitigations** 

|Risk|Mitigation|
|---|---|
|Contract DB access delayed|Begin with synthetic/anonymized data; retroft|
||when access granted|
|ConfdentialMind limitations|Document as fndings; pull platform|
||comparison forward if needed|
|Integration partners (M0 etc.) not ready|Design interface speculatively; test with mock|
||services|
|Stakeholder engagement insufcient|Use existing documentation and support|
||tickets to infer common queries|
|Scope creep into write operations|Hard boundary: read-only throughout;|
||document extensions as future work|



## **Contribution summary** 

1. **A secure, auditable agentic retrieval interface** for an institutional database, with empirical comparison of retrieval strategies on real contract data 

4 

2. **Data safeguard patterns** — access-scoped retrieval, data minimization, policy-as-code, audit logging — demonstrated on ConfidentialMind 

3. **Integration patterns** for connecting institutional agentic services, with a defined service interface and cross-system governance approach 

4. **Platform evaluation** 

These feed into the broader agenda: safeguard patterns inform M3 and M4, integration patterns inform O5 and O6, and evaluation scenarios contribute to M2’s harness (Vu Truong). 

## **Key references** 

## **Supervisor’s manuscripts (must-read)** 

- Lovén, L. “Real-Time AI Service Economy: A Framework for Agentic Computing Across the Continuum.” IEEE TSC (manuscript). — Paper 1: polymatroidal model, integrator encapsulation. 

- Lovén, L. “Trustworthy Marketplace Architecture for Real-Time AI Service Economies.” IEEE TSC (manuscript). — Paper 2: credibility trilemma, governance constraints. 

- Lovén, L. et al. (2025). “Agentic Edge Intelligence: A Research Agenda.” UCC ’25. 

- Lovén, L. et al. (Eds.) (2025). “Large Language Models in the 6G-Enabled Computing Continuum.” [White paper]. 6G Research Visions No. 14. 

## **External references** 

- Yang, J. et al. (2024). “SWE-agent: Agent-Computer Interfaces Enable Automated Software Engineering.” NeurIPS 2024. 

- NIST AI Risk Management Framework 1.0 (2023). 

- SLSA v1.0 specification (Supply-chain Levels for Software Artifacts). 

- 

5 

