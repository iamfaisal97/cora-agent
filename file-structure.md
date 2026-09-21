cora-agent/
├── app/
│   ├── api/                    # 1. User Interface Layer (FastAPI Routers)
│   │   ├── dependencies.py     # Endpoint-level dependency injection
│   │   └── routes/
│   │       ├── chat.py         # Conversational endpoints
│   │       └── admin.py        # System/Audit endpoints
│   │
│   ├── auth/                   # 2. Authentication & Access Layer
│   │   ├── sso.py              # Single Sign-On integration
│   │   └── rbac.py             # Role-based access control logic
│   │
│   ├── graph/                  # LangGraph Multi-Agent Workflows
│   │   ├── state.py            # LangGraph state definition (TypedDict/Pydantic)
│   │   ├── workflow.py         # Graph compilation and edge definitions
│   │   └── nodes/              
│   │       ├── planner.py      # 3. Planner Agent
│   │       ├── writer.py       # 7. Writer Agent
│   │       └── critic.py       # 8. Critic / Verifier Agent
│   │
│   ├── governance/             # 4. Governance Enforcement Layer
│   │   ├── policy_engine.py    # Policy-as-code evaluation
│   │   └── risk_classifier.py  # Risk level categorization
│   │
│   ├── retrieval/              # 5. Retrieval & Tool Layer
│   │   ├── structured.py       # SQL filtering and metadata search
│   │   ├── semantic.py         # Vector similarity search (pgvector)
│   │   └── tools.py            # Deterministic functions for agents
│   │
│   ├── evidence/               # 6. Evidence Assembly Layer
│   │   └── assembler.py        # Packages retrieved docs & enforces grounding
│   │
│   ├── observability/          # 9. Audit & Observability Layer
│   │   ├── logger.py           # Standardized logging configurations
│   │   └── traces.py           # OpenTelemetry/Execution trace hooks
│   │
│   ├── memory/                 # 10. Memory Layer
│   │   └── session.py          # Mem0 integration for context continuity
│   │
│   ├── core/                   # Application Core & Infrastructure
│   │   ├── config.py           # Environment variables (Pydantic BaseSettings)
│   │   ├── database.py         # PostgreSQL connection pooling
│   │   └── exceptions.py       # Global exception handlers
│   │
│   └── main.py                 # FastAPI application entrypoint
│
├── tests/                      # Unit and integration tests
├── scripts/                    # Linux bash scripts (e.g., setup.sh, run.sh)
├── pyproject.toml              # Modern Python dependency management
├── .env.example                # Template for environment variables
└── README.md                   # Comprehensive system documentation