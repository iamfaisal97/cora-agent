# CORA Agent

CORA is a governance-first, evidence-grounded contract intelligence agent. The
presentation client lives in `frontend/`; the FastAPI application and LangGraph
workflow live in `app/`.

## Run the authenticated backend

1. Configure the `OIDC_*` values in the root `.env` from the institutional
   identity provider. The API remains fail-closed while `OIDC_ENABLED=false`.
2. Start the backend:

   ```bash
   uv run cora-agent
   ```

3. In another terminal, start the UI:

   ```bash
   cd frontend
   npm install
   npm run dev
   ```

4. Open `http://127.0.0.1:3000`.

The browser calls a same-origin Next.js proxy, which accepts only an OIDC Bearer
token and forwards it to FastAPI. FastAPI verifies the institutional issuer,
audience, asymmetric signature, tenant, MFA, roles, and department before it
constructs `UserContext` and invokes `app.graph.workflow.invoke_workflow()`.
The provider-specific browser sign-in/session integration is intentionally not
implemented until the institutional OIDC client configuration is selected.

## Verification

```bash
uv run --no-sync pytest -q
cd frontend && npm run typecheck && npm run build
```
