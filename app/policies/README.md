# Policy control plane

This package implements the pre-UI policy lifecycle without granting the agent
write access to institutional contract data.

## Security boundaries

- `cora_policy_writer` may read and append only inside `cora_policy`; it must not
  own the schema or tables and must have no mutation privilege on
  `contract_clauses`.
- `cora_policy_runtime` uses a read-only session and may read only candidates,
  minimized approval records, and activations. It cannot read uploaded PDFs,
  extracted pages, chunks, or encrypted reviewer reasons.
- Uploaded PDFs, extracted page text, chunk text, and reviewer reasons are
  encrypted with AES-256-GCM. Policy candidates are HMAC-SHA-256 sealed.
- The LLM drafts candidates only. Deterministic validation, a different human
  reviewer, and a different policy administrator are required before activation.
- When authoritative auditing is required, the activation authorization event
  must be durably appended before the repository activation transaction runs.

## Lifecycle

1. `PolicyControlPlane.upload_pdf` accepts only bounded text-native PDFs and
   stores encrypted source bytes.
2. `parse_document` performs strict page-aware text extraction. Image-only PDFs
   fail with an explicit OCR-required error; OCR and DOCX are deferred.
3. `index_document` creates deterministic overlapping chunks, obtains 1024-
   dimensional embeddings, and stores encrypted text plus pgvector embeddings.
4. `compile_candidate` asks the configured LLM for strict RBAC candidate data,
   validates roles/departments against the identity catalog, records conflicts,
   binds source chunk IDs, and seals the result.
5. `review_candidate` records one independent human approval or rejection.
6. `activate_candidate` requires a third authorized actor, persists the required
   audit authorization, and appends one serially ordered immutable activation.
7. `load_effective_policy` verifies the newest approved candidate before
   Governance uses it. Production fails closed if no valid active policy exists.

## Provisioning

Create non-owner login roles `cora_policy_writer` and `cora_policy_runtime`, then
run `migrations/001_create_policy_store.sql` as a migration owner against the
same database that contains `contract_clauses`. Rerun the migration after role
creation so its conditional grants are applied. Use distinct TLS database URLs
for both roles in production.

Development may use the validated YAML bootstrap policy. Production requires:

```text
POLICY_REPOSITORY_REQUIRED=true
POLICY_ALLOW_YAML_FALLBACK=false
POLICY_DATABASE_SSL_MODE=require
```

The future Auth/API layer must be the only component allowed to construct
`PolicyAdminPrincipal`; browser input must never directly set its roles or
`is_authorized` flag.

