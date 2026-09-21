# Authoritative audit store

This package is deliberately separate from Langfuse telemetry and from the
institutional contract database. Langfuse is the privacy-preserving operational
monitoring surface; this dedicated PostgreSQL ledger is the compliance system
of record.

## Provisioning boundary

1. Create a separate PostgreSQL database and separate login/group roles outside
   application startup. The migrations recognize `cora_audit_writer`,
   `cora_audit_reader`, and `cora_audit_exporter` when they already exist; they
   never create credentials or embed passwords.
2. Run `migrations/001_create_audit_ledger.sql`, followed by
   `migrations/002_complete_layer9_storage.sql`, as a migration owner that is
   not the runtime writer.
3. Set `AUDIT_DATABASE_URL` to the dedicated writer login. It must target a
   different database and username than `DATABASE_URL`.
4. Configure distinct event-HMAC, artifact-encryption, anchor-HMAC, and Critic
   integrity keys and identifiers. Historical keys must remain available in an
   approved key manager after rotation.
5. Configure independently controlled absolute paths for
   `AUDIT_ANCHOR_DIRECTORY` and `AUDIT_ARCHIVE_DIRECTORY`.
6. Run the opt-in verification:

   ```bash
   RUN_AUDIT_POSTGRES_INTEGRATION=1 uv run pytest -m audit_integration -v
   ```

The runtime initializer rejects missing Layer 9 tables and privileges,
ownership, superuser/create capabilities, and forbidden historical mutation
privileges. Database triggers enforce append-only events/artifacts/anchors/
exports and guarded state transitions for review requests and checkpoints.

## Implemented controls

- Versioned immutable event envelopes with per-trace sequencing, idempotency,
  HMAC-SHA-256 linkage, and deterministic verification.
- Fail-closed workflow persistence before routing and before returning terminal
  responses.
- AES-256-GCM protected evidence, drafts, verdicts, responses, review decisions,
  bundles, and checkpoints.
- Independently stored signed chain-head manifests. Query, export, and recovery
  require the external manifest to match its database copy.
- Explicit application roles for event reads, artifact reads, exports, review
  assignment/decisions, resumption, archival, and recovery verification.
- Authorized audit bundles outside the contract-retrieval registry, encrypted
  archives, and indefinite no-delete retention.
- Durable human-review queueing. Approval permits only a fresh workflow rerun;
  it can never directly publish the prior draft.
- Authorization-revalidated resumption with an exclusive, expiring lease,
  bounded crash recovery, fresh Planner/Governance execution, and checkpoint
  consumption only after the replacement workflow completes durably.

Layer 9 code and both database migrations were live-verified on 10 September
2026. Production enablement still requires infrastructure owners to provision
TLS, encrypted PostgreSQL/backup storage, independently controlled
anchor/archive mounts, production keys, retention approval, and a documented
recovery drill.
