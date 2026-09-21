# Layer 9 audit operations

These controls apply to the separate `cora_audit` database and independently
managed anchor/archive mounts. They must never be run against the institutional
contract database.

## Access and encryption

- The application uses the dedicated `cora_audit_writer` login. Connection
  initialization rejects superuser, ownership, database/schema creation, and
  historical mutation privileges.
- Reviewer and exporter APIs must construct `AuditPrincipal` only after SSO/MFA
  verification. Application services reject unauthorized or incorrectly scoped
  principals before database reads.
- Sensitive evidence, drafts, decisions, final responses, bundles, and
  checkpoints are encrypted with AES-256-GCM. Encryption keys and historical
  key versions belong in the institutional secret manager, never `.env` in
  production.
- PostgreSQL volume, backups, anchor mount, and archive mount require
  infrastructure-level encryption at rest and TLS in transit.

## Retention and legal hold

- Current policy is indefinite retention. Application code exposes no deletion
  operation and database triggers reject mutation of events, artifacts, anchors,
  and export records.
- Do not introduce deletion until Legal/Records Management approves retention
  periods, legal-hold overrides, destruction authorization, and proof-of-
  destruction procedures.

## Backup

1. Take encrypted PostgreSQL physical backups or `pg_dump --format=custom` using
   a dedicated backup role and an approved secret-injection mechanism.
2. Back up the external anchor and encrypted archive mounts independently.
3. Record backup object digests, timestamps, database WAL position, and key IDs
   in the institutional backup inventory.
4. Never place passwords on command lines or in shell history.

## Recovery drill

1. Restore into an isolated recovery database using a non-runtime administrator.
2. Restore external anchor manifests and archived ciphertext independently.
3. Configure temporary reader credentials; do not point production writers at
   the recovery environment.
4. Run chain verification for every trace against its latest external anchor.
5. Decrypt a controlled sample with historical artifact keys and verify plaintext
   digests.
6. Reconcile event, artifact, review, checkpoint, and export counts with the
   backup inventory. Any mismatch is an incident and blocks promotion.
7. Record and approve the recovery report before returning the store to service.

Use `AuditRecoveryService.verify_restored_trace()` for steps 4 and 5. It checks
the restored HMAC event chain against the independently restored external
anchor, requires an identical database anchor copy, authenticates every linked
ciphertext, and verifies each plaintext digest.

## Human review and resumption

- `HumanReviewService` performs authorized assignment and records encrypted
  decisions. Approval changes a checkpoint to `authorized`; it never publishes
  the reviewed draft.
- `CheckpointResumptionService.resume()` requires a freshly verified
  `UserContext`, clears prior effective scope and evidence, claims an expiring
  lease, and invokes a new canonical workflow from Planner and Governance.
- Known failures release the lease. A process crash leaves a bounded lease that
  can be reclaimed only after expiration. Successful reruns consume the
  checkpoint and re-anchor the source trace.

## Export and archive

- Construct `AuditPrincipal` only from verified Auth-layer claims. Audit bundle
  export is an administrative service and must never be added to the contract
  retrieval tool registry.
- `AuditExportService` requires a valid external anchor and matching database
  copy, exports one authenticated trace bundle, encrypts it, records the export,
  and refreshes the chain-head anchor.
- `AuditArchiveService` writes only encrypted bundles, records the archive
  action, and refreshes the anchor again. Archive storage must be encrypted and
  independently access controlled.

## Outage behavior

- Required audit append, artifact encryption/storage, or external anchoring
  failure prevents workflow publication and should surface as an HTTP 503 when
  the API layer exists.
- Langfuse remains non-authoritative and its outage must not change governance,
  routing, or publication behavior.
