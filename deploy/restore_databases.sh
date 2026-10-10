#!/usr/bin/env bash
# Run on the CSC VM from the deploy/ directory, after copying deploy/dumps/.
# Recreates the accounts and the three CORA databases inside the db container.
set -euo pipefail
cd "$(dirname "$0")"
docker compose up -d db
until docker compose exec -T db pg_isready -U postgres >/dev/null 2>&1; do sleep 1; done
docker compose exec -T db psql -U postgres -q -f /dumps/roles.sql
for db in cora_db cora_app; do
  echo "Restoring $db ..."
  # --create recreates the database with its original owner, grants and
  # per-database account settings (e.g. read-only enforcement).
  docker compose exec -T db pg_restore -U postgres --create --dbname=postgres "/dumps/$db.dump"
done
# The audit ledger starts empty on the server: its events are chained and
# encrypted with the server's own keys (deploy/backend.env), so local test
# events signed with development keys must not be carried over. Structure,
# append-only triggers and grants are restored; no rows are.
echo "Creating an empty cora_audit ..."
docker compose exec -T db pg_restore -U postgres --create --schema-only --dbname=postgres /dumps/cora_audit.dump
docker compose exec -T db psql -U postgres -d cora_db -tAc \
  "select 'contract clauses restored: ' || count(*) from contract_clauses"
# Full-contract passages (scripts/ingest_full_text.py); 0 or an error means the
# local load was not run before dumping, so answers use labelled clauses only.
docker compose exec -T db psql -U postgres -d cora_db -tAc \
  "select 'full-text passages restored: ' || count(*) from contract_passages" || true
docker compose exec -T db psql -U postgres -d cora_audit -tAc \
  "select 'audit events (should be 0 on a new server): ' || count(*) from cora_audit.audit_events"
