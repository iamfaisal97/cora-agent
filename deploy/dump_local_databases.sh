#!/usr/bin/env bash
# Run on YOUR MACHINE. Exports the PostgreSQL accounts and the three CORA
# databases into deploy/dumps/ for transfer to the CSC VM.
# The dumps contain contract data and password hashes: never commit them.
set -euo pipefail
out="$(cd "$(dirname "$0")" && pwd)/dumps"
mkdir -p "$out"
# Accounts (cora_readonly, cora_app_runtime, ...) with their settings, minus
# the superuser, which the database container creates itself.
sudo -u postgres pg_dumpall --roles-only \
  | grep -vE '^(CREATE|ALTER) ROLE postgres[ ;]' > "$out/roles.sql"
for db in cora_db cora_app cora_audit; do
  sudo -u postgres pg_dump --format=custom --dbname="$db" > "$out/$db.dump"
done
ls -lh "$out"
echo "Done. Copy deploy/dumps/ to the VM (see deploy/README.md)."
