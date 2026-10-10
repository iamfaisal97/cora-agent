"""Backfill ``metadata.expiration_date`` onto already-ingested contract clauses.

Why this exists
---------------
``app/retrieval/structured.py`` answers "expiring before" questions by
filtering on ``metadata.expiration_date``, but earlier ingestion runs never
wrote that key, so every date filter matched zero rows. ``ingest.py`` now
writes it; this script repairs existing rows without re-embedding.

Dates come from ``ingest.expiration_date`` (the same parser a fresh ingest
uses), applied to each contract's CUAD "Expiration Date-Answer" and copied onto
every clause row of that contract. ``metadata`` is merged, never replaced.

The application's credentials are read-only by design, so pass a
write-capable DSN for the role that owns ``contract_clauses``:

    uv run python scripts/backfill_expiration_dates.py \
        --database-url postgresql://OWNER:PASSWORD@localhost:5432/cora_db --dry-run
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ingest import _clean_text, _document_id, document_expiration_metadata  # noqa: E402


def planned_updates(csv_path: Path) -> dict[str, dict[str, str]]:
    updates: dict[str, dict[str, str]] = {}
    with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            filename = _clean_text(row.get("Filename"))
            expiry = document_expiration_metadata(row)
            if filename and expiry:
                updates[_document_id(filename)] = expiry
    return updates


async def backfill(database_url: str, csv_path: Path, *, dry_run: bool) -> int:
    import asyncpg

    updates = planned_updates(csv_path)
    connection = await asyncpg.connect(
        database_url.replace("postgresql+asyncpg://", "postgresql://", 1)
    )
    try:
        present = {
            row["document_id"]
            for row in await connection.fetch(
                "SELECT DISTINCT document_id FROM contract_clauses"
            )
        }
        applicable = {doc: value for doc, value in updates.items() if doc in present}
        years = sorted(value["expiration_date"][:4] for value in applicable.values())
        print(f"Contracts in database            : {len(present)}")
        print(f"Contracts with a parseable expiry: {len(applicable)}")
        if years:
            print(f"Expiry years span                : {years[0]}–{years[-1]}")
        if dry_run:
            print("\n--dry-run: no changes written.")
            return 0
        updated = 0
        async with connection.transaction():
            for document_id, expiry in applicable.items():
                status = await connection.execute(
                    "UPDATE contract_clauses SET metadata = metadata || $2::jsonb "
                    "WHERE document_id = $1",
                    document_id,
                    json.dumps(expiry),
                )
                updated += int(status.rsplit(" ", 1)[-1])
        covered = await connection.fetchval(
            "SELECT count(DISTINCT document_id) FROM contract_clauses "
            "WHERE metadata ? 'expiration_date'"
        )
        print(f"\nUpdated {updated} clause row(s); {covered} contract(s) now carry an expiry date.")
        return 0
    finally:
        await connection.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database-url", default=os.getenv("INGEST_DATABASE_URL", ""))
    parser.add_argument("--csv", type=Path, default=Path("master_clauses.csv"))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if not args.database_url:
        parser.error("--database-url (or INGEST_DATABASE_URL) is required")
    return asyncio.run(backfill(args.database_url, args.csv, dry_run=args.dry_run))


if __name__ == "__main__":
    raise SystemExit(main())
