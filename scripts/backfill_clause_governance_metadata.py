"""Backfill governance metadata onto already-ingested contract clauses.

Why this exists
---------------
``app/retrieval/structured.py`` maps an unknown or missing ``sensitivity`` to
``-1`` and requires ``BETWEEN 0 AND <ceiling>``, so a clause without governed
``department``/``sensitivity`` metadata is excluded from every query. That is
deliberate — ungoverned rows must never widen a caller's scope — but earlier
runs of ``ingest.py`` never wrote those keys, leaving the bulk of the corpus
permanently unretrievable.

``ingest.py`` now always writes them. This script repairs rows that predate
that fix, without re-embedding (embeddings are untouched and re-running
ingestion would recompute thousands of vectors).

Assignments come from ``ingest.governance_metadata``, so this script and a
fresh ingest produce identical results for the same document.

Safety
------
* Only rows missing ``sensitivity`` are touched; existing governed rows keep
  their current department and sensitivity.
* ``metadata`` is merged (``||``), never replaced, so unrelated keys survive.
* Runs in one transaction and prints a before/after summary.
* ``--dry-run`` reports the planned change and writes nothing.

The application's own credentials are read-only by design, so pass a
write-capable DSN for the role that owns ``contract_clauses``:

    uv run python scripts/backfill_clause_governance_metadata.py \
        --database-url postgresql://OWNER:PASSWORD@localhost:5432/cora_db --dry-run
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ingest import GOVERNED_SENSITIVITY, governance_metadata  # noqa: E402


def _normalize(database_url: str) -> str:
    return database_url.replace("postgresql+asyncpg://", "postgresql://", 1)


async def backfill(database_url: str, *, dry_run: bool) -> int:
    import asyncpg

    connection = await asyncpg.connect(_normalize(database_url))
    try:
        pending = await connection.fetch(
            """
            SELECT DISTINCT document_id
            FROM contract_clauses
            WHERE metadata ->> 'sensitivity' IS NULL
               OR metadata ->> 'department' IS NULL
            """
        )
        total = await connection.fetchval(
            """
            SELECT count(*) FROM contract_clauses
            WHERE metadata ->> 'sensitivity' IS NULL
               OR metadata ->> 'department' IS NULL
            """
        )
        if not pending:
            print("Nothing to backfill: every clause already carries governance metadata.")
            return 0

        assignments = {
            row["document_id"]: governance_metadata(row["document_id"])
            for row in pending
        }
        spread = Counter(v["department"] for v in assignments.values())
        print(f"Documents needing metadata : {len(assignments)}")
        print(f"Clause rows to update      : {total}")
        print(f"Sensitivity to apply       : {GOVERNED_SENSITIVITY}")
        print("Department spread          :")
        for department, count in sorted(spread.items()):
            print(f"    {department:18} {count} document(s)")

        if dry_run:
            print("\n--dry-run: no changes written.")
            return 0

        updated = 0
        async with connection.transaction():
            for document_id, governance in assignments.items():
                status = await connection.execute(
                    """
                    UPDATE contract_clauses
                    SET metadata = metadata || $2::jsonb
                    WHERE document_id = $1
                      AND (metadata ->> 'sensitivity' IS NULL
                           OR metadata ->> 'department' IS NULL)
                    """,
                    document_id,
                    json.dumps(governance),
                )
                updated += int(status.rsplit(" ", 1)[-1])

        remaining = await connection.fetchval(
            "SELECT count(*) FROM contract_clauses WHERE metadata ->> 'sensitivity' IS NULL"
        )
        print(f"\nUpdated {updated} clause row(s).")
        print(f"Rows still missing sensitivity: {remaining}")
        return 0
    finally:
        await connection.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--database-url",
        default=os.getenv("INGEST_DATABASE_URL", ""),
        help="Write-capable DSN for the database owning contract_clauses.",
    )
    parser.add_argument("--dry-run", action="store_true", help="Report without writing.")
    args = parser.parse_args()
    if not args.database_url:
        parser.error("--database-url (or INGEST_DATABASE_URL) is required")
    return asyncio.run(backfill(args.database_url, dry_run=args.dry_run))


if __name__ == "__main__":
    raise SystemExit(main())
