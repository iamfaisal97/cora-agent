"""Load CUAD's full contract texts as searchable passages (contract_passages).

The clause table holds only the ~13 passages per contract that CUAD's
annotators labelled. Questions about anything else (payment terms,
confidentiality, force majeure, indemnification) therefore found nothing.
This script splits each full contract into overlapping passages, embeds them,
and stores them beside the clauses with the same governance metadata, so
retrieval can fall back to the full text while labelled clauses stay the
precise first source.

Run once with a database account that may create tables (the table owner):

    INGEST_DATABASE_URL=postgresql://postgres:...@localhost:5432/cora_db \\
    uv run python scripts/ingest_full_text.py --txt-dir tmp/cuad/CUAD_v1/full_contract_txt

Resumable: contracts whose passages are already stored are skipped.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import logging
import os
import re
import sys
import unicodedata
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import ingest  # noqa: E402  (shares document IDs, .env loading and embedding client)

LOGGER = logging.getLogger("cora.ingest_full_text")
TABLE_NAME = "contract_passages"
PASSAGE_CLAUSE_TYPE = "Full Contract Text"
SOURCE_COLUMN = "full_contract_txt"
# Passage IDs must never collide with clause IDs: citations and evidence
# de-duplication key on the row ID across both tables.
FIRST_PASSAGE_ID = 1_000_000
PASSAGE_CHARS = 1_100
OVERLAP_CHARS = 150

SCHEMA_SQL = f"""
CREATE EXTENSION IF NOT EXISTS vector;

CREATE SEQUENCE IF NOT EXISTS {TABLE_NAME}_id_seq START WITH {FIRST_PASSAGE_ID};

CREATE TABLE IF NOT EXISTS {TABLE_NAME} (
    id BIGINT PRIMARY KEY DEFAULT nextval('{TABLE_NAME}_id_seq')
        CHECK (id >= {FIRST_PASSAGE_ID}),
    document_id TEXT NOT NULL,
    filename TEXT NOT NULL,
    document_name TEXT,
    clause_type TEXT NOT NULL DEFAULT '{PASSAGE_CLAUSE_TYPE}',
    clause_text TEXT NOT NULL,
    answer_label TEXT,
    source_row INTEGER NOT NULL,
    source_column TEXT NOT NULL DEFAULT '{SOURCE_COLUMN}',
    metadata JSONB NOT NULL,
    embedding vector(1024) NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    search_vector tsvector
        GENERATED ALWAYS AS (to_tsvector('english', clause_text)) STORED,
    UNIQUE (document_id, source_row)
);

ALTER SEQUENCE {TABLE_NAME}_id_seq OWNED BY {TABLE_NAME}.id;

CREATE INDEX IF NOT EXISTS {TABLE_NAME}_document_idx ON {TABLE_NAME} (document_id);
CREATE INDEX IF NOT EXISTS {TABLE_NAME}_metadata_idx ON {TABLE_NAME} USING GIN (metadata);
CREATE INDEX IF NOT EXISTS {TABLE_NAME}_search_idx ON {TABLE_NAME} USING GIN (search_vector);

GRANT SELECT ON {TABLE_NAME} TO cora_readonly;
"""


@dataclass(frozen=True)
class Passage:
    ordinal: int
    char_start: int
    char_end: int
    text: str


def _match_key(filename: str) -> str:
    """Compare CSV and .txt names ignoring extension, accents and punctuation.

    The two CUAD file lists differ in "&", "'", trailing spaces and Unicode
    composition (LECLANCHÉ), never in the letters and digits themselves.
    """
    stem = os.path.splitext(filename)[0]
    ascii_stem = unicodedata.normalize("NFKD", stem).encode("ascii", "ignore").decode()
    return re.sub(r"[^0-9a-z]", "", ascii_stem.lower())


def map_text_files(csv_path: Path, txt_dir: Path) -> dict[str, tuple[str, Path]]:
    """Return document_id -> (CSV filename, .txt path) for every contract."""
    by_key: dict[str, list[Path]] = {}
    for path in txt_dir.glob("*.txt"):
        by_key.setdefault(_match_key(path.name), []).append(path)
    mapping: dict[str, tuple[str, Path]] = {}
    with csv_path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            # Same normalisation as ingest.py, whose document IDs hash the
            # whitespace-collapsed name ("Agreement  .PDF" -> "Agreement .PDF").
            filename = ingest._clean_text(row["Filename"])
            matches = by_key.get(_match_key(filename), [])
            if len(matches) != 1:
                raise RuntimeError(
                    f"Expected exactly one full text for {filename!r}; found {len(matches)}"
                )
            mapping[ingest._document_id(filename)] = (filename, matches[0])
    return mapping


def _units(text: str, size: int) -> list[tuple[int, int]]:
    """Split text into (start, end) spans no longer than ``size``.

    Paragraphs first, then sentences, then words, so a passage rarely cuts a
    sentence in half.
    """
    spans: list[tuple[int, int]] = []
    for paragraph in re.finditer(r"\S(?:.*?\S)?(?=\s*\n\s*\n|\s*$)", text, re.DOTALL):
        start, end = paragraph.span()
        if end - start <= size:
            spans.append((start, end))
            continue
        for sentence in re.finditer(r"\S.*?(?:[.;:](?=\s)|$)", text[start:end], re.DOTALL):
            s_start, s_end = start + sentence.start(), start + sentence.end()
            while s_end - s_start > size:
                cut = text.rfind(" ", s_start, s_start + size)
                cut = cut if cut > s_start else s_start + size
                spans.append((s_start, cut))
                s_start = cut
                while s_start < s_end and text[s_start].isspace():
                    s_start += 1
            if s_end > s_start:
                spans.append((s_start, s_end))
    return spans


def split_passages(
    text: str, size: int = PASSAGE_CHARS, overlap: int = OVERLAP_CHARS
) -> list[Passage]:
    """Group consecutive spans into passages of about ``size`` characters.

    Each passage after the first starts ``overlap`` characters before the end
    of the previous one (at a word boundary), so a sentence spanning two
    passages is still found whole in one of them.
    """
    passages: list[Passage] = []
    spans = _units(text, size)
    index = 0
    while index < len(spans):
        start = spans[index][0]
        end = spans[index][1]
        index += 1
        while index < len(spans) and spans[index][1] - start <= size:
            end = spans[index][1]
            index += 1
        if passages and overlap:
            back = max(passages[-1].char_start, start - overlap)
            space = text.find(" ", back, start)
            if space != -1 and start - space <= overlap:
                start = space + 1
        body = " ".join(text[start:end].replace("\xa0", " ").split())
        if body:
            passages.append(Passage(len(passages), start, end, body))
    return passages


def _embedding_text(document_name: str, passage: Passage) -> str:
    # The embedding model reads at most 512 tokens; the stored passage is
    # complete, only this input is bounded (shortened further on overflow).
    return f"Document: {document_name}\nContract text: {passage.text}"


async def _document_metadata(connection) -> dict[str, tuple[str | None, dict]]:
    """Governance and identity metadata already stored for each contract."""
    rows = await connection.fetch(
        """
        SELECT DISTINCT ON (document_id) document_id, document_name, metadata
        FROM contract_clauses
        ORDER BY document_id, (clause_type = 'Document Name') DESC, id
        """
    )
    result = {}
    for row in rows:
        metadata = row["metadata"]
        if isinstance(metadata, str):
            metadata = json.loads(metadata)
        result[row["document_id"]] = (row["document_name"], metadata)
    return result


async def ingest_passages(args: argparse.Namespace) -> None:
    mapping = map_text_files(Path(args.csv), Path(args.txt_dir))
    LOGGER.info("Matched %d contracts to their full texts", len(mapping))
    if args.dry_run:
        counts = []
        for _document_id, (_filename, path) in mapping.items():
            counts.append(len(split_passages(path.read_text(encoding="utf-8", errors="replace"))))
        LOGGER.info("Dry run: %d passages (max %d per contract)", sum(counts), max(counts))
        return

    database_url = os.getenv("INGEST_DATABASE_URL") or ingest._required_env("DATABASE_URL")
    api_key = ingest._required_env("EMBEDDING_API_KEY")
    base_url = ingest._required_env("EMBEDDING_BASE_URL")
    model = ingest._env("EMBEDDING_MODEL", "embedding-model-sxnzy") or "embedding-model-sxnzy"
    dimensions = int(ingest._env("EMBEDDING_DIMENSIONS", "1024") or "1024")

    connection = await ingest._connect(database_url)
    try:
        await connection.execute(SCHEMA_SQL)
        stored = await _document_metadata(connection)
        done = {
            row["document_id"]
            for row in await connection.fetch(
                f"SELECT DISTINCT document_id FROM {TABLE_NAME}"
            )
        }
        todo = [doc for doc in mapping if doc not in done]
        if args.limit_docs:
            todo = todo[: args.limit_docs]
        LOGGER.info("%d contracts already loaded; %d to load", len(done), len(todo))

        for position, document_id in enumerate(todo, start=1):
            filename, path = mapping[document_id]
            if document_id not in stored:
                raise RuntimeError(f"No clause metadata stored for {filename!r}")
            document_name, clause_metadata = stored[document_id]
            # Same governance labels as the contract's clauses, so every access
            # filter treats the full text exactly like the clauses.
            metadata_base = {
                key: value
                for key, value in clause_metadata.items()
                if key in {"dataset", "parties", "department", "sensitivity", "expiration_date"}
            }
            passages = split_passages(path.read_text(encoding="utf-8", errors="replace"))
            label = document_name or filename
            vectors: list[list[float]] = []
            for batch_start in range(0, len(passages), args.embedding_batch_size):
                batch = passages[batch_start : batch_start + args.embedding_batch_size]
                vectors += await asyncio.to_thread(
                    ingest._request_embeddings_resilient,
                    [_embedding_text(label, passage) for passage in batch],
                    api_key=api_key,
                    base_url=base_url,
                    model=model,
                    expected_dimensions=dimensions,
                    timeout=args.timeout,
                    retries=args.retries,
                )
            rows = [
                (
                    document_id,
                    filename,
                    document_name,
                    passage.text,
                    passage.ordinal,
                    json.dumps(
                        {
                            **metadata_base,
                            "source": SOURCE_COLUMN,
                            "char_start": passage.char_start,
                            "char_end": passage.char_end,
                        }
                    ),
                    ingest._vector_literal(vector),
                )
                for passage, vector in zip(passages, vectors, strict=True)
            ]
            async with connection.transaction():
                await connection.executemany(
                    f"""
                    INSERT INTO {TABLE_NAME}
                        (document_id, filename, document_name, clause_text,
                         source_row, metadata, embedding)
                    VALUES ($1, $2, $3, $4, $5, $6::jsonb, $7::vector)
                    ON CONFLICT (document_id, source_row) DO NOTHING
                    """,
                    rows,
                )
            LOGGER.info(
                "[%d/%d] %s: %d passages", position, len(todo), label[:60], len(rows)
            )
        total = await connection.fetchval(f"SELECT count(*) FROM {TABLE_NAME}")
        contracts = await connection.fetchval(
            f"SELECT count(DISTINCT document_id) FROM {TABLE_NAME}"
        )
        LOGGER.info("Done: %d passages for %d contracts", total, contracts)
    finally:
        await connection.close()


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--txt-dir", required=True, help="CUAD_v1/full_contract_txt")
    parser.add_argument("--csv", default=str(ROOT / "master_clauses.csv"))
    parser.add_argument("--dry-run", action="store_true", help="match and split only")
    parser.add_argument("--limit-docs", type=int, default=0)
    parser.add_argument("--embedding-batch-size", type=int, default=32)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--retries", type=int, default=4)
    return parser.parse_args()


def main() -> int:
    ingest.load_dotenv()
    logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"), format="%(levelname)s %(message)s")
    asyncio.run(ingest_passages(_parse_args()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
