#!/usr/bin/env python3
"""Ingest CUAD clause annotations into PostgreSQL + pgvector.

The CUAD ``master_clauses.csv`` file is a wide table: each source document is
one row, and each clause category is a column pair. The base column (e.g.
``Termination For Convenience``) holds the extracted contract language as a
list of text spans; the ``*-Answer`` column holds only CUAD's normalized
answer (``Yes``, a date such as ``7/27/97``, ``perpetual``). The contract
language is stored as ``clause_text`` because it is what the Writer quotes and
what search embeds; the normalized answer is kept in ``answer_label``. This
script normalizes the table to one row per populated answer, embeds the clause
text through an OpenAI-compatible gateway, and upserts the results into
``contract_clauses``.

The script is intentionally separate from the application runtime. Ingestion
requires a database credential with write access; the application should use a
separate read-only credential after ingestion.

Examples:
    python ingest.py --dry-run
    python ingest.py --csv master_clauses.csv

Required environment variables for a real run:
    DATABASE_URL=postgresql+asyncpg://user:password@host:5432/database
    DATABASE_READONLY=false
    EMBEDDING_API_KEY=...
    EMBEDDING_BASE_URL=https://gateway.example/v1

Optional environment variables:
    EMBEDDING_MODEL=embedding-model-sxnzy
    EMBEDDING_DIMENSIONS=1024
    EMBEDDING_BATCH_SIZE=32
    INGESTION_BATCH_SIZE=500
    CUAD_CSV_PATH=master_clauses.csv
"""

from __future__ import annotations

import argparse
import ast
import asyncio
import calendar
import csv
import hashlib
import json
import logging
import os
import re
import sys
import time
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, Sequence
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

try:
    from dotenv import load_dotenv
except ImportError:  # Keep --dry-run usable before project dependencies are installed.
    def load_dotenv() -> None:
        env_path = Path(".env")
        if not env_path.is_file():
            return
        for raw_line in env_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip().removeprefix("export ")
            value = value.strip().strip("\"'")
            os.environ.setdefault(key, value)


LOGGER = logging.getLogger("cora.ingest")
TABLE_NAME = "contract_clauses"
ANSWER_SUFFIX = re.compile(r"\s*-\s*Answer\s*$", re.IGNORECASE)
PLACEHOLDER_VALUES = {"", "[]", "{}", "none", "null", "no"}


SCHEMA_SQL = f"""
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS {TABLE_NAME} (
    id BIGSERIAL PRIMARY KEY,
    document_id TEXT NOT NULL,
    filename TEXT NOT NULL,
    document_name TEXT,
    clause_type TEXT NOT NULL,
    clause_text TEXT NOT NULL,
    answer_label TEXT,
    source_row INTEGER NOT NULL,
    source_column TEXT NOT NULL,
    metadata JSONB NOT NULL DEFAULT '{{}}'::jsonb,
    embedding vector(1024) NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (document_id, source_column, source_row)
);

CREATE INDEX IF NOT EXISTS contract_clauses_document_idx
    ON {TABLE_NAME} (document_id);

CREATE INDEX IF NOT EXISTS contract_clauses_clause_type_idx
    ON {TABLE_NAME} (clause_type);

CREATE INDEX IF NOT EXISTS contract_clauses_filename_idx
    ON {TABLE_NAME} (filename);

CREATE INDEX IF NOT EXISTS contract_clauses_metadata_idx
    ON {TABLE_NAME} USING GIN (metadata);
"""


@dataclass(frozen=True)
class ClauseRecord:
    document_id: str
    filename: str
    document_name: str | None
    clause_type: str
    clause_text: str
    answer_label: str | None
    source_row: int
    source_column: str
    metadata: dict[str, Any]


def _env(name: str, default: str | None = None) -> str | None:
    value = os.getenv(name, default)
    return value.strip() if value is not None else None


def _required_env(name: str) -> str:
    value = _env(name)
    if not value:
        raise RuntimeError(f"Missing required environment variable: {name}")
    return value


def _is_placeholder(value: str) -> bool:
    return value.strip().lower() in PLACEHOLDER_VALUES


def _clean_text(value: str | None) -> str:
    if value is None:
        return ""
    return " ".join(value.replace("\xa0", " ").split())


def _document_id(filename: str) -> str:
    """Create a stable ID without exposing the full filename as an identifier."""
    return hashlib.sha256(filename.encode("utf-8")).hexdigest()[:32]


# Governance metadata is mandatory for retrieval: app/retrieval/structured.py
# maps an unknown or missing 'sensitivity' to -1 and excludes the row rather
# than silently widening the caller's scope. Rows ingested without these keys
# are therefore invisible to every user, so ingestion must always supply them.
# Department names are drawn from app/governance/identity_catalog.yaml so that
# the roles defined in app/governance/policies.yaml actually match real rows.
GOVERNED_DEPARTMENTS: tuple[str, ...] = (
    "Finance",
    "Human Resources",
    "Legal",
    "Procurement",
    "Research",
)
GOVERNED_SENSITIVITY = "public"


def governance_metadata(document_id: str) -> dict[str, str]:
    """Assign stable governance metadata for one source document.

    The department is a deterministic function of ``document_id`` so every
    clause of a contract lands in the same department, and re-running
    ingestion or the backfill reproduces identical assignments.
    """
    digest = hashlib.sha256(f"department:{document_id}".encode("utf-8")).digest()
    index = int.from_bytes(digest[:8], "big") % len(GOVERNED_DEPARTMENTS)
    return {
        "department": GOVERNED_DEPARTMENTS[index],
        "sensitivity": GOVERNED_SENSITIVITY,
    }


EXPIRATION_ANSWER_COLUMN = "Expiration Date-Answer"
_CUAD_DATE = re.compile(
    r"^\s*(\d{1,2}|\[\s*\])\s*/\s*(\d{1,2}|\[\s*\])\s*/\s*(\d{4}|\d{2})\s*$"
)


def expiration_date(answer: str | None) -> str | None:
    """Return the ISO date a contract expires, for "expiring before" filters.

    app/retrieval/structured.py filters on ``metadata.expiration_date``. CUAD
    answers are m/d/yy(yy), "perpetual", relative text, or partly redacted
    ("[]/[]/2021", "07/[]/2003"). A redacted day or month resolves to the
    latest possible date, so a filter never claims a contract expires earlier
    than its text supports. Perpetual, relative or year-redacted answers
    return None and are simply not matched by date filters.
    """
    if not answer:
        return None
    match = _CUAD_DATE.match(answer.split(";")[0])
    if match is None:
        return None
    month_raw, day_raw, year_raw = match.groups()
    year = int(year_raw)
    if len(year_raw) == 2:
        year += 1900 if year >= 50 else 2000
    if not month_raw.isdigit():
        month, day = 12, 31
    else:
        month = int(month_raw)
        if not 1 <= month <= 12:
            return None
        day = int(day_raw) if day_raw.isdigit() else calendar.monthrange(year, month)[1]
    try:
        return date(year, month, day).isoformat()
    except ValueError:
        return None


def document_expiration_metadata(row: dict[str, str]) -> dict[str, str]:
    """Document-level expiry, copied onto every clause row of the contract."""
    expires = expiration_date(_clean_text(row.get(EXPIRATION_ANSWER_COLUMN)))
    return {"expiration_date": expires} if expires else {}


def _answer_columns(headers: Sequence[str]) -> list[tuple[str, str]]:
    """Return (answer-column, corresponding-base-column) pairs."""
    header_set = set(headers)
    pairs: list[tuple[str, str]] = []
    for header in headers:
        base = ANSWER_SUFFIX.sub("", header).strip()
        if base != header and base in header_set:
            pairs.append((header, base))
    if not pairs:
        raise ValueError("CSV contains no paired '*-Answer' columns")
    return pairs


def _first_value(row: dict[str, str], *columns: str) -> str | None:
    for column in columns:
        value = _clean_text(row.get(column))
        if value and not _is_placeholder(value):
            return value
    return None


OMITTED_MARKER = "<omitted>"
# Clause types whose normalized answer is the canonical, human-readable value.
# For Parties the base spans are loose name fragments ("Inktomi", "Microsoft",
# "MICROSOFT CORPORATION"), while the answer is the formatted party list.
NORMALIZED_PRIMARY_CLAUSE_TYPES = frozenset({"Parties"})


def _clause_spans(raw: str | None) -> list[str]:
    """Return the cleaned contract-language spans from a CUAD base column.

    Base columns are Python list literals of extracted spans. CUAD marks gaps
    inside a span with ``<omitted>``; render those as an ellipsis so the Writer
    never presents non-contiguous text as one continuous quotation.
    """
    if raw is None or not raw.strip():
        return []
    try:
        parsed = ast.literal_eval(raw)
    except (ValueError, SyntaxError):
        parsed = [raw]
    values = parsed if isinstance(parsed, list) else [parsed]
    spans: list[str] = []
    for value in values:
        span = _clean_text(str(value).replace(OMITTED_MARKER, " … "))
        if span and not _is_placeholder(span) and span not in spans:
            spans.append(span)
    return spans


def _clause_text(clause_type: str, answer: str, spans: Sequence[str]) -> str:
    """Build the clause text the Writer and search operate on.

    Prefer the verbatim contract language. When CUAD's normalized answer adds
    information the language does not state verbatim (for example a date or
    ``perpetual``), keep it alongside the language rather than instead of it.
    """
    if clause_type in NORMALIZED_PRIMARY_CLAUSE_TYPES or not spans:
        return answer
    text = " … ".join(spans)
    if answer.casefold() != "yes" and answer.casefold() not in text.casefold():
        text = f"{text} (Normalized answer: {answer})"
    return text


def _record_from_answer(
    row: dict[str, str], answer_column: str, base_column: str, source_row: int
) -> ClauseRecord | None:
    filename = _clean_text(row.get("Filename"))
    answer = _clean_text(row.get(answer_column))
    if not filename or not answer or _is_placeholder(answer):
        return None

    document_name = _first_value(row, "Document Name-Answer", "Document Name")
    parties = _first_value(row, "Parties-Answer", "Parties")
    clause_type = ANSWER_SUFFIX.sub("", answer_column).strip()
    clause_text = _clause_text(clause_type, answer, _clause_spans(row.get(base_column)))
    label = answer

    document_id = _document_id(filename)
    metadata: dict[str, Any] = {
        "dataset": "CUAD",
        "source": "master_clauses.csv",
        "parties": parties,
        "answer_column": answer_column,
        "base_column": base_column,
        **governance_metadata(document_id),
        **document_expiration_metadata(row),
    }
    return ClauseRecord(
        document_id=document_id,
        filename=filename,
        document_name=document_name,
        clause_type=clause_type,
        clause_text=clause_text,
        answer_label=label,
        source_row=source_row,
        source_column=answer_column,
        metadata=metadata,
    )


def read_clauses(path: Path) -> list[ClauseRecord]:
    """Read and normalize the wide CUAD CSV into clause-level records."""
    records: list[ClauseRecord] = []
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        headers = reader.fieldnames or []
        if "Filename" not in headers:
            raise ValueError("CSV must contain a Filename column")
        pairs = _answer_columns(headers)
        for source_row, row in enumerate(reader, start=2):
            for answer_column, base_column in pairs:
                record = _record_from_answer(row, answer_column, base_column, source_row)
                if record is not None:
                    records.append(record)
    return records


def _embedding_text(record: ClauseRecord) -> str:
    document = record.document_name or record.filename
    # The deployed E5 model has a 512-token context window. Keep the full
    # clause_text in PostgreSQL, but bound only the text sent for embedding.
    # The CUAD Parties field is deliberately omitted because it can be very
    # large and is not useful for clause-level semantic matching.
    prefix = (
        f"Clause type: {record.clause_type}\n"
        f"Document: {document}\n"
        "Clause text: "
    )
    max_chars = int(os.getenv("EMBEDDING_MAX_CHARS", "1400"))
    if max_chars <= len(prefix):
        raise ValueError("EMBEDDING_MAX_CHARS is too small for the embedding prefix")
    clause_budget = max_chars - len(prefix)
    clause = record.clause_text[:clause_budget]
    if len(record.clause_text) > clause_budget:
        clause = clause.rstrip() + " …"
    return prefix + clause


def _vector_literal(vector: Sequence[float]) -> str:
    return "[" + ",".join(format(float(value), ".10g") for value in vector) + "]"


def _embedding_endpoint(base_url: str) -> str:
    return base_url.rstrip("/") + "/embeddings"


def _request_embeddings(
    texts: Sequence[str], *, api_key: str, base_url: str, model: str,
    expected_dimensions: int, timeout: float, retries: int,
) -> list[list[float]]:
    payload = json.dumps({"model": model, "input": list(texts)}).encode("utf-8")
    request = Request(
        _embedding_endpoint(base_url),
        data=payload,
        method="POST",
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        },
    )

    last_error: Exception | None = None
    for attempt in range(retries + 1):
        try:
            with urlopen(request, timeout=timeout) as response:
                body = json.loads(response.read().decode("utf-8"))
            data = body.get("data")
            if not isinstance(data, list) or len(data) != len(texts):
                raise RuntimeError("Embedding gateway returned an unexpected data count")
            ordered = sorted(data, key=lambda item: item.get("index", 0))
            vectors = [item.get("embedding") for item in ordered]
            if any(not isinstance(vector, list) for vector in vectors):
                raise RuntimeError("Embedding gateway returned a malformed vector")
            if any(len(vector) != expected_dimensions for vector in vectors):
                dimensions = sorted({len(vector) for vector in vectors})
                raise RuntimeError(
                    f"Expected {expected_dimensions}-dimensional vectors; received {dimensions}"
                )
            return vectors  # type: ignore[return-value]
        except HTTPError as exc:
            try:
                detail = exc.read().decode("utf-8", errors="replace")[:1000]
            except OSError:
                detail = "<response body unavailable>"
            last_error = RuntimeError(
                f"Embedding gateway HTTP {exc.code}: {exc.reason}; response={detail}"
            )
            if exc.code < 500 and exc.code != 429:
                break
        except (URLError, TimeoutError, OSError, ValueError, RuntimeError) as exc:
            last_error = exc
        if attempt < retries:
            delay = min(30.0, 2**attempt)
            LOGGER.warning("Embedding request failed; retrying in %.1fs", delay)
            time.sleep(delay)
    raise RuntimeError(f"Embedding request failed after {retries + 1} attempts: {last_error}")


CONTEXT_LENGTH_ERROR = "maximum context length"
MIN_EMBEDDING_CHARS = 200


def _shorten_for_embedding(text: str) -> str:
    """Drop the last fifth of an embedding input that exceeded the token limit.

    Character caps cannot guarantee a token budget: dense legal text (all-caps
    passages, ``[*]`` redactions, numbers) can exceed the model's 512-token
    window well within EMBEDDING_MAX_CHARS. Only the text sent for embedding
    is shortened; the stored clause_text remains complete.
    """
    body = text.removesuffix(" …")
    return body[: int(len(body) * 0.8)].rstrip() + " …"


def _request_embeddings_resilient(
    texts: Sequence[str], *, api_key: str, base_url: str, model: str,
    expected_dimensions: int, timeout: float, retries: int,
) -> list[list[float]]:
    """Embed a batch, splitting it when a gateway rejects batch size/payload.

    Gateways commonly impose a total-token or request-body limit that is not
    visible from the nominal item batch size. A 400 response for a multi-item
    request is therefore retried as smaller requests. A single item that
    exceeds the model's context window is progressively shortened; any other
    single-item failure is raised unchanged so the caller can identify the
    offending source record.
    """
    try:
        return _request_embeddings(
            texts,
            api_key=api_key,
            base_url=base_url,
            model=model,
            expected_dimensions=expected_dimensions,
            timeout=timeout,
            retries=retries,
        )
    except RuntimeError as exc:
        message = str(exc)
        if len(texts) == 1 and "HTTP 400" in message and CONTEXT_LENGTH_ERROR in message:
            shortened = _shorten_for_embedding(texts[0])
            if len(shortened) < MIN_EMBEDDING_CHARS:
                raise
            LOGGER.warning(
                "Embedding input exceeded the model context; retrying with %d characters",
                len(shortened),
            )
            return _request_embeddings_resilient(
                [shortened],
                api_key=api_key,
                base_url=base_url,
                model=model,
                expected_dimensions=expected_dimensions,
                timeout=timeout,
                retries=retries,
            )
        if len(texts) <= 1 or "HTTP 400" not in message:
            raise
        midpoint = len(texts) // 2
        LOGGER.warning("Embedding gateway rejected batch of %d; splitting it", len(texts))
        left = _request_embeddings_resilient(
            texts[:midpoint],
            api_key=api_key,
            base_url=base_url,
            model=model,
            expected_dimensions=expected_dimensions,
            timeout=timeout,
            retries=retries,
        )
        right = _request_embeddings_resilient(
            texts[midpoint:],
            api_key=api_key,
            base_url=base_url,
            model=model,
            expected_dimensions=expected_dimensions,
            timeout=timeout,
            retries=retries,
        )
        return left + right


async def _connect(database_url: str) -> Any:
    # Import lazily so --dry-run can validate the CSV without database packages.
    try:
        import asyncpg
    except ImportError as exc:
        raise RuntimeError(
            "asyncpg is required for database ingestion; install project dependencies first"
        ) from exc
    url = database_url.replace("postgresql+asyncpg://", "postgresql://", 1)
    return await asyncpg.connect(url)


async def _prepare_database(connection: Any) -> None:
    await connection.execute(SCHEMA_SQL)
    await connection.execute(
        f"""CREATE INDEX IF NOT EXISTS contract_clauses_embedding_idx
        ON {TABLE_NAME} USING hnsw (embedding vector_cosine_ops);"""
    )


async def _upsert_batch(
    connection: Any,
    records: Sequence[ClauseRecord],
    vectors: Sequence[Sequence[float]],
) -> None:
    query = f"""
        INSERT INTO {TABLE_NAME} (
            document_id, filename, document_name, clause_type, clause_text,
            answer_label, source_row, source_column, metadata, embedding
        )
        VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9::jsonb, $10::vector)
        ON CONFLICT (document_id, source_column, source_row)
        DO UPDATE SET
            filename = EXCLUDED.filename,
            document_name = EXCLUDED.document_name,
            clause_type = EXCLUDED.clause_type,
            clause_text = EXCLUDED.clause_text,
            answer_label = EXCLUDED.answer_label,
            metadata = EXCLUDED.metadata,
            embedding = EXCLUDED.embedding;
    """
    values = [
        (
            record.document_id,
            record.filename,
            record.document_name,
            record.clause_type,
            record.clause_text,
            record.answer_label,
            record.source_row,
            record.source_column,
            json.dumps(record.metadata),
            _vector_literal(vector),
        )
        for record, vector in zip(records, vectors, strict=True)
    ]
    await connection.executemany(query, values)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=Path(_env("CUAD_CSV_PATH", "master_clauses.csv")))
    parser.add_argument("--dry-run", action="store_true", help="Parse and report without gateway/database calls")
    parser.add_argument("--embedding-batch-size", type=int, default=int(_env("EMBEDDING_BATCH_SIZE", "32")))
    parser.add_argument("--ingestion-batch-size", type=int, default=int(_env("INGESTION_BATCH_SIZE", "500")))
    parser.add_argument("--timeout", type=float, default=float(_env("EMBEDDING_TIMEOUT_SECONDS", "120")))
    parser.add_argument("--retries", type=int, default=int(_env("EMBEDDING_RETRIES", "4")))
    return parser.parse_args()


def _validate_args(args: argparse.Namespace) -> None:
    if not args.csv.is_file():
        raise FileNotFoundError(f"CSV file not found: {args.csv}")
    if args.embedding_batch_size < 1 or args.ingestion_batch_size < 1:
        raise ValueError("Batch sizes must be positive")
    if args.dry_run:
        return
    if _env("DATABASE_READONLY", "true").lower() in {"1", "true", "yes", "on"}:
        raise RuntimeError("DATABASE_READONLY is true; use a dedicated ingestion write credential")
    api_key = _required_env("EMBEDDING_API_KEY")
    if api_key.startswith("<") or api_key.lower().startswith("your_"):
        raise RuntimeError("EMBEDDING_API_KEY still contains a placeholder")
    _required_env("DATABASE_URL")
    _required_env("EMBEDDING_BASE_URL")


async def ingest(args: argparse.Namespace, records: Sequence[ClauseRecord]) -> None:
    api_key = _required_env("EMBEDDING_API_KEY")
    base_url = _required_env("EMBEDDING_BASE_URL")
    database_url = _required_env("DATABASE_URL")
    model = _env("EMBEDDING_MODEL", "embedding-model-sxnzy") or "embedding-model-sxnzy"
    dimensions = int(_env("EMBEDDING_DIMENSIONS", "1024") or "1024")

    connection = await _connect(database_url)
    try:
        await _prepare_database(connection)
        total = len(records)
        for start in range(0, total, args.ingestion_batch_size):
            batch = records[start : start + args.ingestion_batch_size]
            vectors: list[list[float]] = []
            for embed_start in range(0, len(batch), args.embedding_batch_size):
                embed_batch = batch[embed_start : embed_start + args.embedding_batch_size]
                try:
                    vectors.extend(
                        await asyncio.to_thread(
                            _request_embeddings_resilient,
                            [_embedding_text(record) for record in embed_batch],
                            api_key=api_key,
                            base_url=base_url,
                            model=model,
                            expected_dimensions=dimensions,
                            timeout=args.timeout,
                            retries=args.retries,
                        )
                    )
                except RuntimeError as exc:
                    first = embed_batch[0]
                    raise RuntimeError(
                        f"Embedding failed near CSV row {first.source_row}, "
                        f"column {first.source_column}: {exc}"
                    ) from exc
            await _upsert_batch(connection, batch, vectors)
            LOGGER.info("Ingested %d/%d normalized clauses", min(start + len(batch), total), total)
    finally:
        await connection.close()


def main() -> int:
    load_dotenv()
    logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"), format="%(levelname)s %(message)s")
    args = _parse_args()
    try:
        _validate_args(args)
        records = read_clauses(args.csv)
        LOGGER.info("Normalized %d clauses from %s", len(records), args.csv)
        if args.dry_run:
            documents = len({record.document_id for record in records})
            clause_types = len({record.clause_type for record in records})
            LOGGER.info("Dry run: %d documents, %d clause types; no writes performed", documents, clause_types)
            return 0
        asyncio.run(ingest(args, records))
        LOGGER.info("Ingestion complete")
        return 0
    except (OSError, RuntimeError, ValueError) as exc:
        LOGGER.error("Ingestion failed: %s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
